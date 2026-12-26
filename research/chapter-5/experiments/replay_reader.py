"""Re-extract historical ClariQ prompts and freeze allocations before scoring.

Runs offline with public prompts, a local frozen E3 fit and the two pinned
calibration sets. No historic or future correctness flag is an input.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys
from string import ascii_uppercase
import numpy as np
import torch
from scipy.special import softmax

from reader import ROOT, Reader, seconds
sys.path[:0] = [str(ROOT/"data"),str(ROOT/"analysis")]
import probes
import replay
from dialogues import digest, turn
from evaluation import allocate_half
from primary import save, load


def alphabet(reader):
    groups = {}
    for letter in ascii_uppercase:
        variants = [reader.tok.encode(x,add_special_tokens=False) for x in (letter, " "+letter)]
        groups[letter] = sorted({s[0] for s in variants if len(s)==1})
    replay.verify_letter_tokens(reader.member,groups)
    return groups


def middle_matrix(reader, chats, batch=16):
    values = []
    for i in range(0,len(chats),batch):
        tokens = [reader.encode(msg) for msg in chats[i:i+batch]]
        mid = reader.depth // 2
        logits,states,*_ = reader.prefill(tokens,[mid],kv=False)
        values.append(states[mid].float().cpu().numpy())
    return np.vstack(values)


def calibrate(reader,folder):
    """Restore the two distinct historical comparators from original data."""
    models = {}
    for name,n in (("original_mid",16),("retrained_mid",8)):
        rows = replay.calibration(name)
        x = middle_matrix(reader,[row["messages"] for row in rows],batch=n)
        y = np.asarray([row["different"] for row in rows])
        models[name] = probes.fit_historical(x,y,name)
        save(folder/f"{name}.json",models[name].to_dict())
    chats, earlier = replay.probe_controls(reader.member,ROOT/"cache")
    unique = {digest(c):c for c in chats}
    x = middle_matrix(reader,list(unique.values()))
    checks = {}
    for name,model in models.items():
        pred = dict(zip(unique,model.decision_function(x)))
        new = np.array([pred[digest(c)] for c in chats])
        original = np.array([e[name] for e in earlier])
        checks[name] = dict(n=len(new), correlation=np.corrcoef(new,original)[0,1],
                            mae=np.mean(abs(new-original)),
                            sign_flips=int(np.sum((new>0)!=(original>0))))
    save(folder/"calibration.json",checks)
    print("Historical calibration",checks,flush=True)
    return models


def extract(reader,stage,alphabet,models,folder):
    tasks = replay.prompts(ROOT/"cache",stage)
    distinct = {digest(x["text"]):x for x in tasks}
    encoded = {key:reader.encode([turn("user",row["text"])]) for key,row in distinct.items()}
    ids = sorted(encoded,key=lambda k:(len(encoded[k]),k))
    everything, matrices = {}, []
    layers = sorted({16,reader.depth//2}) if stage=="pre" else []
    for start in range(0,len(ids),48):
        part = ids[start:start+48]
        prompts = [encoded[k] for k in part]
        logits,h,*_ = reader.prefill(prompts,layers,kv=False)
        count = max(len(distinct[k]["letters"]) for k in part)
        letters = [torch.logsumexp(logits[:,alphabet[code]],dim=1)
                   for code in ascii_uppercase[:count]]
        scores = torch.stack(letters,dim=1).cpu().numpy()
        if stage=="pre":
            pre = h[16].float().cpu().numpy()
            mid = h[reader.depth//2].float().cpu().numpy()
            matrices.append(pre.astype("float32"))
            forecasts = {"E3":models["E3"].predict(pre)}
            for key in ("original_mid","retrained_mid"):
                forecasts[key] = models[key].decision_function(mid)
        for i,k in enumerate(part):
            length = len(distinct[k]["letters"])
            item = dict(logits=scores[i,:length].tolist(), n=len(encoded[k]))
            if stage=="pre":
                item.update({key:float(x[i]) for key,x in forecasts.items()})
            everything[k] = item
    if stage=="pre":
        np.savez(folder/"pre_vectors.npz",pids=np.asarray(ids,dtype="S64"),hidden=np.vstack(matrices))
    aligned = defaultdict(list)
    for task in tasks:
        key = digest(task["text"])
        out = everything[key]
        probs = softmax(np.array(out["logits"],dtype=float))
        aligned[task["id"]].append(dict(pid=key,reverse=task["reverse"],tokens=out["n"],
            aligned=dict(zip(task["option_ids"],probs.tolist()))))
    result = {}
    for identity, orders in aligned.items():
        if len(orders)!=2 or orders[0]["reverse"] or not orders[1]["reverse"]:
            raise ValueError("Need both option orders")
        ids_sorted = sorted(orders[0]["aligned"])
        values = {k:sum(r["aligned"][k] for r in orders)/2.0 for k in ids_sorted}
        choice = max(ids_sorted,key=lambda k:values[k])
        row = dict(choice=choice,mean=values,orders=orders)
        if stage=="pre":
            row.update({k:sum(everything[v["pid"]][k] for v in orders)/2.
                        for k in ("E3","original_mid","retrained_mid")})
            row["entropy"] = -sum(x*np.log(x) for x in values.values() if x>0)
        result[identity] = row
    save(folder/(stage+".json"),result)
    print(stage,len(tasks),"views,",len(distinct),"distinct inputs",flush=True)
    return result


def run(member):
    start = seconds()
    folder = ROOT/"runs/replay"/member
    folder.mkdir(exist_ok=True,parents=True)
    fitted = ROOT/"runs/fits"/member
    params = load(fitted/"E3.json")
    manifest = load(fitted/"fit_manifest.json")
    if digest(params)!=manifest["models"]["E3"] or manifest["default_layer"]!=16:
        raise ValueError("E3 is missing or changed")
    reader = Reader(member)
    reader.pad = reader.tok.eos_token_id
    letters = alphabet(reader)
    models = calibrate(reader,folder)
    models["E3"] = probes.restore(params)
    pre = extract(reader,"pre",letters,models,folder)
    # Freeze rankings before reading any post messages or task labels.
    rows = replay.build(ROOT/"cache")
    scores = np.array([pre[r["id"]]["E3"] for r in rows])
    groups = [r["topic_id"] for r in rows]
    weights = allocate_half(scores,groups)
    save(folder/"allocation.json", {r["id"]:float(w) for r,w in zip(rows,weights)})
    for stage in ("ask","question_only","post"):
        extract(reader,stage,letters,models,folder)
    save(folder/"cost.json",dict(seconds=seconds()-start,reader=member,
         pre_inputs=len({x["pid"] for row in pre.values() for x in row["orders"]}),
         peak_gib=torch.cuda.max_memory_allocated()/2**30,probe_sha=digest(params)))
    print("ClariQ complete",member,"allocated",sum(weights),"of",len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("member",choices=["llama","qwen"])
    run(parser.parse_args().member)
