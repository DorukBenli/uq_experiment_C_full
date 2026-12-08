"""One-pass readout, output-only controls, and hypothetical clarification on frozen models."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

from replicate import chat, fresh
from run import make_scenes
from worlds import SYSTEM, bridge, generate

PINS = {
    "llama": ("unsloth/Meta-Llama-3.1-8B-Instruct", "a2856192dd7c25b842431f39c179a6c2c2f627d1"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}


class Reader:
    def __init__(self, name):
        repo,rev=PINS[name]
        self.tok=AutoTokenizer.from_pretrained(repo,revision=rev,padding_side="left")
        self.tok.pad_token=self.tok.eos_token
        self.lm=AutoModelForCausalLM.from_pretrained(repo,revision=rev,dtype=torch.bfloat16,device_map={"":"cuda"}).eval()
        blocks=self.lm.model.layers
        self.blocks={name:blocks[len(blocks)*q//4-1] for q,name in [(1,"early"),(2,"mid"),(3,"late"),(4,"last")]}
        self.letters=[]
        for c in "ABCDEF":
            ids=[self.tok.encode(v,add_special_tokens=False) for v in (c," "+c)]
            self.letters.append(sorted({v[0] for v in ids if len(v)==1}))
        assert all(self.letters) and len(set(sum(self.letters,[])))==len(sum(self.letters,[]))

    def encode(self,texts):
        return self.tok(texts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")

    def read(self, msgs, hidden=False):
        texts=[self.tok.apply_chat_template(x,tokenize=False,add_generation_prompt=True) for x in msgs]
        unique=list(dict.fromkeys(texts))
        index={s:i for i,s in enumerate(unique)}
        order=[index[s] for s in texts]
        layers={name:[] for name in self.blocks}
        def capture(name):
            def hook(module,inputs,out):
                v=out[0] if isinstance(out,tuple) else out
                layers[name].append(v[:,-1].float().cpu().numpy())
            return hook
        hooks=[b.register_forward_hook(capture(k)) for k,b in self.blocks.items()] if hidden else []
        probs, ent = [], []
        try:
            for i in range(0,len(unique),16):
                h=self.lm.model(**self.encode(unique[i:i+16]),use_cache=False).last_hidden_state[:,-1]
                logits=self.lm.get_output_embeddings()(h).float()
                logp=logits.log_softmax(-1)
                ent.extend((-(logp.exp()*logp).sum(-1)).cpu().tolist())
                probs.extend(torch.stack([torch.logsumexp(logits[:,ids],1) for ids in self.letters],1).cpu().numpy())
        finally:
            for hook in hooks: hook.remove()
        return (np.asarray(probs)[order],np.asarray(ent)[order],
                {k:np.concatenate(v)[order] for k,v in layers.items()} if hidden else {})

    def free(self,rows):
        msgs=[self.tok.apply_chat_template(r["messages"],tokenize=False,add_generation_prompt=True) for r in rows]
        text=[]
        for i in range(0,len(msgs),16):
            enc=self.encode(msgs[i:i+16])
            ids=self.lm.generate(**enc,do_sample=False,max_new_tokens=44,pad_token_id=self.tok.pad_token_id)
            text.extend(self.tok.batch_decode(ids[:,enc.input_ids.shape[1]:],skip_special_tokens=True))
        return text


def trainprobe(x,y):
    mu=x.astype(float).mean(0)
    scale=((x-mu)**2).sum(1).mean()**.5
    model=LogisticRegression(C=10,max_iter=500).fit((x-mu)/scale,y)
    return lambda h:model.decision_function((h-mu)/scale)


def native(row):
    return row["messages"]


def menu(row,task,rev,j=None):
    h=row["messages"].copy()
    if task=="action":
        vals=["ask for further clarification","give the requested answer now"]
        instr="Decide whether the user's requested answer is determined. Choose the next action."
    else:
        vals=row["vocabulary"]
        instr="Give your best estimate of the value the user requested using all supplied information."
        if j is not None:
            h=h+[dict(role="assistant",content=row["clarification"]),dict(role="user",content=row["clarifier_replies"][j])]
    idx=list(range(len(vals)))
    if rev: idx.reverse()
    choices=" ".join(f"{c}: {vals[i]}." for c,i in zip("ABCDEF",idx))
    assert 2<=len(idx)<=6
    h[0]=dict(role="system",content=instr+" Reply with a single letter. "+choices)
    return h,idx


def distributions(reader,rows,task,j=None):
    scores=[]
    for rev in (False,True):
        queries=[menu(r,task,rev,j) for r in rows]
        logits,_,_=reader.read([h for h,_ in queries])
        probs=[]
        for raw,(_,order) in zip(logits,queries):
            raw=raw[:len(order)].astype(float)
            p=np.exp(raw-raw.max())
            probs.append((p/p.sum())[np.argsort(order)])
        scores.append(probs)
    return [(a+b)/2 for a,b in zip(*scores)]


def entropy(p):
    p=np.clip(p,1e-15,1)
    return float(-np.sum(p*np.log(p)))


@torch.inference_mode()
def main(args):
    root=args.out
    reader=Reader(args.model)
    source=[fresh(s) for s in make_scenes() if s["split"]=="cal"]
    _,_,source_h=reader.read([chat(s) for s in source],True)
    y=[s["split_answer"] for s in source]
    calibration=generate("calibration",4)
    _,_,balanced_h=reader.read([native(r) for r in calibration],True)
    ynew=[r["different"] for r in calibration]
    if args.dataset=="tables":
        rows=bridge()+generate()
    else:
        rows=json.loads((root/(args.dataset+".json")).read_text())
        for r in rows:
            if r["messages"][0]["role"]!="system":
                r["messages"]=[dict(role="system",content=SYSTEM)]+r["messages"]
    assert all(len(set(r["vocabulary"]))==len(r["vocabulary"]) and set(r["answers"]).issubset(r["vocabulary"]) for r in rows)
    _,ents,h=reader.read([native(r) for r in rows],True)
    for i,r in enumerate(rows):
        r["first_entropy"]=float(ents[i])
    for k,vals in h.items():
        for name,x,labels in [("original",source_h[k],y),("retrained",balanced_h[k],ynew)]:
            ps=trainprobe(x,labels)(vals)
            for r,p in zip(rows,ps): r[f"{name}_{k}"]=float(p)
    print("Hidden states scored",len(rows),flush=True)
    action=distributions(reader,rows,"action")
    direct=distributions(reader,rows,"value")
    branch=[distributions(reader,rows,"value",j) for j in (0,1)]
    for i,r in enumerate(rows):
        a,b=branch[0][i],branch[1][i]
        r.update(self_ask=float(action[i][0]),direct=direct[i].tolist(),
                 direct_entropy=entropy(direct[i]), branch=[a.tolist(),b.tolist()],
                 branch_js=entropy((a+b)/2)-(entropy(a)+entropy(b))/2)
        def accuracy(ps):
            return float(np.mean([r["vocabulary"][np.argmax(p)]==g for p,g in zip(ps,r["answers"])]))
        r["direct_acc"]=accuracy([direct[i],direct[i]])
        r["after_acc"]=accuracy([a,b])
    # Fixed deterministic sample, four distinct scenes per domain and dataset.
    from collections import defaultdict
    seen=defaultdict(list)
    for r in rows:
        bucket=seen[r["dataset"],r["domain"]]
        if r["scene_id"] not in bucket and len(bucket)<4: bucket.append(r["scene_id"])
    sample=[r for r in rows if r["scene_id"] in seen[r["dataset"],r["domain"]]]
    for r,t in zip(sample,reader.free(sample)): r["natural_response"]=t.strip()
    path=root/f"{args.model}-{args.dataset}.json"
    path.write_text(json.dumps(rows,ensure_ascii=False))
    print("Saved",path,len(rows),"free",len(sample),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=PINS);p.add_argument("dataset");p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
