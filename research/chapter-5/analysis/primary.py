"""Main E3 comparison on all screened temporal rows, then fixed transfer.

Only fit_primary() consumes training labels. No transfer update is allowed.
Fit and evaluate each reader separately. A replacement and an appended
clarification are two different experimental treatments.
"""
import argparse
import gc
from pathlib import Path
import sys
import time
import json
import re
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "data"))
import observe
import probes
import evaluation
import matching
from dialogues import digest
from prepare import require

PUBLIC = ["entropy", "greedy_surprisal", "negative_gap", "p_ask", "free_question"]
FULL_METHODS = ["E3", "E3_L8", "E3_L24", "E3_last", "difference", "ambiguity",
                "outputs", "combined", "branch_disagreement", *PUBLIC]


def save(path, value):
    def convert(x):
        if isinstance(x,np.generic):
            return x.item()
        if isinstance(x,np.ndarray):
            return x.tolist()
        raise TypeError(str(type(x)))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,default=convert),encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def layer_matrix(run, ids, layer):
    """Read only one saved pre-generation position per requested ID."""
    name = f"L{layer}"
    needed = set(ids)
    positions, blocks, pos = {}, [], 0
    for file in sorted((run/"greedy").glob("*.npz")):
        with np.load(file,allow_pickle=False) as data:
            if name not in data.files:
                continue
            keys = [k.decode() for k in data["pids"]]
            idx = [j for j,k in enumerate(keys) if k in needed]
            if not idx:
                continue
            part = data[name][idx]
            require(part.dtype == np.uint16, "Expected raw bfloat16 bits")
            blocks.append(part)
            for j in idx:
                require(keys[j] not in positions,"Repeated pre-reply state")
                positions[keys[j]] = pos
                pos += 1
    require(set(positions)==needed,"Missing hidden states")
    bits = np.vstack(blocks)[[positions[k] for k in ids]]
    matrix = (bits.astype(np.uint32) << 16).view(np.float32)
    require(np.isfinite(matrix).all(), "Nonfinite hidden state")
    return matrix


def metrics_from_chat(chat):
    # Realign the reverse condition before averaging. Higher means ask.
    p = softmax(np.asarray(chat["choice_logits"],dtype=float),axis=-1)
    text = chat["unconstrained"]["text"].strip()
    free = bool("?" in text or re.search(
        r"(?i)^\s*(please (specify|clarify)|could you|would you|can you|which (one|year|entry)|"
        r"do you mean|i need (more|to know))\b",text))
    return dict(entropy=chat["entropy"], negative_gap=-chat["top_gap"],
                p_ask=float((p[0,0]+p[1,1])/2), free_question=float(free),
                ask_order_gap=float(abs(p[0,0]-p[1,1])),
                greedy_surprisal=chat["mean_nll"] if chat["mean_nll"] is not None else 0.,
                empty_answer=int(chat["n"]==0), capped=int(chat["capped"]))


def public_features(run, links):
    """Return features generated without consulting correctness or future replies."""
    raw = observe.greedy_rows(run)
    metrics = {key:metrics_from_chat(row) for key,row in raw.items() if row["level"]=="direct"}
    rows = []
    for tid,r in links.items():
        first = matching.normalize(raw[r["single0"]]["text"])
        second = matching.normalize(raw[r["single1"]]["text"])
        rows.append(dict(trial=tid,pid=r["direct"],**metrics[r["direct"]],
                         branch_disagreement=int(first!=second)))
    return pd.DataFrame(rows)


def get_data(run, queue, build=ROOT/"build", rule="strict"):
    labels = pd.read_parquet(run/"outcomes.parquet")
    labels = labels.loc[labels.rule==rule].copy()
    keys, links = observe.inputs(build,queue)
    data = public_features(run,links)
    frame = labels.merge(data,on=["trial","pid"],validate="one_to_one",how="left")
    require(len(frame)==len(keys) and frame.entropy.notna().all(), "Missing features")
    return frame, links


def training_unit(frame):
    require(set(frame.split)=={"development"} and set(frame.section)=={"temporal"},
            "Only screened development data in training")
    require(frame.fold.nunique()==5 and frame.groupby("family").fold.nunique().max()==1,
            "Incorrect group assignment")
    return frame.helps.to_numpy(dtype=int), frame.family.to_numpy(), frame.fold.to_numpy()


def ambiguity_inputs(frame, links):
    # A prompt may be shared among counterfactual worlds. Train this auxiliary
    # probe on each distinct direct or single prompt once, regardless of label.
    entries = {}
    for tid,g,k in zip(frame.trial,frame.family,frame.fold):
        for arm in ("direct","single0","single1"):
            pid = links[tid][arm]
            values = (int(arm=="direct"),g,k)
            require(entries.setdefault(pid,values)==values, "Ambiguity label conflict")
    y,groups,folds = zip(*entries.values())
    return list(entries), np.array(y), np.array(groups), np.array(folds)


def save_result(folder,name,result):
    save(folder/f"{name}.json",result.model.to_dict())
    save(folder/f"{name}_cv.json",dict(diagnostics=result.diagnostics,
                                      metrics=result.evaluate(),
                                      fold_models={str(k):v.to_dict() for k,v in result.fold_models.items()}))


def fast_summary(frame, methods):
    from sklearn.metrics import roc_auc_score
    result = {}
    wrong = np.stack([frame.direct0.eq(0),frame.direct1.eq(0)],axis=1)
    ux = np.stack([frame.single0,frame.single1],axis=1)[wrong]
    for method in methods:
        pred = frame[method].to_numpy()
        result[method] = dict(benefit_auc=round(float(roc_auc_score(frame.helps,pred)),4),
                              fixability_auc=round(float(roc_auc_score(ux,
                                  np.broadcast_to(pred[:,None],wrong.shape)[wrong])),4))
    return result


def fit_primary(member, root=ROOT):
    run = root / "runs/development" / member
    folder = root / "runs/fits" / member
    folder.mkdir(exist_ok=True,parents=True)
    start = time.monotonic()
    frame, links = get_data(run,"development",root/"build")
    y,groups,folds = training_unit(frame)
    uid = frame.trial.to_numpy()
    print(member,len(frame),"states",len(set(groups)),"families",int(y.sum()),"positive",flush=True)
    simple = probes.fit_cv(frame[PUBLIC].to_numpy(),y,groups,folds,scaling="standard",
                           row_ids=uid,stackable=True)
    frame["outputs"] = simple.oof
    save_result(folder,"outputs",simple)
    x = layer_matrix(run,frame.pid,16)
    base = probes.fit_cv(x,y,groups,folds,row_ids=uid,stackable=True)
    frame["E3"] = base.oof
    save_result(folder,"E3",base)
    stack = probes.stack_cv({"hidden":base,"outputs":simple},y)
    frame["combined"] = stack.oof
    save_result(folder,"combined",stack)
    print(member,"out-of-fold results",fast_summary(frame,["E3","outputs","combined","entropy","p_ask"]),
          "seconds",round(time.monotonic()-start,1),flush=True)
    frame.to_parquet(folder/"core_predictions.parquet",index=False)
    other = probes.fit_cv(x,1-frame.same.to_numpy(dtype=int),groups,folds,row_ids=uid)
    save_result(folder,"difference",other)
    frame["difference"] = other.oof
    del x
    gc.collect()
    ids,amb,owners,splits = ambiguity_inputs(frame,links)
    x = layer_matrix(run,ids,16)
    result = probes.fit_cv(x,amb,owners,splits,row_ids=ids)
    save_result(folder,"ambiguity",result)
    frame["ambiguity"] = frame.pid.map(dict(zip(ids,result.oof)))
    del x
    gc.collect()
    print(member,"control probes finished",round(time.monotonic()-start,1),flush=True)
    for name,layer in [("E3_L8",8),("E3_L24",24),("E3_last",32 if member=="llama" else 28)]:
        x = layer_matrix(run,frame.pid,layer)
        sensitivity = probes.fit_cv(x,y,groups,folds,row_ids=uid)
        save_result(folder,name,sensitivity)
        frame[name] = sensitivity.oof
        del x
        gc.collect()
        print(member,name,"complete",round(time.monotonic()-start,1),flush=True)
    # Do not pass later outcomes to model.transform or model.predict.
    manifest = dict(reader=member,method="L2 logistic",target="strict substitution gain > 0",
                    predictors=PUBLIC,examples=len(y),groups=len(set(groups)),
                    default_layer=16,training_ids=digest(sorted(uid.tolist())),
                    methods=FULL_METHODS, elapsed_s=time.monotonic()-start)
    manifest["models"] = {name:digest(load(folder/f"{name}.json")) for name in
                          ["E3","outputs","combined","E3_L8","E3_L24","E3_last","difference","ambiguity"]}
    save(folder/"fit_manifest.json",manifest)
    frame.to_parquet(folder/"predictions.parquet",index=False)
    return frame


def predict_frozen(member, queue, root=ROOT, build=None):
    """One-way transfer with fitted coefficients and preprocessing locked."""
    source = root/"runs/fits"/member
    run = root/"runs"/queue/member
    if build is None:
        build = root/"build"
        if queue.startswith("omit_"):
            build = build/"omission"
    manifest = load(source/"fit_manifest.json")
    models = {}
    for key,signature in manifest["models"].items():
        obj = load(source/f"{key}.json")
        require(digest(obj)==signature,"Weights changed")
        models[key] = probes.restore(obj)
    ids = json.loads((build/"queues"/queue/"trials.json").read_text())
    wanted = set(ids)
    from prepare import read
    links = {r["trial"]:r for r in read(build/"comparisons.jsonl") if r["trial"] in wanted}
    inputs = public_features(run,links)
    output = inputs[PUBLIC].to_numpy()
    hidden = layer_matrix(run,inputs.pid,16)
    for key in ("E3","ambiguity","difference"):
        inputs[key] = models[key].predict(hidden)
    inputs["outputs"] = models["outputs"].predict(output)
    inputs["combined"] = models["combined"].predict({"hidden":hidden,"outputs":output})
    del hidden
    for name,layer in [("E3_L8",8),("E3_L24",24),("E3_last",32 if member=="llama" else 28)]:
        inputs[name] = models[name].predict(layer_matrix(run,inputs.pid,layer))
    inputs.to_parquet(run/"unlabeled_predictions.parquet",index=False)
    outcomes = pd.read_parquet(run/"outcomes.parquet")
    frame = outcomes.loc[outcomes.rule=="strict"].merge(inputs,on=["trial","pid"],validate="one_to_one")
    require(len(frame)==len(wanted),"Missing transfer outcomes")
    frame.to_parquet(run/"predictions.parquet",index=False)
    return frame


def assess(frame, folder, methods=FULL_METHODS, n_boot=1000, sensitivities=True):
    """Pair every method on exactly the same trials and draw whole families."""
    results = {}
    for section, part in frame.groupby("section"):
        slices = {"all":part, "equal_family":part}
        if sensitivities:
            slices.update({name:df for name,df in part.groupby("evidence") if len(df)<len(part)})
            if (part.binding!="source").any():
                slices["natural_only"] = part[part.binding=="source"]
        for name, sub in slices.items():
            key = section+"-"+name
            if name == "all":
                compare = methods
            else:
                compare = [k for k in methods if k in (
                    "E3","outputs","combined","p_ask","entropy","branch_disagreement","E3_L24",
                    "generated_specification","given_specification","tiers_124","all_outputs","all_combined")]
            report = evaluation.evaluate(sub,compare,n_boot=n_boot,balance_families=name=="equal_family")
            save(folder/f"{key}.json",report)
            results[key] = report
            if name=="all":
                for method,res in report["methods"].items():
                    print(key,method,*[None if res[k]["point"] is None else round(res[k]["point"],4)
                                   for k in ("benefit_auc","fixability_auc","accuracy")],flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("member",choices=["llama","qwen"])
    p.add_argument("--queue",default="development")
    p.add_argument("--n-boot",default=1000,type=int)
    opt = p.parse_args()
    if opt.queue=="development":
        folder = ROOT/"runs/fits"/opt.member
        df = fit_primary(opt.member)
    else:
        folder = ROOT/"runs"/opt.queue/opt.member
        df = predict_frozen(opt.member,opt.queue)
    assess(df,folder/"metrics",n_boot=opt.n_boot)
    print("Completed primary estimates",opt.queue,opt.member,flush=True)
