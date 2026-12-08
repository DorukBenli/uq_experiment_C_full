"""Evaluate exported logistic probabilities, without recalibration on any test labels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit


def evaluate(groups, score, label):
    rng=np.random.default_rng(79519)
    per=[]
    for rows in groups.values():
        y=np.array([r[label] for r in rows])
        p=expit([r[score] for r in rows])
        per.append([p.mean(), ((p-y)**2).mean(), (y==1).mean()])
    data=np.asarray(per)
    draw=rng.integers(0,len(data),(5000,len(data)))
    means=data.mean(0)
    boot=data[draw].mean(1)
    return {key:[float(v),*np.quantile(boot[:,i],[.025,.975]).tolist()]
            for i,(key,v) in enumerate(zip(("mean_probability","brier","label_prevalence"),means))}


def main(root):
    out={}
    for model in ("llama","qwen"):
        blocks=defaultdict(lambda:defaultdict(list))
        for fn in ("tables","prose","six","temporal"):
            for r in json.loads((root/f"{model}-{fn}.json").read_bytes()):
                name="six" if fn=="six" else r["dataset"]
                blocks[name][r["scene_id"]].append(r)
        out[model]={name:{k:evaluate(groups,k,"different") for k in ("original_mid","retrained_mid")}
                    for name,groups in blocks.items()}
    (root/"calibration-summary.json").write_text(json.dumps(out,indent=2))
    print({m:{k:round(v["original_mid"]["brier"][0],3) for k,v in z.items()} for m,z in out.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    main(p.parse_args().root)
