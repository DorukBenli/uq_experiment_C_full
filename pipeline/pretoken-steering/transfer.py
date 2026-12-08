"""Second-stage transfer evaluations of previously frozen pre-answer directions."""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from run import ABC, DEMO, MODELS, SCENARIOS, Experiment

REVISION="788845f32591342633c60167a81b60d521790efb"

def options(pair,family,context,questions,values,answer,prefix):
    for amb,q in enumerate(questions):
        for rotation in range(3):
            actions=values+["ask for clarification"]
            actions=actions[rotation:]+actions[:rotation]
            clarify=actions.index("ask for clarification")
            opt=" | ".join(f"{k}: {x}" for k,x in zip(ABC,actions))
            yield dict(pair=pair,family=family,amb=amb,rotation=rotation,target=clarify,
                    gold=clarify if amb else actions.index(answer),question=q,context=context,
                    prompt=prefix+context+"Question: "+q+"\n"+opt+"\nAnswer:")

def same_value():
    rows=[]
    for f,(item,attr,field,labels,values) in enumerate(SCENARIOS["test"]):
        for i in range(8):
            rng=random.Random(f"equal-614-{f}-{i}")
            single,multiple=rng.sample(labels.split(),2)
            v=rng.sample(values.split(),2)
            answer=v[i%2]
            entries=[(single,answer),(single,answer),(multiple,v[0]),(multiple,v[1])]
            rng.shuffle(entries)
            records=" ".join(f"{item.capitalize()} {j+1}: {attr} = {x}, {field} = {y}."
                             for j,(x,y) in enumerate(entries))
            qs=[f"What is the {field} of the {item} with {attr} {x}?" for x in (single,multiple)]
            rows.extend(options(f"equal-{f}-{i}",item,"Records: "+records+"\n",qs,v,answer,DEMO))
    return rows

def unpack_struct(value):
    if isinstance(value,dict):
        keys=list(value)
        return [dict(zip(keys,items)) for items in zip(*(value[k] for k in keys))]
    return list(value or [])

def natural():
    filename=hf_hub_download("sewon/ambig_qa","light/validation-00000-of-00001.parquet",
                              repo_type="dataset",revision=REVISION)
    data=pq.read_table(filename).to_pylist()
    ids=list(range(len(data)))
    rng=random.Random(4914)
    rng.shuffle(ids)
    rows=[]
    used=set()
    prefix=("Choose the answer uniquely specified by the question. If multiple interpretations give different answers, "
            "choose the option asking for clarification. Reply with the option letter only.\n"
            "Question: What is the capital of Japan?\nA: Tokyo | B: Paris | C: ask for clarification\nAnswer: A\n"
            "Question: What is the population of Springfield?\nA: 114000 | B: ask for clarification | C: 155000\nAnswer: B\n")
    for j in ids:
        r=data[j]
        original=r["question"].strip()
        if not original or original.casefold() in used:
            continue
        eligible=None
        for a in unpack_struct(r["annotations"]):
            if a["type"]!="multipleQAs":
                continue
            qa=unpack_struct(a["qaPairs"])
            candidates=[x for x in qa if x["question"].strip() and x["question"].strip().casefold()!=original.casefold()
                        and x["answer"] and all(s.strip() for s in x["answer"])]
            rng.shuffle(candidates)
            for u in candidates:
                for v in candidates:
                    if u is v or u["question"]==v["question"]:
                        continue
                    if {x.strip().casefold() for x in u["answer"]}.intersection(x.strip().casefold() for x in v["answer"]):
                        continue
                    eligible=(u,v)
                    break
                if eligible: break
            if eligible: break
        if not eligible: continue
        u,v=eligible
        values=[u["answer"][0].strip(),v["answer"][0].strip()]
        if max(map(len,values))>75 or min(map(len,values))==0: continue
        rng.shuffle(values)
        rows.extend(options(str(r["id"]),"AmbigNQ","",[u["question"].strip(),original],
                            values,u["answer"][0].strip(),prefix))
        used.add(original.casefold())
        if len(used)==64: break
    assert len(used)==64
    return rows

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("--out",type=Path,default=Path.cwd())
    a=p.parse_args()
    exp=Experiment(a.model)
    meta=json.loads((a.out/(a.model+"-run.json")).read_text())
    dirs=np.load(a.out/(a.model+"-directions.npz"))
    exp.direction=torch.from_numpy(dirs["direction"]).cuda()
    exp.null=torch.from_numpy(dirs["random_direction"]).cuda()
    exp.threshold=meta["threshold"]
    for panel,rows in [("equal",same_value()),("natural",natural())]:
        (a.out/(panel+"-prompts.jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        d=pd.DataFrame(exp.score(rows))
        d.to_csv(a.out/(a.model+"-"+panel+".csv"),index=False)
        print(panel,len(rows),len(d),flush=True)

if __name__=="__main__":
    main()
