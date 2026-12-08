"""Independent six-group test and label-free neutral-reply controls."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from evaluate import Reader, distributions, trainprobe
from worlds import case, generate
from replicate import fresh, chat
from run import make_scenes


DOMAINS = [
    ("exhibit","gallery","fire water earth air light sound","tour","early late","host","Paula Leon","hall","Birch Pine"),
    ("ferry","line","blue red gold green silver white","sailing","first last","pier","Alder Hazel","port","Oslo Riga"),
    ("rehearsal","ensemble","brass strings voice winds drums keys","session","morning afternoon","room","East West","leader","Lynn Dana"),
    ("market","district","harbor river lake hill valley grove","shift","day night","supervisor","Joan Amir","stall","Maple Aspen"),
]


def six_worlds(n=10):
    rows=[]
    for item, field, groups, disc, opts, first, va, second, vb in DOMAINS:
        for i in range(n):
            scene=f"six-{item}-{i:02d}"
            rng=random.Random("fresh-six-207/"+scene)
            gs=rng.sample(groups.split(),6)
            choices=opts.split()
            small=set(rng.sample(range(6),2))
            if rng.randrange(2): small=set(range(6))-small
            cols=[]
            for k in (0,1):
                divergent=small if k==0 else set(range(6))-small
                tied=rng.sample(sorted(set(range(6))-divergent),6-len(divergent))
                starts={g:j%2 for j,g in enumerate(tied)}
                for g in divergent: starts[g]=rng.randrange(2)
                vals=(va,vb)[k].split()
                col=[vals[starts[g]^(j if g in divergent else 0)] for g in range(6) for j in range(2)]
                assert sorted(Counter(col).values())==[6,6]
                cols.append(col)
            order=rng.sample(range(12),12)
            rec="\n".join([f"Records for {item}:"]+[
                f"{field}={gs[j//2]}, {disc}={choices[j%2]}, {first}={cols[0][j]}, {second}={cols[1][j]}" for j in order])
            for g in range(6):
                for k,target in enumerate((first,second)):
                    rows.append(case(scene,"balanced",str(k),item,f"What is the {target} of my {item}?",
                        f"Which {field}?",gs[g]+".",rec,sorted(set(cols[k])),disc,choices,
                        cols[k][2*g:2*g+2],group=g,prop=k))
    return rows


def calibration(reader):
    original=[fresh(s) for s in make_scenes() if s["split"]=="cal"]
    mixed=generate("calibration",4)
    fits={}
    for name,msgs,ys in [("original_mid",[chat(s) for s in original],[s["split_answer"] for s in original]),
                           ("retrained_mid",[r["messages"] for r in mixed],[r["different"] for r in mixed])]:
        _,_,acts=reader.read(msgs,True)
        fits[name]=trainprobe(acts["mid"],ys)
    return fits


@torch.inference_mode()
def main(args):
    reader=Reader(args.model)
    fits=calibration(reader)
    rows=six_worlds()
    out=[{k:r[k] for k in ("scene_id","dataset","variant","domain","group","prop","different")} for r in rows]
    for neutral in (False,True):
        mrows=[dict(r,messages=r["messages"][:-1]+[dict(role="user",content="I don't recall.")]) for r in rows] if neutral else rows
        _,ent,act=reader.read([r["messages"] for r in mrows],True)
        scores={k:fit(act["mid"]) for k,fit in fits.items()}
        scores["first_entropy"]=ent
        scores["self_ask"]=np.array([v[0] for v in distributions(reader,mrows,"action")])
        for i,r in enumerate(out):
            for k,v in scores.items():
                if neutral: r["neutral_"+k]=r[k]-float(v[i])
                else: r[k]=float(v[i])
    (args.out/f"{args.model}-six.json").write_text(json.dumps(out))
    print(args.model,len(rows),"six-group states",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
