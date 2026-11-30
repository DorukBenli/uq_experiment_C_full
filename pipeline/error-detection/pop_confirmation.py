"""Prepare a third held-out PopQA corpus and apply the original error-detection runner."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import time
import unicodedata

import runner
import numpy as np
import pandas as pd

from analyze import (B, OUTCOMES, apply_detector, bootstrap_weights, fresh_frame,
                     metrics_long, score_metrics)
from audits import nonlinear_predict


REV="098765c79ea10a2cb19c828324e33281b8336ec0"
TSV_SHA="9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"
SEED=73413


def norm(text):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold()))


def read(path):
    data=path.read_bytes()
    if path.suffix==".gz":
        data=gzip.decompress(data)
    return [json.loads(line) for line in data.decode("utf8").splitlines() if line]


def bytes_rows(rows):
    return "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows).encode()


def prepare(args):
    if runner.sha(args.tsv.read_bytes())!=TSV_SHA:
        raise ValueError("PopQA source bytes do not match pinned TSV")
    with args.tsv.open(encoding="utf8",newline="") as f:
        corpus=list(csv.DictReader(f,delimiter="\t"))
    pairs,nq,wq=map(read,(args.pairs,args.nq,args.wq))
    if (len(pairs),len(nq),len(wq))!=(256,768,768):
        raise ValueError("Expected the complete three exclusion cohorts")
    exclude=[p[k] for p in pairs for k in ("q0","q1")]+[r["question"] for r in nq+wq]
    excluded={norm(q) for q in exclude}
    archive_excluded={runner.archive.canonical(q,False) for q in exclude}
    objects,aliases=defaultdict(set),defaultdict(list)
    for row in corpus:
        q=norm(row["question"])
        objects[q].add(row["obj_id"])
        aliases[q].extend([row["obj"],*json.loads(row["possible_answers"])])
    order=list(range(len(corpus)))
    random.Random(SEED).shuffle(order)
    selected,seen,also_seen=[],set(),set()
    for i in order:
        row=corpus[i]
        q=row["question"].strip()
        k=norm(q)
        ak=runner.archive.canonical(q,False)
        if not k or not ak or k in seen or ak in also_seen or k in excluded or ak in archive_excluded:
            continue
        if len(objects[k])!=1 or any(c in q for c in "\t\r\n|"):
            continue
        gold=list(dict.fromkeys(a.strip() for a in aliases[k] if runner.archive.canonical(a)))
        if not gold:
            continue
        seen.add(k)
        also_seen.add(ak)
        selected.append(dict(index=i,question=q,aliases=gold,popqa_id=row["id"],subject_id=row["subj_id"],
                             object_id=row["obj_id"],relation=row["prop"],subject_pop=int(row["s_pop"])))
        if len(selected)==768:
            break
    if len(selected)!=768:
        raise ValueError("Insufficient independent questions")
    raw=bytes_rows(selected)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes(gzip.compress(raw,mtime=0) if args.out.suffix==".gz" else raw)
    meta=dict(dataset="akariasai/PopQA",revision=REV,tsv_sha256=TSV_SHA,source_records=len(corpus),seed=SEED,
        excluded_pair_questions=len(pairs)*2,excluded_nq=len(nq),excluded_wq=len(wq),
        conflict_surface_questions=sum(len(v)>1 for v in objects.values()),n=len(selected),
        cohort_sha256=runner.sha(raw),compressed_sha256=runner.sha(args.out.read_bytes()),
        sources={p.name:runner.sha(p.read_bytes()) for p in (args.pairs,args.nq,args.wq)},
        relations=dict(Counter(r["relation"] for r in selected)))
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps(meta))


def score(args):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    if not torch.cuda.is_available() or args.batch<1 or args.out.exists() or args.out.with_suffix(".meta.json").exists():
        raise ValueError("Use CUDA, positive batch size and new output path")
    start=time.monotonic()
    rows=read(args.cohort)
    if len(rows)!=768 or len({norm(r["question"]) for r in rows})!=768:
        raise ValueError("Expected a fixed 768-question cohort")
    cohort_digest=runner.sha(bytes_rows(rows))
    mapping=runner.swaps(rows)
    for i,r in enumerate(rows):
        r.update(uid=f"pop:{r['index']}",dataset="pop",model=args.model,
                 swapped_uid=f"pop:{rows[mapping[i][0]]['index']}",swap_block=f"pop:{mapping[i][1]}")
    checkpoint,rev=runner.MODELS[args.model]
    tok=AutoTokenizer.from_pretrained(checkpoint,revision=rev)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(checkpoint,revision=rev,torch_dtype=dtype,device_map={"":"cuda"}).eval()
    events,eos=runner.vocabulary(tok,model)
    times={}
    for name,func,params in (("generation",runner.generate,(rows,model,tok,events,eos,args.batch)),
                  ("replay",runner.replay,(rows,model,tok,events,mapping,args.batch)),
                  ("verifier",runner.verify,(rows,model,tok,mapping,args.batch))):
        t=time.monotonic()
        func(*params)
        torch.cuda.synchronize()
        times[name]=time.monotonic()-t
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".partial")
    tmp.write_bytes(bytes_rows(rows))
    tmp.replace(args.out)
    meta=dict(model=checkpoint,revision=rev,dataset="akariasai/PopQA",dataset_revision=REV,split="test",n=len(rows),
        seed=SEED,batch=args.batch,tsv_sha256=TSV_SHA,prepared_cohort_sha256=cohort_digest,
        gpu=torch.cuda.get_device_name(),dtype=str(dtype),peak_gib=torch.cuda.max_memory_allocated()/2**30,
        seconds=time.monotonic()-start,times=times,eos=eos,events=events,
        cohort_sha256=runner.sha("\n".join(f"{r['uid']} {r['swapped_uid']}" for r in rows).encode()),
        sources={p.name:runner.sha(p.read_bytes()) for p in map(Path,[__file__,runner.__file__,runner.archive.__file__])},
        output_sha256=runner.sha(args.out.read_bytes()),
        versions={k:importlib.metadata.version(k) for k in ["torch","transformers","tokenizers","huggingface-hub"]})
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps({k:meta[k] for k in ("model","n","gpu","seconds","output_sha256")}))


def evaluate_confirmation(args):
    original=pd.read_csv(args.frozen/"nonlinear.csv")
    records, raw_scores, counts, predictions=[], [], [], []
    for path in args.popqa:
        target=fresh_frame(path)
        model=target.model.iloc[0]
        if target.dataset.iloc[0] not in ("pop","popqa"):
            raise ValueError("Supply only PopQA target generations")
        src=fresh_frame(args.raw/(model+"-nq.jsonl"))
        old=fresh_frame(args.raw/(model+"-wq.jsonl"))
        old=old[~old.swap_block.isin(old.loc[old.question_key.isin(src.question_key),"swap_block"])]
        bundle_path=args.frozen/(model+"-detectors.json")
        bundle=json.loads(bundle_path.read_text(encoding="utf-8"))
        uid_hash=hashlib.sha256("\n".join(src.uid).encode()).hexdigest()
        if bundle["checkpoint"]!=model or bundle["source_uids_sha256"]!=uid_hash:
            raise ValueError("Frozen calibrator or source UID mismatch")
        overlap=target.question_key.isin(set(src.question_key)|set(old.question_key))
        target=target[~target.swap_block.isin(target.loc[overlap,"swap_block"])].reset_index(drop=True)
        weights=bootstrap_weights(target.swap_block,B)
        counts.append(dict(model=model,initial_n=len(overlap),direct_overlaps=int(overlap.sum()),n=len(target),
            blocks=target.swap_block.nunique(),detector_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest()))
        for label in OUTCOMES:
            y=target[label].to_numpy(int)
            for family in ("logistic","boost"):
                perf={}
                for method in ("strong","augmented"):
                    if family=="logistic":
                        p=apply_detector(target,bundle["outcomes"][label][method])
                    else:
                        combined=pd.concat([old,target],ignore_index=True)
                        combined_score=nonlinear_predict(src,combined,label,method)
                        old_p=combined_score[:len(old)]
                        brier=np.mean((old[label].to_numpy(int)-old_p)**2)
                        check=original[(original.model==model)&(original.label==label)&(original.method==method)&
                                       (original.metric=="brier")].value.item()
                        np.testing.assert_allclose(brier,check,atol=1e-12,rtol=1e-12)
                        p=combined_score[len(old):]
                    perf[method]=score_metrics(y,p,weights)
                    predictions.extend(dict(model=model,label=label,estimator=family,method=method,uid=uid,
                                            y=int(yy),p=float(pp)) for uid,yy,pp in zip(target.uid,y,p))
                perf["augmented_minus_strong"]=perf["augmented"]-perf["strong"]
                for method,mat in perf.items():
                    records.extend(dict(model=model,label=label,estimator=family,method=method,n=len(y),
                        positive=int(y.sum()),errors=int(len(y)-y.sum()),blocks=target.swap_block.nunique(),
                        **entry) for entry in metrics_long(mat))
            if model=="llama":
                names=["own_bar_literal","own_bar_printed"]
                present=np.isfinite(target[names].to_numpy(float)).all(axis=1)
                d=target[present]
                w=bootstrap_weights(d.swap_block,B)
                perf={name:score_metrics(d[label].to_numpy(int),d[name].to_numpy(float),w,False) for name in names}
                perf["printed_minus_literal"]=perf[names[1]]-perf[names[0]]
                for feature,matrix in perf.items():
                    raw_scores.extend(dict(model=model,label=label,feature=feature,n=len(d),
                        positive=int(d[label].sum()),all_n=len(target),**entry) for entry in metrics_long(matrix))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [("metrics.csv",records),("overlap.csv",counts),("raw.csv",raw_scores),
                      ("predictions.csv.gz",predictions)]:
        if rows:
            pd.DataFrame(rows).to_csv(args.out/name,index=False)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    prep=commands.add_parser("prepare")
    for f in ("tsv","pairs","nq","wq","out"):
        prep.add_argument("--"+f,type=Path,required=True)
    run=commands.add_parser("score")
    run.add_argument("--cohort",type=Path,required=True)
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--model",choices=runner.MODELS,required=True)
    run.add_argument("--batch",type=int,default=16)
    prep.set_defaults(handler=prepare)
    run.set_defaults(handler=score)

    parser = commands.add_parser("evaluate", help='Confirm the WebQuestions-selected SmolLM result on independent PopQA generations')
    parser.add_argument("popqa",type=Path,nargs="+")
    parser.add_argument("--raw",type=Path,required=True,help="Directory with original model-nq/wq.jsonl")
    parser.add_argument("--frozen",type=Path,required=True,help="Original outputs/fresh directory")
    parser.add_argument("--out",type=Path,required=True)
    parser.set_defaults(handler=evaluate_confirmation)
    args = root_parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    main()
