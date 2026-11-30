"""Measure strict NLI agreement for the four archived NQ draws without drawing more answers."""
import argparse
import gzip
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

CHECKPOINT = "microsoft/deberta-large-mnli"
REVISION = "7296194b9009373def4f7c5dad292651e4b5cf4e"
PAIRS = list(combinations(range(5), 2))


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        return [json.loads(line) for line in source]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(path), "wb", mtime=0) as target:
        for row in rows:
            target.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf8"))


def prepare(paths, out):
    rows = []
    for path in paths:
        archive = json.loads(path.read_text(encoding="utf8"))
        model = archive["metadata"]["model"]
        for row in archive["rows"]:
            answers = [row["greedy"]["text"], *(draw["text"] for draw in row["draws"])]
            if len(answers) != 5:
                raise ValueError("Require exactly one greedy answer and four draws.")
            rows.append(dict(model=model, uid="nq:" + str(row["index"]), question=row["question"], answers=answers))
    if len(rows) != len({(r["model"], r["uid"]) for r in rows}):
        raise ValueError("Duplicate model/question")
    write_rows(out, rows)


def semantic_scores(answers, relation):
    """Use complete-link first-fit clusters in original draw order, excluding the greedy item."""
    clusters = []
    for i in range(1, 5):
        for cluster in clusters:
            if all(relation[min(i,j), max(i,j)] for j in cluster):
                cluster.append(i)
                break
        else:
            clusters.append([i])
    agreement = sum(relation[0, i] for i in range(1, 5))/4 if answers[0].strip() else 0.
    entropy = -sum((len(group)/4) * math.log(len(group)/4) for group in clusters)/math.log(4)
    cluster_ids = [next(k for k,g in enumerate(clusters) if i in g) for i in range(1, 5)]
    return agreement, entropy, cluster_ids


def score(path, out, batch):
    import time
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if batch < 1 or not torch.cuda.is_available():
        raise ValueError("Require a CUDA GPU and a positive batch size.")
    start = time.monotonic()
    rows = read_rows(path)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, revision=REVISION)
    model.cuda().eval()
    labels = {int(k): str(v).lower() for k,v in model.config.id2label.items()}
    if labels != {0: "contradiction", 1: "neutral", 2: "entailment"}:
        raise ValueError(f"Unexpected NLI class map: {labels}")
    # Deduplicate ordered premise/hypothesis pairs for exact reproducibility across model records.
    tasks = {}
    for row in rows:
        answers = [s.strip() for s in row["answers"]]
        order = []
        for i,j in PAIRS:
            a,b = answers[i], answers[j]
            if a == b:
                order.append("identical")
            elif not a or not b:
                order.append("empty")
            else:
                prefix = row["question"].strip() + " "
                directed = [(prefix+a,prefix+b), (prefix+b,prefix+a)]
                order.append([tasks.setdefault(t, len(tasks)) for t in directed])
        row["pair_order"] = order
    ordered = list(tasks)
    indices = sorted(range(len(ordered)), key=lambda i: sum(len(s) for s in ordered[i]))
    decisions = [-1] * len(ordered)
    longest = 0
    with torch.inference_mode():
        for first in range(0,len(ordered),batch):
            group = indices[first:first+batch]
            premise, hypothesis = zip(*(ordered[i] for i in group))
            encoded = tokenizer(list(premise), list(hypothesis), return_tensors="pt",
                                padding=True, truncation=False)
            length = encoded["input_ids"].shape[1]
            longest = max(longest,length)
            if length > model.config.max_position_embeddings:
                raise ValueError(f"NLI input too long: {length}")
            result = model(**encoded.to("cuda")).logits.argmax(dim=-1).tolist()
            for i,v in zip(group,result):
                decisions[i]=v
    assert -1 not in decisions
    results = []
    for row in rows:
        relation, trace = {}, []
        for pair, order in zip(PAIRS, row["pair_order"]):
            if isinstance(order, str):
                relation[pair] = order == "identical"
                trace.append("I" if relation[pair] else "E")
            else:
                a,b = (decisions[k] for k in order)
                relation[pair] = a == b == 2
                trace.append(str(a)+str(b))
        agreement, entropy, groups = semantic_scores(row["answers"], relation)
        results.append(dict(model=row["model"],uid=row["uid"],semantic_agreement=agreement,
                            semantic_draw_entropy=entropy,draw_clusters=groups,ordered_pair_classes=trace))
    write_rows(out,results)
    meta = dict(model=CHECKPOINT,revision=REVISION,labels=labels,gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,transformers=transformers.__version__,seconds=time.monotonic()-start,
                batch=batch,dtype=str(next(model.parameters()).dtype),n_rows=len(rows),
                directed_nli_pairs=len(ordered),longest_tokenized_pair=longest,
                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps(meta),flush=True)


def evaluate(paths, nli, out):
    import numpy as np
    import pandas as pd
    import analyze

    sem = pd.DataFrame(read_rows(nli))
    data = {}
    for path in paths:
        model, rows = analyze.archive_frame(path)
        archive = json.loads(path.read_text(encoding="utf8"))
        literal = {"nq:"+str(r["index"]): bool(r["greedy"]["text"].strip()) and all(
            s["text"].strip() == r["greedy"]["text"].strip() for s in r["draws"]) for r in archive["rows"]}
        rows["literal_agreement4"] = rows.uid.map(literal)
        sub = sem.loc[sem.model == model]
        if set(rows.uid) != set(sub.uid):
            raise ValueError("The NLI and archive cohorts differ")
        data[model] = rows.merge(sub,on="uid",validate="one_to_one").sort_values("question_key").reset_index(drop=True)
    if len(data)!=2 or len(sem)!=sum(len(d) for d in data.values()):
        raise ValueError("Require the two archived checkpoints and a complete NLI result")
    base = analyze.ARCH_BASE
    lex = analyze.ARCH_AGREE
    nli_features = ["semantic_agreement", "semantic_draw_entropy"]
    specs = dict(base=base, lexical=base+lex, semantic=base+nli_features, lexical_semantic=base+lex+nli_features)
    diffs = [("lexical","base"), ("semantic","base"), ("semantic","lexical"), ("lexical_semantic","lexical")]
    results = {k: [] for k in ("metrics","contrasts","predictions")}
    out.mkdir(parents=True,exist_ok=True)
    for model,dst in data.items():
        src = next(d for m,d in data.items() if m!=model)
        assert src.question_key.equals(dst.question_key) and not dst.question_key.duplicated().any()
        fold = analyze.fold_ids(dst.question_key,2)
        splits = [(np.flatnonzero(fold!=i),np.flatnonzero(fold==i)) for i in range(2)]
        analyze.evaluate(src,dst,splits,specs,diffs,model,"other_checkpoint_2fold","question_key",results,analyze.B)
    for key,rows in results.items():
        pd.DataFrame(rows).to_csv(out/(key+(".csv.gz" if key=="predictions" else ".csv")),index=False)

    from sklearn.metrics import roc_auc_score
    predictions = pd.DataFrame(results["predictions"])
    subgroup_rows = []
    for model, dst in data.items():
        for name, mask in [("literal_4of4",dst.literal_agreement4),
                           ("normalized_4of4",dst.greedy_agreement==1),
                           ("nli_4of4",dst.semantic_agreement==1)]:
            group = dst[(~dst["empty"].astype(bool)) & mask]
            for label in analyze.OUTCOMES:
                trained = predictions[(predictions.model==model)&(predictions.label==label)&(predictions.method=="base")]
                p = trained.set_index("uid").p.reindex(group.uid)
                if p.isna().any():
                    raise ValueError("Missing previously fitted baseline predictions")
                positive = int(group[label].sum())
                errors = len(group)-positive
                # AUC on tiny subgroups is too unstable for the descriptive cutoff agreed in advance.
                auc = roc_auc_score(group[label],p) if min(positive,errors)>=10 else float("nan")
                subgroup_rows.append(dict(model=model,group=name,label=label,n=len(group),matches=positive,
                                          misses=errors,base_auroc=auc))
    pd.DataFrame(subgroup_rows).to_csv(out/"four-agree.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    a = modes.add_parser("prepare")
    a.add_argument("archives",type=Path,nargs=2)
    b = modes.add_parser("score")
    b.add_argument("input",type=Path)
    b.add_argument("--batch",default=64,type=int)
    c = modes.add_parser("evaluate")
    c.add_argument("archives",type=Path,nargs=2)
    c.add_argument("--nli",type=Path,required=True)
    for mode in (a,b,c):
        mode.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="prepare":
        prepare(args.archives,args.out)
    elif args.mode=="score":
        score(args.input,args.out,args.batch)
    else:
        evaluate(args.archives,args.nli,args.out)

