"""Closed-book answer generation and paired evidence-assisted verification."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

import runner


SCIQ = ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815")
SQUAD = ("rajpurkar/squad", "7b6d24c440a36b6815f21b70d25016731768db1f")
SETS = {"sciq_train": (*SCIQ, "train", 73407), "sciq_test": (*SCIQ, "test", 73408),
        "squad_val": (*SQUAD, "validation", 73409)}


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def excerpt(text):
    full = " ".join(text.split())
    short = " ".join(full.split()[:160])
    if len(short) > 1400:
        first = short[:1400]
        short = first if short[1400].isspace() else (first.rsplit(" ", 1)[0] if " " in first else first)
    return short, short != full


def passage_key(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def lexical(answer, passage):
    target = runner.archive.canonical(answer).split()
    words = runner.archive.canonical(passage).split()
    if not target:
        return False, 0.0
    found = (" " + " ".join(target) + " ") in (" " + " ".join(words) + " ")
    overlap = sum((Counter(target) & Counter(words)).values()) / len(target)
    return found, overlap


def select(source, dataset_name, n, exclusion=()):
    seen_q, seen_p = set(), set()
    for row in exclusion:
        seen_q.add(norm(row["question"]))
        seen_p.add(passage_key(excerpt(row["support"])[0]))
    order = list(range(len(source)))
    random.Random(SETS[dataset_name][3]).shuffle(order)
    rows = []
    for i in order:
        r = source[i]
        q = r["question"].strip()
        is_squad = dataset_name == "squad_val"
        support, truncated = excerpt(r["context"] if is_squad else r["support"])
        gold = list(r["answers"]["text"]) if is_squad else [r["correct_answer"]]
        qkey, pkey = norm(q), passage_key(support)
        if not qkey or not support or qkey in seen_q or pkey in seen_p or not any(norm(g) for g in gold):
            continue
        seen_q.add(qkey)
        seen_p.add(pkey)
        group = "squad:" + norm(r["title"]) if is_squad else "sciq:" + pkey
        rows.append({"uid":f"{dataset_name}:{i}", "dataset":dataset_name, "index":i, "support_idx":i,
                     "question":q, "aliases":gold, "evidence_group":group, "real_passage_hash":pkey,
                     "real_truncated":truncated, "_passage":support})
        if len(rows) == n:
            return rows
    raise ValueError(f"Only {len(rows)} distinct eligible rows in {dataset_name}.")


def distractors(rows):
    docs = [r["_passage"] for r in rows]
    vec = TfidfVectorizer(ngram_range=(1,2), lowercase=True, norm="l2")
    passage = vec.fit_transform(docs)
    query = vec.transform([r["question"] for r in rows])
    matches = (query @ passage.T).toarray()
    groups = np.array([r["evidence_group"] for r in rows])
    for i,r in enumerate(rows):
        eligible = groups != r["evidence_group"]
        if not eligible.any():
            raise ValueError("Need passages from at least two distinct groups for distractor selection.")
        matches[i,~eligible] = -np.inf
        j = int(np.argmax(matches[i]))
        decoy = rows[j]
        r.update(decoy_idx=decoy["index"], decoy_uid=decoy["uid"], decoy_group=decoy["evidence_group"],
                 decoy_passage_hash=decoy["real_passage_hash"], decoy_truncated=decoy["real_truncated"],
                 decoy_tfidf=float(matches[i,j]), _decoy=decoy["_passage"])
        assert r["real_passage_hash"] != r["decoy_passage_hash"]


def insert_passage(ctx, suffix, support):
    if not ctx.endswith(suffix):
        raise AssertionError("Unexpected target prefix")
    return ctx[:-len(suffix)] + f"Passage: {support}\n" + suffix if support else ctx


def build_tasks(rows, tok):
    tasks = []
    for i,r in enumerate(rows):
        q = r["question"].rstrip("?") + "?"
        a = r["answer"]
        r["replay_ok"] = True
        for ctx, support in (("none", ""),("real", r["_passage"]),("decoy",r["_decoy"])):
            if support:
                r[ctx+"_contains"],r[ctx+"_overlap"] = lexical(a,support)
                r[ctx+"_reference_covered"] = any(lexical(g,support)[0] for g in r["aliases"])
            p = insert_passage(runner.prompt(q,"nl"), f"Question: {q}\nAnswer:", support)
            encoded = runner.encode_replay(tok,p,a)
            r[ctx+"_sum_lp"] = r[ctx+"_mean_lp"] = None
            if encoded is None:
                r["replay_ok"] = False
            else:
                ids,n = encoded
                tasks.append((ids[:-1], n, ids[n:], i, ctx+"_sum_lp", "content", 1))
            for reverse,order in ((False,"tf"),(True,"ft")):
                labels = "False or True" if reverse else "True or False"
                tail = f"Question: {q}\nProposed answer: {a}\nJudgment ({labels}):"
                p = insert_passage(runner.verifier(q,a,reverse), tail, support)
                prefix = tok.encode(p, add_special_tokens=True)
                choices = [tok.encode(p+s,add_special_tokens=True) for s in runner.VERDICT]
                n = len(prefix)
                if any(s[:n] != prefix or len(s)<=n for s in choices):
                    raise ValueError("Verifier answer boundary unstable.")
                key = ctx+"_verify_"+order
                if all(len(s)==n+1 for s in choices):
                    tasks.append((prefix,n,[s[n] for s in choices],i,key,"paired_choice",0))
                else:
                    for sign,s in zip((1,-1),choices):
                        tasks.append((s[:-1],n,s[n:],i,key,"signed",sign))
    return sorted(tasks,key=lambda x:len(x[0]))


@torch.inference_mode()
def score(rows,model,tok,batch):
    tasks = build_tasks(rows,tok)
    for off in range(0,len(tasks),batch):
        part=tasks[off:off+batch]
        ids,mask=runner.pad_right([x[0] for x in part],tok,model.device)
        hidden=model.base_model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        positions=[(b,k) for b,(s,n,*_) in enumerate(part) for k in range(n-1,len(s))]
        ix,jx=zip(*positions)
        lp=model.get_output_embeddings()(hidden[list(ix),list(jx)]).float().log_softmax(-1)
        cursor=0
        for s,n,targets,i,key,kind,sign in part:
            if kind=="paired_choice":
                val = (lp[cursor,targets[0]]-lp[cursor,targets[1]]).item()
            else:
                t=torch.arange(len(targets),device=model.device)+cursor
                val=sign*lp[t,targets].sum().item()
            if kind=="content":
                rows[i][key]=val
                rows[i][key.replace("_sum_lp","_mean_lp")]=val/len(targets)
            else:
                rows[i][key]=rows[i].get(key,0.0)+val
            cursor+=len(s)-n+1
        assert cursor == len(lp)
    for r in rows:
        for ctx in ("none","real","decoy"):
            r[ctx+"_verify"]=(r[ctx+"_verify_tf"]+r[ctx+"_verify_ft"])/2


def generate_evidence(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM

    if not torch.cuda.is_available() or a.batch<1 or a.n<2:
        a.parser.error("A GPU, at least two items and a positive batch size are required.")
    if a.out.exists() or a.out.with_suffix(".meta.json").exists():
        raise FileExistsError(a.out)
    start=time.monotonic()
    repo,rev,split,seed=SETS[a.dataset]
    ds=load_dataset(repo,revision=rev,split=split)
    exclusion=load_dataset(repo,revision=rev,split="test") if a.dataset=="sciq_train" else ()
    rows=select(ds,a.dataset,a.n,exclusion)
    distractors(rows)
    for r in rows:
        r["model"]=a.model
    checkpoint,model_rev=runner.MODELS[a.model]
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(checkpoint,revision=model_rev)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token_id=tok.eos_token_id
    model=AutoModelForCausalLM.from_pretrained(checkpoint,revision=model_rev,torch_dtype=dtype,device_map={"":"cuda"}).eval()
    events,eos=runner.vocabulary(tok,model)
    t0=time.monotonic()
    runner.generate(rows,model,tok,events,eos,a.batch)
    torch.cuda.synchronize()
    t1=time.monotonic()
    score(rows,model,tok,a.batch)
    torch.cuda.synchronize()
    for r in rows:
        del r["_passage"],r["_decoy"]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=a.out.with_suffix(".partial")
    temp.write_text("".join(json.dumps(r,allow_nan=False,ensure_ascii=False)+"\n" for r in rows),
                    encoding="utf-8",newline="\n")
    temp.replace(a.out)
    meta={"dataset":repo,"revision":rev,"split":split,"model":checkpoint,"model_revision":model_rev,
          "n":len(rows),"batch":a.batch,"seed":seed,"dataset_fingerprint":ds._fingerprint,
          "excerpt_max_words":160,"excerpt_max_chars":1400,"gpu":torch.cuda.get_device_name(),
          "dtype":str(dtype),"peak_gib":torch.cuda.max_memory_allocated()/2**30,"seconds":time.monotonic()-start,
          "generation_seconds":t1-t0,"score_seconds":time.monotonic()-t1,"sha256":runner.sha(a.out.read_bytes()),
          "cohort_sha256":runner.sha("\n".join(f"{r['uid']} {r['decoy_uid']} {r['real_passage_hash']}" for r in rows).encode()),
          "sources":{f.name:runner.sha(f.read_bytes()) for f in map(Path,[__file__,runner.__file__,runner.archive.__file__])},
          "versions":{k:importlib.metadata.version(k) for k in ("torch","datasets","transformers","tokenizers","scikit-learn")}}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(json.dumps({k:meta[k] for k in ("model","dataset","split","n","seconds","sha256")}),flush=True)


def check_answer(args):

    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from analyze import apply_detector
    from retrieval_eval import COMPONENTS, rank_library, score_items

    q = args.question.strip()
    if not q or not torch.cuda.is_available():
        args.parser.error("A nonempty question and a CUDA GPU are required.")
    if args.corpus:
        docs = json.loads(args.corpus.read_text(encoding="utf-8"))
        if not isinstance(docs,list) or len(docs)<2 or not all(isinstance(t,str) and t.strip() for t in docs):
            args.parser.error("The corpus must contain at least two nonempty passage strings.")
        docs = [excerpt(d)[0] for d in docs]
        _, order = rank_library([q],docs)
        chosen = int(order[0,0])
        passage = docs[chosen]
    else:
        chosen = None
        passage = excerpt(args.passage)[0]
        if not passage:
            args.parser.error("The passage is empty.")
    fits = json.loads(args.weights.read_text(encoding="utf-8"))[args.model+"_"+args.label]
    name, rev = runner.MODELS[args.model]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(name,revision=rev)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=dtype,device_map={"":"cuda"}).eval()
    events, eos = runner.vocabulary(tok,model)
    record = {"question":q, "aliases":[]}
    runner.generate([record],model,tok,events,eos,1)
    # Identical answer and question in both calls. Only the verification passage changes.
    scores = {}
    for context,txt in (("closed",""),("retrieved",passage)):
        request = dict(uid="input", model=args.model, question=q, answer=record["answer"],
                       passage=txt, passage_hash=passage_key(txt))
        value = next(score_items([request],model,tok,1))
        scores[context] = value
    row = {**record, "unclean":not record["clean"], "no_replay":scores["closed"]["mean_lp"] is None}
    for key in ("mean_lp","sum_lp","verify"):
        row["none_"+key] = scores["closed"][key]
    for key in COMPONENTS:
        row["ctx_"+key] = scores["retrieved"][key]
    frame = pd.DataFrame([row])
    risks = {k:1-float(apply_detector(frame,fits[k])[0]) for k in ("closed","retrieved")}
    result = dict(question=q,answer=record["answer"],model=name,reference_rule=args.label,
                  passage_index=chosen,passage=passage,p_error_closed=risks["closed"],
                  p_error_with_passage=risks["retrieved"],calibration_source="SciQ train")
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


def main():
    root_parser = argparse.ArgumentParser(description=__doc__)
    commands = root_parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("generate", help='Generate fixed answers and score passage conditions')
    p.add_argument("--dataset",choices=SETS,required=True)
    p.add_argument("--model",choices=runner.MODELS,required=True)
    p.add_argument("--n",type=int,default=512)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--out",type=Path,required=True)
    p.set_defaults(handler=generate_evidence, parser=p)

    p = commands.add_parser("check", help='Generate a closed-book answer, then estimate its error probability with and without evidence')
    p.add_argument("--question", required=True)
    p.add_argument("--model", choices=["qwen", "llama"], default="qwen")
    p.add_argument("--label", choices=["exact", "containment"], default="exact")
    p.add_argument("--weights", type=Path, default=Path(__file__).parent/"retrieval/answer-confidence/coefficients.json")
    evidence = p.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--passage", help="An already retrieved passage")
    evidence.add_argument("--corpus", type=Path, help="UTF-8 JSON array of passage strings for question-only retrieval")
    p.set_defaults(handler=check_answer, parser=p)

    # Accept the original single-command invocation as well.
    argv = sys.argv[1:]
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["generate", *argv]
    args = root_parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    main()
