"""Q26 controlled source edits with fixed Phase III SQuAD answers and heads."""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
sys.path.insert(0, str(PIPE / "error-detection"))
import evidence_qa as ev
import runner
from analyze import apply_detector
from retrieval_eval import COMPONENTS, read_jsonl, score_items, write_jsonl

SEED = 260612
STATES = ["C0", "C1", "C2", "C3", "C4"]
MODELS = ("qwen", "llama")
LABELS = ("exact", "containment")
ORDERS = ("verify_tf", "verify_ft")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def frozen(model):
    return read_jsonl(PIPE / "error-detection/outputs" / f"evidence-{model}-squad_val.jsonl")


def pattern(words):
    words = sorted({s.strip() for s in words if s.strip()}, key=lambda s: (-len(s), s))
    if not words:
        return re.compile(r"(?!)")
    choices = "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in words)
    return re.compile(r"(?<!\w)(?:" + choices + r")(?!\w)", re.I)


def kind(text, doc):
    if re.fullmatch(r"(?:1[0-9]|20)\d{2}", text.strip()):
        return "YEAR"
    if re.fullmatch(r"\d+(?:[.,]\d+)*", text.strip()):
        return "NUMBER"
    for ent in doc.ents:
        if ent.text.casefold() == text.casefold():
            return ent.label_
    return None


def replacement(old, entity_type, pool, article, forbidden, passage, rng):
    if not entity_type:
        return None
    ban = {ev.norm(w) for w in forbidden + [old]}
    choices = []
    for text, label, group in pool:
        if label != entity_type or ev.norm(text) in ban or pattern([text]).search(passage):
            continue
        if abs(len(text.split()) - len(old.split())) > 1:
            continue
        if entity_type in ("NUMBER", "YEAR"):
            first, second = [float(x.replace(",", "")) for x in (text,old)]
            if first == second or (entity_type == "NUMBER" and len(str(int(first))) != len(str(int(second)))):
                continue
        choices.append((group != article, text))
    if choices:
        best = min(x[0] for x in choices)
        return rng.choice(sorted({x[1] for x in choices if x[0] == best}))
    return None


def source(row, raw, nlp):
    original = raw["context"]
    p = ev.excerpt(original)[0]
    assert raw["question"].strip() == row["question"] and ev.passage_key(p) == row["real_passage_hash"]
    doc = nlp(p)
    spans = []
    for a, i in zip(raw["answers"]["text"], raw["answers"]["answer_start"]):
        if original[i:i+len(a)] != a or not a.strip():
            continue
        # The legacy excerpt collapsed whitespace and stopped at 160 words / 1400 chars.
        start = len(" ".join(original[:i].split())) + int(i > 0 and original[i-1].isspace())
        gold = " ".join(a.split())
        if p[start:start+len(gold)] == gold:
            spans.append((start,gold))
    return dict(p=p,doc=doc,spans=spans,group=row["evidence_group"])


def make_edits(row, s, pool):
    p, doc, spans = s["p"],s["doc"],s["spans"]
    a, aliases = row["answer"].strip(), [" ".join(g.split()) for g in row["aliases"]]
    rng = random.Random(f"{SEED}/{row['uid']}/{row['model']}")
    result = {k:p for k in STATES}
    reasons = {k:[] for k in STATES}
    start, gold = spans[0] if spans else (-1,aliases[0])
    typ = kind(gold,doc)
    gold_re = pattern(aliases)
    distractor = control = other = None
    if not spans or not a:
        for k in STATES:
            reasons[k].append("span_outside_excerpt" if not spans else "empty_answer")
    sent = next((v for v in doc.sents if v.start_char<=start and start+len(gold)<=v.end_char),None)
    if sent:
        result["C1"] = (p[:sent.start_char].rstrip()+" "+p[sent.end_char:].lstrip()).strip()
    if not sent or not result["C1"] or pattern(aliases+[a]).search(result["C1"]):
        reasons["C1"].append("no_clean_sentence_deletion")
    if row["exact"]:
        distractor = replacement(gold,typ,pool,s["group"],aliases+[a],p,rng)
        if not distractor:
            reasons["C3"].append("no_same_type_distractor")
        else:
            result["C3"] = gold_re.sub(lambda _:distractor,p)
    else:
        result["C2"] = gold_re.sub(lambda _:a,p)
    altered = "C3" if row["exact"] else "C2"
    if gold_re.search(result[altered]) or result[altered]==p:
        reasons[altered].append("replacement_failed_or_alias_survived")
    # Avoid editing any entity in the gold sentence or mentioned in the question/answer.
    for ent in doc.ents:
        if not typ or kind(ent.text,doc)!=typ or (sent and ent.sent.start==sent.start):
            continue
        if pattern([ent.text]).search(" ".join(aliases+[a,row["question"]])):
            continue
        substitute = replacement(ent.text,typ,pool,s["group"],aliases+[a],p,rng)
        if substitute:
            other,control = ent.text,substitute
            result["C4"] = p[:ent.start_char]+control+p[ent.end_char:]
            break
    if not control:
        reasons["C4"].append("no_same_type_nonanswer_control")
    for state, text in result.items():
        if len(text)>1400 or len(text.split())>160:
            reasons[state].append("excerpt_budget")
        yield dict(uid=row["uid"],model=row["model"],group=s["group"],condition=state,
                   question=row["question"],original=p,passage=text,g=gold,a=row["answer"],
                   gold_start=start,aliases=aliases,d=distractor,control_from=other,control_to=control,
                   answer_type=typ,exact=row["exact"],containment=row["containment"],
                   intended_relation=("unresolved" if state=="C1" else "supports" if state=="C2"
                       else "contradicts" if state=="C3" else "supports" if row["exact"] else "contradicts"),
                   valid=not reasons[state], reasons=reasons[state])


def prepare(out):
    import spacy
    from datasets import load_dataset
    ds = load_dataset(ev.SQUAD[0],revision=ev.SQUAD[1],split="validation")
    nlp = spacy.load("en_core_web_sm")
    records = frozen("qwen")
    sources = {r["uid"]:source(r,ds[r["index"]],nlp) for r in records}
    assert len(sources)==512 and len({s["group"] for s in sources.values()})==48
    pool = [(g,kind(g,s["doc"]),s["group"]) for s in sources.values() for _,g in s["spans"]]
    idx = read_jsonl(PIPE/"error-detection/retrieval/squad_val.index.jsonl")
    docs = [sources[r["uid"]]["p"] for r in records]
    tf = TfidfVectorizer(ngram_range=(1,2),lowercase=True,norm="l2")
    mat = tf.fit_transform(docs)
    Q = tf.transform([r["question"] for r in records])
    cos = (Q@mat.T).toarray()
    order = {r["uid"]:i for i,r in enumerate(records)}
    manifest = {r["uid"]:r for r in idx}
    all_edits = []
    for model in MODELS:
        for r in frozen(model):
            uid=r["uid"]
            s=sources[uid]
            assert ev.passage_key(s["p"])==r["real_passage_hash"]
            i=order[uid]
            original=manifest[uid]
            ranked=np.sort(cos[i])
            np.testing.assert_allclose([ranked[-1],ranked[-1]-ranked[-2]],
                                       [original["cosine"],original["margin"]],atol=1e-10)
            competitor=np.max(np.delete(cos[i],i))
            edits=list(make_edits(r,s,pool))
            sims=(tf.transform([e["passage"] for e in edits])@Q[i].T).toarray().ravel()
            for e,sim in zip(edits,sims):
                e.update(cosine=float(sim),margin=float(sim-competitor),intact_cosine=original["cosine"],
                         intact_margin=original["margin"],passage_hash=digest(e["passage"]))
            all_edits.extend(edits)
    write_jsonl(out/"edits.jsonl",all_edits)
    print(pd.DataFrame(all_edits).groupby(["model","condition"]).valid.agg(["sum","size"]))


def score(out,model):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    edits=[e for e in read_jsonl(out/"edits.jsonl") if e["valid"] and e["model"]==model]
    answers={r["uid"]:r for r in frozen(model)}
    heads=json.loads((PIPE/"missing-evidence/calibration/heads.json").read_text())
    checkpoint,revision=runner.MODELS[model]
    tok=AutoTokenizer.from_pretrained(checkpoint,revision=revision)
    tok.pad_token=tok.pad_token or tok.eos_token
    cache_file=out/(model+"-features.jsonl")
    cache={(x["uid"],x["passage_hash"]):x for x in read_jsonl(cache_file)} if cache_file.exists() else {}
    pending={}
    runtime=None
    for e in edits:
        r=answers[e["uid"]]
        key=e["uid"],e["passage_hash"]
        if e["passage"]==e["original"]:
            cache[key]={k:r["real_"+k] for k in (*COMPONENTS,*ORDERS)}
        elif key not in cache:
            pending[key]=dict(uid=e["uid"],model=model,question=r["question"],answer=r["answer"],
                              passage=e["passage"],passage_hash=e["passage_hash"])
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError("Attach a CUDA runtime to replay the frozen checkpoints.")
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        runtime=AutoModelForCausalLM.from_pretrained(checkpoint,revision=revision,torch_dtype=dtype,
                                                     device_map={"":"cuda"}).eval()
        items=list(pending.values())
        for i in range(0,len(items),32):
            rows=list(score_items(items[i:i+32],runtime,tok,4,include_label_orders=True))
            with cache_file.open("a",encoding="utf8") as h:
                for x in rows:
                    cache[x["uid"],x["passage_hash"]]=x
                    h.write(json.dumps(x,allow_nan=False)+"\n")
    rows=[]
    for e in edits:
        r=answers[e["uid"]]
        row={k:r[k] for k in heads[model+"_exact"]["closed"]["features"] if k in r}
        row.update(unclean=not r["clean"],no_replay=r["none_mean_lp"] is None)
        row.update({k:e[k] for k in ("uid","model","group","condition","exact","containment","passage_hash")})
        features=cache[e["uid"],e["passage_hash"]]
        row.update({"ctx_"+k:features[k] for k in (*COMPONENTS,*ORDERS)})
        row.update(retrieval_cosine=e["cosine"],retrieval_margin=e["margin"],
                   intact_cosine=e["intact_cosine"],intact_margin=e["intact_margin"])
        rows.append(row)
    frame=pd.DataFrame(rows)
    for label in LABELS:
        spec=heads[model+"_"+label]
        frame["closed_"+label]=apply_detector(frame,spec["closed"])
        for policy in ("intact_strength","mixed_strength"):
            frame[policy+"_"+label]=apply_detector(frame,spec[policy])
            fixed=frame.assign(retrieval_cosine=frame.intact_cosine,retrieval_margin=frame.intact_margin)
            frame[policy+"_fixed_"+label]=apply_detector(fixed,spec[policy])
    frame.to_csv(out/(model+"-scores.csv"),index=False)
    print(model,len(frame),"scored rows")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["prepare",*MODELS])
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.step=="prepare":
        prepare(args.out)
    else:
        score(args.out,args.step)
