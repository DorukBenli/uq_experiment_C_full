"""Directed entailment and frequency/probability uncertainty on saved draws.

Compare the raw pooled answer strings for SEA, individual-reader strings
for direct SE and Hou, and clarifying question + response for INTENT-SIM.
No references, private assignments or reader correctness are inputs here.
"""
from collections import defaultdict, OrderedDict
from pathlib import Path
import argparse
import json
import re
import sys
import time
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from queues import ROOT
from dialogues import digest
from sampling import write_record, seconds
from draw import read_json, run_path, drawn, GENERATOR
from cross import MEMBERS, MODES, pool
import panels
import sea
import clarification
from matching import correct

REV = "7296194b9009373def4f7c5dad292651e4b5cf4e"
SCOPE = "directed-pairs-v1"


class Entailment:
    def __init__(self, root=ROOT):
        path = Path(read_json(root / "model_paths.json")["nli"])
        if path.name != REV:
            raise ValueError("Incorrect classifier revision")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float16, device_map={"": "cuda:0"}, local_files_only=True,
            weights_only=True).eval().requires_grad_(False)
        labels = {v.upper():int(k) for k,v in self.net.config.id2label.items()}
        self.ent = labels["ENTAILMENT"]
        self.cache = OrderedDict()
        self.cost = defaultdict(float)
        print("NLI snapshot", REV, labels, flush=True)

    @torch.inference_mode()
    def infer(self, pairs, maximum):
        # Record every directed relation needed for an exact partition. Use a
        # bounded cache across states with identical strings (e.g., yes and no).
        result, pending = {}, []
        for key in sorted(set(pairs)):
            a,b = key
            tag = (a,b,maximum)
            if a == b:
                result[key] = True
            elif tag in self.cache:
                result[key] = self.cache[tag]
            else:
                pending.append(key)
        pending.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
        if not pending:
            return result
        start = seconds()
        for j in range(0, len(pending), 8192):
            chunk = pending[j:j+8192]
            fields = self.tok([a for a,b in chunk], [b for a,b in chunk],
                              padding=False, truncation="longest_first", max_length=maximum,
                              return_attention_mask=True, return_token_type_ids=False)
            lengths = [len(row) for row in fields["input_ids"]]
            order = sorted(range(len(chunk)), key=lambda i:lengths[i])
            start_idx = 0
            while start_idx < len(order):
                subset = order[start_idx:start_idx+256]
                while len(subset)*lengths[subset[-1]] > 12800:
                    subset = subset[:len(subset)//2]
                width = lengths[subset[-1]]
                ids = np.full((len(subset), width),self.tok.pad_token_id,dtype=np.int64)
                mask = np.zeros_like(ids)
                for i,u in enumerate(subset):
                    ids[i,:lengths[u]] = fields["input_ids"][u]
                    mask[i,:lengths[u]] = 1
                outputs = self.net(input_ids=torch.as_tensor(ids,device=self.net.device),
                                   attention_mask=torch.as_tensor(mask,device=self.net.device)).logits
                if not torch.isfinite(outputs).all():
                    raise FloatingPointError("Nonfinite classifier logits")
                choices = (outputs.argmax(-1) == self.ent).tolist()
                for u, decision in zip(subset,choices):
                    a,b = chunk[u]
                    result[a,b] = decision
                    self.cache[a,b,maximum] = decision
                self.cost["batches"] += 1
                self.cost["tokens"] += sum(lengths[i] for i in subset)
                self.cost["pairs"] += len(subset)
                self.cost["at_cap"] += sum(lengths[i] == maximum for i in subset)
                start_idx += len(subset)
        self.cost["seconds"] += seconds() - start
        while len(self.cache) > 350000:
            self.cache.popitem(last=False)
        return result

    def verify(self):
        examples = [
            ("Alice owns a red car.", "Alice owns a car."),
            ("Alice owns a car.", "Alice owns a red car."),
            ("The answer is yes.", "The answer is no."),
            ("The answer is 2018.", "The answer is 2019."),
            ("United States", "United States of America"),
            ("America/New_York", "America/Chicago"),
            ("Which year?\n2019", "Which year?\n2020"),
        ]
        both = self.infer(examples + [(b,a) for a,b in examples],100)
        rows = [dict(a=a,b=b,forward=both[a,b],backward=both[b,a]) for a,b in examples]
        if not rows[0]["forward"] or rows[2]["forward"]:
            raise ValueError(f"NLI sanity check failed {rows}")
        return rows


def partition_one(items, decisions, graph=False):
    matrix = np.asarray([[x == y or decisions[x,y] for y in items] for x in items], dtype=bool)
    labels = sea.intent_partition(matrix) if graph else sea.representative_partition(matrix)
    return dict(labels=labels, directed=["".join(map(str,row.astype(int))) for row in matrix])


def membership(pair):
    labels, codebook = [], {}
    for text in pair:
        labels.append(codebook.setdefault(text,len(codebook)))
    return list(codebook), labels


def unknown(text):
    return bool(re.search(
        r"(?i)^\s*(?:unknown|i (?:do not|don't|don’t) know|not (?:known|provided|specified|available)|"
        r"cannot (?:be )?(?:determine|answer)|insufficient information|\[withheld\])\W*$", text))


def question(text):
    return bool("?" in text or re.search(
        r"(?i)^\s*(please (specify|clarify)|could you|would you|can you|which (one|year|entry)|"
        r"do you mean|i need (more|to know))\b",text))


def loose_entropy(values):
    # The pilot-style secondary check is entirely among sampled texts.
    representatives, labels = [], []
    for s in values:
        i = next((j for j,t in enumerate(representatives)
                  if s == t or (s and t and correct(s, [t], "loose"))), None)
        if i is None:
            i = len(representatives)
            representatives.append(s)
        labels.append(i)
    return sea.semantic_entropy(labels)


def requests_for(pid, pools, sources, index):
    info = index[pid]
    tasks = {mode: pools[pid][mode]["pool"] for mode in MODES}
    for member, files in sources.items():
        tasks[member + "_direct"] = list(dict.fromkeys(files["direct"][pid]))
        sim = files["simulations"][info["intent_id"]]
        texts = clarification.intent_inputs(sim["question"], sim["replies"])
        tasks[member + "_reply"] = list(dict.fromkeys(texts))
        for mode in MODES:
            answers = [x for key in info[mode] for x in files["hou"][key]]
            tasks[member + "_hou_" + mode] = list(dict.fromkeys(answers))
    return tasks


def classify(classifier, tasks):
    by_limit = defaultdict(set)
    for groups in tasks.values():
        for role, items in groups.items():
            limit = 160 if role.endswith("_reply") else 100
            by_limit[limit].update((a,b) for a in items for b in items if a != b)
    directed = {n: classifier.infer(pairs,n) for n,pairs in by_limit.items()}
    result = {}
    for pid, groups in tasks.items():
        result[pid] = {}
        for role, items in groups.items():
            graph = role.endswith("_reply")
            result[pid][role] = partition_one(items, directed[160 if graph else 100], graph)
    return result


def calculate(pid, pools, sources, index, shared, classes):
    info = index[pid]
    rows, details = {}, {}
    for m,files in sources.items():
        se_text = files["direct"][pid]
        _, ids = membership(se_text)
        sim = files["simulations"][info["intent_id"]]
        _, replies = membership(clarification.intent_inputs(sim["question"], sim["replies"]))
        free = files["unconstrained"][pid]
        if not all(len(x)==10 for x in (ids, replies, free)):
            raise ValueError("Missing raw or simulated samples")
        rows[m] = dict(
            se=sea.semantic_entropy(ids, classes[m+"_direct"]["labels"]),
            se_loose=loose_entropy(se_text),
            se_exact=sea.semantic_entropy(ids),
            intent_sim=sea.semantic_entropy(replies, classes[m+"_reply"]["labels"]),
            co_sement=shared[info["intent_id"]]["co_sement"],
            free_ask=float(np.mean([question(x) for x in free])),
            first_token_js=files["divergence"][pid]["first_token_js"],
            menu_js=files["divergence"][pid]["menu_js"],
        )
        for mode in MODES:
            vals = [[files["hou"][key] for key in info[mode]]]
            vocabulary, assignment = pool(vals)
            refusal = np.array([unknown(s) for s in vocabulary])[assignment]
            clusters = classes[m+"_hou_"+mode]["labels"]
            raw_mi = sea.empirical_mi(assignment,clusters)[0]
            adjusted = sea.hou(assignment,clusters,unknown=refusal)
            rows[m][mode+"_hou_unadjusted"] = raw_mi
            rows[m][mode+"_hou"] = adjusted["per_member_mi"][0]
            rows[m][mode+"_hou_released"] = adjusted["released_drop_rule_mi"][0]
    for mode in MODES:
        part = pools[pid][mode]
        texts, draws = part["pool"], np.array(part["draws"])
        logp = np.array([[[sources[m]["scores"][c][s] for s in texts]
                          for c in part["context"]] for m in MEMBERS])
        labels = classes[mode]["labels"]
        terms = sea.estimate(draws, logp, labels)
        exact = sea.estimate(draws, logp, np.arange(len(texts)))
        if abs(terms["audit"]["additivity_error"]) > 1e-8:
            raise ArithmeticError("SEA components do not sum")
        raw = sea.empirical_mi(draws,labels)
        exact_raw = sea.empirical_mi(draws)
        details[mode] = {"nli":terms, "exact":exact}
        for i,m in enumerate(MEMBERS):
            own = sea.estimate_member(draws,logp,labels,i)
            values = dict(
                mi=raw[i], mi_exact=exact_raw[i], own_specification=own["specification"],
                joint_pool_specification=terms["per_member_specification"][i],
                exact_specification=exact["specification"], exact_epistemic=exact["epistemic"],
                **{k:terms[k] for k in ("specification","epistemic","residual","total")})
            rows[m].update({mode+"_"+k:v for k,v in values.items()})
    return dict(pid=pid, features=rows, estimates=details, memberships=classes)


def load_sources(root):
    result = {}
    for m in MEMBERS:
        p = root / m
        result[m] = dict(scores=read_json(p/"scores.json"),
                         divergence=read_json(root.parent/("common-"+m)/"divergence.json")["data"],
                         simulations=read_json(p/"simulations.json"),
                         **{name:drawn(p,name) for name in ("hou","direct","unconstrained")})
    return result


def compare(classifier, panel, seed, block=64):
    root = run_path(panel,seed)
    stages = root/"semantic"
    shared = read_json(root/GENERATOR/"shared.json")
    index = read_json(root/GENERATOR/"index.json")
    pools = read_json(root/"pools.json")
    pids = sorted(pools)
    sources = load_sources(root)
    if set(index) != set(pools):
        raise ValueError("Model pools and request IDs differ")
    count = 0
    start = time.monotonic()
    for i in range(0,len(pids),block):
        batch = pids[i:i+block]
        path = stages / f"memberships-{i//block:04d}.json"
        groups = {pid:requests_for(pid,pools,sources,index) for pid in batch}
        identity = digest([REV,SCOPE,groups])
        if path.exists():
            saved = read_json(path)
            if saved["identity"] != identity:
                raise ValueError("Changed NLI inputs")
        else:
            earlier = dict(classifier.cost)
            assignments = classify(classifier,groups)
            records = [calculate(pid,pools,sources,index,shared,assignments[pid]) for pid in batch]
            cost = {k:v-earlier.get(k,0) for k,v in classifier.cost.items()}
            saved = dict(identity=identity, results=records, cost=cost)
            write_record(path,saved)
        count += len(saved["results"])
        print(panel,seed,"NLI",count,"of",len(pids),dict(classifier.cost),
              round(time.monotonic()-start,2),"s elapsed", flush=True)
    print("NLI complete",panel,seed,count,"peak GiB",
          round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel")
    p.add_argument("--seeds",nargs="+",type=int,default=list(panels.SEEDS))
    args = p.parse_args()
    classifier = Entailment()
    fixture = classifier.verify()
    print("Directed classifier checks", fixture, flush=True)
    write_record(ROOT/"runs/methods"/args.panel/"nli-fixture.json",fixture)
    for seed in args.seeds:
        compare(classifier,args.panel,seed)
