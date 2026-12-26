"""Summarize real worker costs, shared computations and logical calls per decision."""
from collections import Counter
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ("llama","qwen")


def read(file):
    return json.loads(file.read_bytes())


def primary(root):
    for queue in ("development","transfer","diagnostic","flagged","omit_dev"):
        for reader in MEMBERS:
            folder = root/"runs"/queue/reader
            if not (folder/"greedy_summary.json").exists():
                continue
            summary = read(folder/"greedy_summary.json")
            by_role = {key:Counter() for key in ("direct","single","greedy")}
            peak = Counter()
            for file in sorted((folder/"greedy").glob("part-*.json")):
                stats = read(file)["cost"]
                role = stats["type"]
                peak[role] = max(peak[role],stats["max_allocated_gib"])
                by_role[role].update({k:v for k,v in stats.items() if k not in {"max_allocated_gib","type"}})
            if sum(k["count"] for k in by_role.values())!=summary["count"]:
                raise ValueError("Incomplete greedy archive")
            for role,c in by_role.items():
                if not c:
                    continue
                yield dict(panel=queue, reader=reader, stage=role, seed="deterministic",
                           distinct_inputs=c["count"], prompt_tokens=c["prefill"],
                           completion_tokens=c["completion"], capped=c["capped"], empty=c["empty"],
                           elapsed_seconds=c["greedy_seconds"], peak_allocated_gib=peak[role],
                           seconds_per_input=c["greedy_seconds"]/c["count"])
                if role=="direct":
                    # Two choice permutations and one unconstrained response.
                    yield dict(panel=queue,reader=reader,stage="policy",seed="deterministic",
                        distinct_inputs=c["count"],calls=3*c["count"],prompt_tokens=c["policy_prefill"],
                        completion_tokens=c["policy_completion"], elapsed_seconds=c["seconds"]-c["greedy_seconds"],
                        peak_allocated_gib=peak[role],
                        seconds_per_input=(c["seconds"]-c["greedy_seconds"])/c["count"])


def sampling(root):
    for panel in ("main", "external"):
        base = root/"runs/methods"/panel
        if not base.exists():
            continue
        count = read(root/"build/panels"/panel/"plan.json")["direct"]
        for seed in (20261221,20261222,20261223):
            path = base/str(seed)
            if not (path/"pools.json").exists():
                continue
            pools = read(path/"pools.json")
            if len(pools)!=count:
                raise ValueError("Sampling support differs")
            for reader in MEMBERS:
                folder = path/reader
                if not (folder/"cross_cost.json").exists():
                    continue
                stages = {**read(folder/"costs.json"),"scoring":read(folder/"cross_cost.json")}
                if seed==20261221:
                    stages["divergence"] = read(base/("common-"+reader)/"divergence.json")["cost"]
                for stage,stats in stages.items():
                    if stage=="questions_once" and seed!=20261221:
                        continue
                    shared = stage in {"questions_once","divergence"}
                    row = dict(panel=panel,seed="shared" if shared else str(seed),reader=reader,
                           stage=stage,visible_chats=count,calls=stats.get("prompts"),
                           outputs=stats.get("outputs"),prompt_tokens=stats.get("prefill"),
                           completion_tokens=stats.get("generated"),capped=stats.get("censored"),
                           empty=stats.get("empty"),scored_tokens=stats.get("answer_tokens"),
                           elapsed_seconds=stats.get("seconds",0),
                           peak_allocated_gib=stats.get("max_memory_gib"),
                           seconds_per_input=stats.get("seconds",0)/count)
                    if stage=="scoring":
                        for mode,n in (("generated",5),("given",2)):
                            row[mode+"_dense_scores"] = sum(n*len(v[mode]["pool"]) for v in pools.values())
                        if row["generated_dense_scores"]+row["given_dense_scores"]!=stats["dense_cells"]:
                            raise ValueError("Missing teacher-forced cells")
                    yield row
            audit = root/"runs/component_audit"/panel/str(seed)/"nli_cost.json"
            if audit.is_file():
                cost = read(audit)
                yield dict(panel=panel,seed=str(seed),reader="shared",stage="NLI",visible_chats=count,
                           calls=cost["pairs"], prompt_tokens=cost["tokens"],capped=cost["at_cap"],
                           elapsed_seconds=cost["seconds"],seconds_per_input=cost["seconds"]/count)


def draw_cost(root):
    # Each sampler batch measures wall time jointly. Split actual output tokens
    # and caps by access mode, keeping elapsed time at the measured batch level.
    for panel in ("main","external"):
        for seed in (20261221,20261222,20261223):
            for reader in MEMBERS:
                folder = root / "runs/methods" / panel / str(seed) / reader
                if not (folder/"index.json").exists():
                    continue
                mapping = read(folder/"index.json")
                for stage in ("conditional","hou"):
                    audit = {}
                    for path in sorted((folder/stage).glob("batch-*.json")):
                        for key,group in read(path)["data"].items():
                            audit[key] = [len(group),sum(len(row["tokens"])+int(row["eos"]>=0) for row in group),
                                         sum(row["capped"] for row in group)]
                    for mode in ("generated","given"):
                        calls = [key for row in mapping.values() for key in row[mode]]
                        amounts = [sum(audit[c][j] for c in calls) for j in range(3)]
                        if amounts[0]!=len(mapping)*(50 if mode=="generated" else 20):
                            raise ValueError("Incomplete reader draws")
                        yield dict(panel=panel,seed=seed,reader=reader,stage=stage,mode=mode,
                                   visible_chats=len(mapping),logical_calls=len(calls),physical_calls=len(set(calls)),
                                   logical_draws=amounts[0],tokens=amounts[1],capped=amounts[2],
                                   tokens_per_prompt=amounts[1]/len(mapping),capped_rate=amounts[2]/amounts[0])


def export(root=ROOT):
    folder = root/"tables"
    folder.mkdir(exist_ok=True)
    for key, generator in [("primary",primary),("sampling",sampling),("answer-draw",draw_cost)]:
        frame=pd.DataFrame(generator(root))
        if len(frame):
            path=folder/(key+"-timing.csv")
            path.write_bytes(frame.to_csv(index=False,float_format="%.8g",lineterminator="\n").encode())
            if "elapsed_seconds" in frame:
                print(key,len(frame),"cost rows",round(frame.elapsed_seconds.sum(),1),"worker seconds")
            else:
                print(key,len(frame),"rows",int(frame.logical_draws.sum()),"logical draws")


if __name__=="__main__":
    export()
