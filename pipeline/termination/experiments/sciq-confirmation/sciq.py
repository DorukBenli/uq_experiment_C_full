"""Prepare, run or analyze the prospective official-distractor confirmation."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paired-answers"))
import paired


REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
TEST_SHA = "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667"
ROWS = 256


def prepare(tsv_path, out):
    if tsv_path is None:
        from huggingface_hub import hf_hub_download
        tsv_path = Path(hf_hub_download(repo_id="allenai/sciq", repo_type="dataset", revision=REVISION,
                                       filename="data/test-00000-of-00001.parquet"))
    if hashlib.sha256(tsv_path.read_bytes()).hexdigest() != TEST_SHA:
        raise ValueError("Pinned SciQ test file checksum mismatch")
    source = pd.read_parquet(tsv_path).to_dict("records")
    assert len(source) == 1000
    order = list(range(len(source)))
    random.Random(73404).shuffle(order)
    selected, seen = [], set()
    for i in order:
        row = source[i]
        question = row["question"].strip()
        answers = [row[col].strip() for col in ("correct_answer", "distractor1", "distractor2", "distractor3")]
        strings = [question] + answers
        if (not all(paired.norm(s) for s in strings) or len({paired.norm(a) for a in answers}) != 4
                or paired.norm(question) in seen or any(c in s for s in strings for c in "|\t\r\n")):
            continue
        selected.append({"id": i, "question": question, "candidates": answers})
        seen.add(paired.norm(question))
        if len(selected) == ROWS:
            break
    assert len(selected) == ROWS
    out.parent.mkdir(parents=True, exist_ok=True)
    paired.write_rows(out, selected)
    print(f"{len(selected)} SciQ questions; manifest SHA256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


def score(args):
    rows = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines()]
    if len(rows) != ROWS or len({r["id"] for r in rows}) != ROWS:
        raise ValueError("Expected 256 distinct questions from the frozen manifest")
    tasks = [(row["question"], "bar", answer, {"id": row["id"], "choice": j})
             for row in rows for j, answer in enumerate(row["candidates"])]
    if len(tasks) != 4 * ROWS:
        raise ValueError("Incomplete candidate grid")
    args.event_families = True
    paired.run(args, candidate_rows=tasks)


def analyze(paths, out):
    results, retained = [], []
    for path in paths:
        data = pd.read_json(path, lines=True, precise_float=True).sort_values(["id", "choice"])
        if len(data) != 4 * ROWS or set(data.choice) != set(range(4)) or data.duplicated(["id", "choice"]).any():
            raise ValueError(f"Incomplete SciQ score grid in {path}")
        counts = data.groupby("id").size()
        assert len(counts) == ROWS and (counts == 4).all()
        assert (data.bar_newline_prefix <= data.bar_start + 1e-5).all()
        assert (data.bar <= data.bar_start + 1e-5).all()
        data["complete_literal"] = data.total + data.bar
        data["complete_printed"] = data.total + data.bar_newline_prefix
        draws = np.random.default_rng(73405).integers(ROWS, size=(5000, ROWS))

        def summarize(values):
            bounds = np.quantile(values[draws].mean(axis=1), [.025, .975])
            return dict(estimate=float(values.mean()), lo=float(bounds[0]), hi=float(bounds[1]))

        pairwise, top1 = {}, {}
        for name, raw in (("literal", "bar"), ("bar_family", "bar_start"), ("printed", "bar_newline_prefix"),
                          ("answer", "total"), ("complete_literal", "complete_literal"),
                          ("complete_printed", "complete_printed")):
            val = data[raw].to_numpy().reshape(ROWS, 4)
            assert np.isfinite(val).all()
            diff = val[:, :1] - val[:, 1:]
            pairwise[name] = ((np.sign(diff) + 1) / 2).mean(axis=1)
            max_mask = val == val.max(axis=1, keepdims=True)
            top1[name] = max_mask[:, 0] / max_mask.sum(axis=1)
            retained.extend({"model": path.stem, "id": int(i), "score": name, "pairwise": float(w),
                             "top1": float(t)} for i, w, t in zip(counts.index, pairwise[name], top1[name]))
        for metric, table in (("pairwise", pairwise), ("top1", top1)):
            values = dict(table)
            for test, base in (("printed", "literal"), ("complete_literal", "answer"), ("complete_printed", "answer")):
                values[f"{test}_minus_{base}"] = table[test] - table[base]
            for name, vals in values.items():
                results.append(dict(model=path.stem, metric=metric, score=name, n=ROWS, **summarize(vals)))
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(results)
    summary.to_csv(out / "sciq-results.csv", index=False)
    pd.DataFrame(retained).to_csv(out / "question-outcomes.csv.gz", index=False,
                                 compression={"method": "gzip", "mtime": 0})
    decisions = []
    for model, frame in summary[summary.metric == "pairwise"].groupby("model"):
        frame = frame.set_index("score")
        criteria = {"printed_minus_literal_positive": bool(frame.loc["printed_minus_literal", "lo"] > 0),
                    "literal_below_chance": bool(frame.loc["literal", "hi"] < .5),
                    "printed_above_chance": bool(frame.loc["printed", "lo"] > .5)}
        decisions.append({"model": model, "all_conditions": all(criteria.values()), **criteria})
    (out / "sciq-criteria.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")
    print(summary[summary.score.isin(["literal", "printed", "printed_minus_literal"])].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("out", type=Path)
    prep.add_argument("--parquet", type=Path)
    run = sub.add_parser("score")
    run.add_argument("model")
    run.add_argument("pairs", type=Path, help="Frozen SciQ questions JSONL")
    run.add_argument("out", type=Path)
    run.add_argument("--revision", required=True)
    run.add_argument("--batch", default=16, type=int)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("out", type=Path)
    analysis.add_argument("scores", nargs="+", type=Path)
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.parquet, args.out)
    elif args.cmd == "score":
        score(args)
    else:
        analyze(args.scores, args.out)
