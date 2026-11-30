"""Validate the saved GPU scores, input hashes, and paired question identities."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "error-detection"
RAW_CONTEXT = "55b103bb38217ee87cf1f5c323fba7b30d4799236abf90cfa26781a8a88d1763"
COLAB_CONTEXT = "832bb6a5c17d6226c1724d5a4140985d3bc3664ff937e8698981a123e969dec7"

# Source digests recorded by the original Colab jobs, before the commands were
# consolidated. Reruns record the digest of the module that actually ran.
ARCHIVED_SOURCES = {
    "retrieval_eval": "b061fee2d8be3b0f932213ee4e399db8267f3c97d5d992572c9eda36b0a999a5",
    "evidence_qa": "c522959b2eff13daa59e0f944d8b42e94632c201c7bda56b8370ef563492add4",
    "status": "821b012f8f66395be0dd7ce05c114248b5d2dbe9983ccd3d42461c64fbd8de62",
    "boundary": "e5a5d3b5e3e4a67ee0bca3a40d4c5a213072f39652a20a2bca71e339d615e4cb",
    "closed_boundary": "23e891e548643cf3f9befdf61161d30fd4d5c2c658a72e38066935fa1b0557e6",
    "fresh_sciq": "42d5b50e7b1bbf18ef6b5834d8cdb50dcda43efca3fd06ddc5a4fe81b4eac6e4",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def matches_source(recorded, study, current):
    return recorded == ARCHIVED_SOURCES[study] or recorded == sha(current.read_bytes())


def verify():
    ctx = gzip.decompress((ROOT / "corpus/contexts.jsonl.gz").read_bytes())
    assert sha(ctx) == RAW_CONTEXT
    contexts = [json.loads(line) for line in ctx.splitlines()]
    assert len(contexts) == len({r["uid"] for r in contexts}) == 1536
    keys = {(r["uid"], r[k]) for r in contexts for k in ("present_hash", "removed_hash")}
    frozen = json.loads((ROOT / "confirmation/frozen-source.json").read_text())
    assert frozen["source_heads_sha256"] == sha((ROOT / "boundary/heads.json").read_bytes())
    source = json.loads((ROOT / "boundary-identity/heads.json").read_text())
    sealed_qwen = json.loads((ROOT / "confirmation/frozen-identity-qwen.json").read_text())
    assert all(source[k] == head for k, head in sealed_qwen.items())
    matched = {k: {name: heads[name] for name in ("content", "printed")} for k, heads in source.items()}
    assert (
        sha(json.dumps(matched, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        == frozen["canonical_matched_heads_sha256"]
    )
    artifacts = []
    for model in ("qwen", "llama"):
        scores = ROOT / "scores"
        requests = ROOT / "corpus/squad_val.requests.jsonl"
        baseline = scores / f"{model}.jsonl"
        meta = json.loads(baseline.with_suffix(".meta.json").read_text())
        assert sha(baseline.read_bytes()) == meta["sha256"]
        assert sha(requests.read_bytes()) == meta["requests_sha256"]
        assert sha((OLD / "outputs" / f"evidence-{model}-squad_val.jsonl").read_bytes()) == meta["input_sha256"]
        assert matches_source(meta["source_sha256"], "retrieval_eval", OLD / "retrieval_eval.py")
        assert matches_source(meta["evidence_sha256"], "evidence_qa", OLD / "evidence_qa.py")
        assert len(baseline.read_bytes().splitlines()) == meta["n"] == 199
        artifacts.append((baseline.name, meta["sha256"]))
        for study in ("status", "boundary"):
            path = scores / f"{model}-{study}.jsonl.gz"
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            assert sha(path.read_bytes()) == meta["sha256"]
            assert meta.get("contexts", meta.get("contexts_sha256")) == COLAB_CONTEXT
            assert matches_source(
                meta.get("script", meta.get("script_sha256")), study, ROOT / "evidence_scoring.py"
            )
            assert all(sha((OLD / "outputs" / p).read_bytes()) == h for p, h in meta["answers"].items())
            rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
            assert {(r["uid"], r["passage_hash"]) for r in rows} == keys
            assert len(rows) == len(keys) == 2857
            assert sum(len(r["states"]) for r in rows) == 3072
            artifacts.append((path.name, meta["sha256"]))
        path = scores / f"{model}-closed-boundary.jsonl.gz"
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        assert sha(path.read_bytes()) == meta["sha256"]
        assert meta["n"] == len(contexts)
        assert matches_source(meta["script_sha256"], "closed_boundary", ROOT / "evidence_scoring.py")
        assert matches_source(meta["scorer_sha256"], "boundary", ROOT / "evidence_scoring.py")
        assert all(sha((OLD / "outputs" / p).read_bytes()) == h for p, h in meta["answers"].items())
        artifacts.append((path.name, meta["sha256"]))
        path = ROOT / "boolq" / f"boolq-{model}.jsonl.gz"
        meta = json.loads(path.with_name(path.name + ".meta.json").read_text())
        assert sha(path.read_bytes()) == meta["sha256"]
        rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
        assert len(rows) == 1024 and all(r["correct"] == int(r["yes"] == r["label_yes"]) for r in rows)
        assert set(r["split"] for r in rows) == {"train", "validation"}
        artifacts.append((path.name, meta["sha256"]))
        reversed_path = ROOT / "boolq" / f"boolq-{model}-reversed.jsonl.gz"
        rev = json.loads(reversed_path.with_name(reversed_path.name + ".meta.json").read_text())
        assert sha(reversed_path.read_bytes()) == rev["sha256"] and rev["original_sha256"] == meta["sha256"]
        reversed_rows = [json.loads(line) for line in gzip.decompress(reversed_path.read_bytes()).splitlines()]
        assert all(
            (a["uid"], a["yes"], a["correct"]) == (b["uid"], b["yes"], b["correct"])
            for a, b in zip(rows, reversed_rows, strict=True)
        )
        artifacts.append((reversed_path.name, rev["sha256"]))
        path = ROOT / "confirmation" / f"{model}.jsonl.gz"
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        assert sha(path.read_bytes()) == meta["sha256"] and meta["n"] == 256
        assert meta["cohort_sha256"] == sha((ROOT / "confirmation/cohort.jsonl.gz").read_bytes())
        if "holdout.py" in meta["sources"]:
            assert meta["sources"]["holdout.py"] == sha((ROOT / "confirmation/holdout.py").read_bytes())
        else:
            assert meta["sources"]["score.py"] == ARCHIVED_SOURCES["fresh_sciq"]
        artifacts.append(("confirmation/" + path.name, meta["sha256"]))
    return artifacts


if __name__ == "__main__":
    for name, checksum in verify():
        print(checksum, name)
