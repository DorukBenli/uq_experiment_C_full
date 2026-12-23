"""Restore numeric priors and prepare the upstream tables with verified hashes."""
import urllib.request
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from cohort import ARCHIVE, HERE

rv_root = HERE / "local-data"
rv_root.mkdir(exist_ok=True)
with zipfile.ZipFile(HERE/'experiments/prior-scores.zip') as z:
    for model,digest in ARCHIVE.items():
        content = z.read(model+'.jsonl')
        assert hashlib.sha256(content).hexdigest()==digest
        dest = rv_root/(model+'.jsonl')
        if dest.exists():
            assert dest.read_bytes()==content
        else:
            dest.write_bytes(content)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for row in records:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(directory):
    facets = defaultdict(dict)
    for row in rows(directory / "test_with_labels.tsv"):
        topic, fid, text = row["topic_id"], row["facet_id"], row["facet_desc"].strip()
        assert facets[topic].setdefault(fid, text) == text
    episodes = []
    accepted = set()
    discarded = Counter()
    for row in rows(directory / "multi_turn_human_generated_data.tsv"):
        topic, fid = row["topic_id"], row["facet_id"]
        menu = facets[topic]
        assert menu[fid] == row["facet"].strip()
        turns = [row[k].strip() for k in ("initial_request", "question1", "answer1", "question2", "answer2")]
        key = (topic, fid, *turns)
        if len(menu) < 2 or not all(turns) or key in accepted:
            discarded["single_facet" if len(menu) < 2 else "missing" if not all(turns) else "duplicate"] += 1
            continue
        accepted.add(key)
        ordered = sorted(menu, key=lambda f: hashlib.sha256(f"ask-again/option/{topic}/{f}".encode()).hexdigest())
        episodes.append(dict(id="clariq-" + row["Unnamed: 0"], topic_id=topic, facet_id=fid,
                             request=turns[0], q1=turns[1], a1=turns[2], q2=turns[3], a2=turns[4],
                             q3=row["question3"].strip(), a3=row["answer3"].strip(),
                             options=[dict(id=f, text=menu[f]) for f in ordered]))
    assert len({r["id"] for r in episodes}) == len(episodes)
    write_jsonl(directory / "records.jsonl", episodes)

source = "https://raw.githubusercontent.com/aliannejadi/ClariQ/46885a544581a0af8aff0681d29e4971807e2912/data/"
expected = {"multi_turn_human_generated_data.tsv":"632a7c92dfedcc294e35bea6b2185df222d5705bf97a229d42b1186117cf203c","records.jsonl":"7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788","test_with_labels.tsv":"792fb25a3f258e96b6957490faae13dc2ab9926a0d23345b12ab4b925eb02b58"}
for name in ("test_with_labels.tsv", "multi_turn_human_generated_data.tsv"):
    if not (rv_root / name).exists():
        prior = HERE.parents[2]/'tmp/ask-again-clariq'/name
        raw = prior.read_bytes() if prior.exists() else urllib.request.urlopen(source + name, timeout=60).read()
        assert hashlib.sha256(raw).hexdigest() == expected[name]
        (rv_root / name).write_bytes(raw)
    assert hashlib.sha256((rv_root / name).read_bytes()).hexdigest() == expected[name]
prepare(rv_root)
assert hashlib.sha256((rv_root/"records.jsonl").read_bytes()).hexdigest()==expected['records.jsonl']
def rv_blind(row):
    return {key:row[key] for key in ('id','request','q1','a1','q2','options')}
rv_inputs = [rv_blind(json.loads(line)) for line in (rv_root/'records.jsonl').read_text(encoding='utf8').splitlines()]
write_jsonl(rv_root/'blind.jsonl',rv_inputs)
print(len(rv_inputs),sum(len(row['options']) for row in rv_inputs),hashlib.sha256((rv_root/'blind.jsonl').read_bytes()).hexdigest())
assert hashlib.sha256((rv_root/'blind.jsonl').read_bytes()).hexdigest()=='81fc8b75e6c14334675fdddc0cb3b5b757217a806ec094c6e42a0c783fbe131a'
