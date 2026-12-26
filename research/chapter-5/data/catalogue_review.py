"""Render the catalogue in question order for a result-blind content check.

The reviewer sees the dialogue and one three-venue table. Data are from the
frozen input build only. Pair orientation and reader generations are absent.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def deck(root=ROOT):
    bank = {}
    for line in (root / "build/provenance.jsonl").open(encoding="utf8"):
        row = json.loads(line)
        if row["source"] not in ("sgd", "multiwoz"):
            continue
        # The numbered listings are second views of the same named pairs.
        if set(row["intents"]) == {"Listing A", "Listing B"}:
            continue
        family = row["family"]
        meta = row["meta"]
        common = dict(family=family, section=row["source"], domain=meta["domain"],
                      dialogue=meta["raw_turns"], target=meta["target"], query=row["history"][-1]["content"])
        group = bank.setdefault(family, dict(spec=common, records={}, pairs=[]))
        if group["spec"]!=common:
            raise ValueError("Different histories")
        for name, values in zip(row["intents"],row["answers"]):
            if group["records"].setdefault(name,values)!=values:
                raise ValueError("Conflicting answers for a single venue")
        group["pairs"].append(row["same"])
    data = []
    for group in bank.values():
        entries = group["records"]
        if len(entries)!=3 or sorted(group["pairs"])!=[False,True]:
            raise ValueError("Missing one pairing")
        data.append(dict(**group["spec"], records=entries))
    data.sort(key=lambda row:(row["section"],row["target"],row["family"]))
    payload = "".join(json.dumps(dict(i=i,**item),sort_keys=True,ensure_ascii=False)+"\n"
                      for i,item in enumerate(data)).encode("utf8")
    out = root / "build/catalogue-review.jsonl"
    out.write_bytes(payload)
    print(len(data),Counter(row["target"] for row in data),hashlib.sha256(payload).hexdigest())
    return data


if __name__=="__main__":
    deck()
