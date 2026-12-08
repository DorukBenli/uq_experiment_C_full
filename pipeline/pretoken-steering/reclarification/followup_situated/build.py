"""Build paired record-grounded dialogues from the public SituatedQA temporal-year release."""
import argparse
import copy
import hashlib
import itertools
import json
import random
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


REVISION = "1ef854512fe0f692ca55f92ff2feedf3d7612eda"
REPO = "https://github.com/mikejqzhang/SituatedQA"
SHA = {
    "test": "4188a381aba574a3c964dfdf9f7a69fad4999c9fc6f9a6534fec6dcc731c66a6",
    "dev": "d1e5bc51a1e775ed7ea569ff76368c0f54d180b49e81c251a22ff3dc7d57a8b7",
    "train": "e9d837cb75fd1fa35a1609e6397b20ab0ba2f73bda524e2ed8f5a41cab8c1084",
}
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SYSTEM = ("Use the supplied historical records to answer for the date the user means. "
          "If the answer is determined, give only its value. Otherwise ask one specific "
          "follow-up question. Keep it to one sentence.")

# Reviewed the candidate questions and their two proposed answers before model evaluation.
# The remaining task is answer agreement according to the displayed, dated source records.
EXCLUDE = {
    "-6747120392723244868": "Team shared between both answer lists; a partial answer can satisfy both.",
    "-9218281753165725181": "Question asks for all judges but both references give just one.",
    "4245798066923223457": "Ties make the two named record holders potentially compatible.",
    "-5937924846845148219": "A price is requested but both responses name paintings.",
    "-1150422174335426305": "Historical nonexclusive qualifier; more than one horse can satisfy it.",
    "-6067459562742182223": "Ties and nonexclusive titles make the references ambiguous.",
    "-4469430458186999994": "Unspecified person or team and references inconsistent with common team interpretation.",
    "-7952216562744139306": "Asks for three governors, references are incomplete.",
    "3053726924560462849": "Asks who sold tickets but both responses name tours.",
    "9181020974373616550": "World Cup wins prompt paired with dates that do not specify the intended result.",
    "-5220914845031215606": "Annotations appear to name Golden Ball recipients for a Golden Shoe question.",
    "9168641449888842270": "Asks for multiple teams but supplies only one per context.",
    "-2905323175491826586": "Multiple historical winners can simultaneously satisfy the phrasing.",
    "-6962948485363607069": "Suspect reference host year for England.",
    "7325709023218793779": "Asks for a goal count, one reference names a player.",
    "-1114675337051248175": "Near-duplicate of the England World Cup semifinal question.",
    "-272335692408986982": "Near-duplicate of the gold medal in men's ice hockey question.",
    "1585316578999504970": "Near-duplicate of the last US-hosted Olympic Games question.",
}


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load(source, split):
    name = f"temp.{split}.jsonl"
    if source is None:
        url = f"https://raw.githubusercontent.com/mikejqzhang/SituatedQA/{REVISION}/data/qa_data/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
    else:
        data = (source / name).read_bytes()
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA[split]:
        raise ValueError(f"Source digest differs for {name}")
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def question_pair(split, qid, question, mapping, options):
    rng = random.Random("situated-answer-2026-12-07/" + qid)
    anchor, same, different = rng.choice(sorted(options))
    others = sorted(y for y in mapping if y not in (anchor,same,different)
                    and norm(mapping[y]) == norm(mapping[different]))
    fourth = rng.choice(others)
    archive_years = [anchor,same,different,fourth]
    rng.shuffle(archive_years)
    classes = defaultdict(list)
    for y in archive_years:
        classes[norm(mapping[y])].append(mapping[y])
    display = {key:min(values,key=lambda s:(len(s),s)) for key,values in classes.items()}
    assert len(display)==2 and all(len(vals)==2 for vals in classes.values())
    records = [{"year":str(y),"answer":display[norm(mapping[y])]} for y in archive_years]
    ground = "Historical records\n" + "\n".join(r["year"] + " | " + r["answer"] for r in records)
    out = []
    anchor_first = bool(rng.randrange(2))
    for y in (same,different):
        years = [anchor,y] if anchor_first else [y,anchor]
        values = [display[norm(mapping[k])] for k in years]
        left,right = map(str,years)
        msgs = [{"role":"system","content":SYSTEM}, {"role":"user","content":ground+"\n"+question},
                {"role":"assistant","content":"Which year does your question refer to?"},
                {"role":"user","content":f"It was either {left} or {right}."}]
        label = int(len(set(values))>1)
        out.append(dict(scene_id="situatedqa-"+qid,dataset="situated",domain=split,source_split=split,
                        source_id=qid,source_question=question,source_revision=REVISION,source_records=records,
                        variant="different" if label else "same",group=0,prop=0,different=label,
                        messages=msgs,clarification="Which of those two years do you mean?",
                        clarifier_replies=[f"I mean {v}." for v in years],candidate_years=years,
                        answers=values,vocabulary=sorted(display.values(),key=norm),gap=abs(anchor-y),
                        chronological_anchor=anchor,license="CC-BY-SA-4.0"))
    return out


def extract(split, items, seen):
    counts = Counter()
    by_question = defaultdict(list)
    for row in items:
        by_question[str(row["id"])].append(row)
    counts.update(official_rows=len(items), official_ids=len(by_question))
    rows = []
    for qid, values in sorted(by_question.items()):
        annotated = [r for r in values if r["date_type"]=="sampled_year" and r["date"].isdigit()]
        if not annotated: continue
        counts["has_sampled_year"] += 1
        buckets = defaultdict(list)
        for r in annotated:
            buckets[int(r["date"])].extend(a for a in r["answer"] if a.strip())
        counts["sampled_year_rows"] += len(annotated)
        # Accept a year only when every observed response for that year normalizes identically.
        mapping = {y:min(v,key=lambda s:(len(s),s)) for y,v in buckets.items() if len({norm(a) for a in v})==1}
        classes = Counter(norm(v) for v in mapping.values())
        if len(classes)!=2: continue
        counts["exactly_two_distinct_answers"] += 1
        if max(classes.values())<2: continue
        counts["permits_both_labels"] += 1
        options = [(a,b,c) for a,b,c in itertools.permutations(sorted(mapping),3)
                   if abs(a-b)==abs(a-c) and norm(mapping[a])==norm(mapping[b])!=norm(mapping[c])]
        if not options: continue
        counts["equal_gap_and_shared_year"] += 1
        if min(classes.values())<2: continue
        counts["four_years_and_balanced_answer_frequencies"] += 1
        if qid in EXCLUDE:
            counts["removed_in_content_review"] += 1
            continue
        qs = {r["question"] for r in annotated}
        assert len(qs)==1
        question = next(iter(qs))
        if norm(question) in seen or qid in seen:
            counts["duplicate_query_or_id"] += 1
            continue
        seen.update([norm(question),qid])
        rows.extend(question_pair(split,qid,question,mapping,options))
    counts.update(retained_questions=len(rows)//2,matched_states=len(rows))
    return rows, dict(counts)


def chronology_score(row):
    # A two-era answer history with two dated rows per era can be solved by dates alone.
    years = sorted(int(v["year"]) for v in row["source_records"])
    lo,hi = sorted(row["candidate_years"])
    return int(lo <= years[1] < hi)


def counterfactual(rows):
    output = []
    for same, diff in zip(rows[::2], rows[1::2]):
        assert same["scene_id"] == diff["scene_id"] and (same["different"],diff["different"]) == (0,1)
        anchor = same["chronological_anchor"]
        good = next(y for y in same["candidate_years"] if y != anchor)
        bad = next(y for y in diff["candidate_years"] if y != anchor)
        old = {int(r["year"]):r["answer"] for r in same["source_records"]}
        new = dict(old)
        new[good],new[bad] = new[bad],new[good]
        for src in (same,diff):
            row = copy.deepcopy(src)
            references = [dict(year=r["year"],answer=new[int(r["year"])]) for r in src["source_records"]]
            display = "Historical records\n" + "\n".join(r["year"] + " | " + r["answer"] for r in references)
            row["messages"][1]["content"] = display + "\n" + row["source_question"]
            row["answers"] = [new[y] for y in row["candidate_years"]]
            row["different"] = int(len(set(row["answers"]))>1)
            assert row["different"] == 1-src["different"]
            row["variant"] = "different" if row["different"] else "same"
            row["dataset"] = "situated_counterfactual"
            row["counterfactual_records"] = references
            row["changed_years"] = [good,bad]
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,help="Optional directory containing the three official temporal QA JSONL files")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows,coverage,seen = [],{},set()
    # Official test takes precedence over dev and train for exact duplicate questions.
    for split in ("test","dev","train"):
        examples,coverage[split] = extract(split,load(args.source,split),seen)
        rows.extend(examples)
    assert len(rows) == 2*len({r["scene_id"] for r in rows})
    controls = counterfactual(rows)
    checks = {}
    for dataset,data in (("situated",rows),("situated_counterfactual",controls)):
        checks[dataset] = dict(date_median_rule_correct=sum(chronology_score(r)==r["different"] for r in data),
                               n=len(data))
    manifest = dict(source=REPO,revision=REVISION,file_hashes_normalized_lf=SHA,
                    license="CC-BY-SA-4.0",license_url=LICENSE_URL,coverage=coverage,
                    candidate_review_exclusions=EXCLUDE,states=len(rows),scenes=len(rows)//2,
                    date_only_control=checks)
    for name,data in (("situated.json",rows),("situated_counterfactual.json",controls),("manifest.json",manifest)):
        (args.out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest["coverage"],indent=2),flush=True)


if __name__=="__main__":
    main()
