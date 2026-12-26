"""Delete masked reference rows in a separate, fixed sensitivity build.

Only original input, comparison and answer-key files are consumed. Omission
runs on public messages before any keys are parsed. No model results, package
imports, sampling or network access are needed to build the paired inputs.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import argparse
import json
import re


PRIMARY = "b8c07f66198248a53af69c2066badfc5915023025ca514fd5a693166b36aefaa"
LOCK = "029c4f878592bdcb4c62144d1c67a7641533233d1474b815b7a286c98cafdec1"
SOURCE = {
    "inputs.jsonl": "6b28e16450fa5fc4ef23170996116d4b87be817c5a633dd7c9ea92e2af6ca6d0",
    "gold.jsonl": "9ae3f161e778bfc7caccead310dd9a39409106e80a2f7a2dd857106b50289d91",
    "comparisons.jsonl": "1530b27385a0b6a008820259839d2421c283e16839c10320bc66479bedf20cac",
}
HEADER = "\n\nReference records (entry | answer)\n"
MASK = "[withheld]"
YEAR = "Which year does your question refer to?"
ENTRY = "Which entry do you mean?"
FOLLOW = "Which of the two possibilities do you mean?"
CORE = ("direct", "single0", "single1")
EXTRA = ("reply0", "reply1", "both_named", "reminder")
ARMS = CORE + EXTRA
VISIBLE = {"both": (0, 1), "left": (0,), "right": (1,), "hidden": ()}
SALT = "chapter5/dec26/v1"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _digest(value):
    return sha256(_encode(value)).hexdigest()


def _hash(path):
    h = sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lines(path):
    with path.open("rb") as fp:
        for line in fp:
            yield json.loads(line)


def _table(messages):
    """Parse only the terminal reference block in the request before the fixed clarification."""
    indexes = [i for i, turn in enumerate(messages) if HEADER in turn["content"]]
    if not indexes:
        return None, None, ()
    _check(len(indexes) == 1, "Multiple reference blocks")
    i = indexes[0]
    text = messages[i]["content"]
    _check(messages[i]["role"] == "user" and i - len(messages) in (-3, -5)
           and messages[i + 1]["role"] == "assistant" and messages[i + 1]["content"] in (YEAR, ENTRY),
           "Reference block outside the expected request")
    _check(text.count(HEADER) == 1, "Multiple headers in a request")
    request, content = text.split(HEADER)
    rows = []
    for line in content.split("\n"):
        fields = line.split(" | ")
        _check(len(fields) == 2 and all(v and v.strip() == v for v in fields), "Malformed reference row")
        key, value = fields
        _check(MASK not in key and (MASK not in value or value == MASK), "Partial or misplaced placeholder")
        rows.append((key, value))
    _check(len({k for k, _ in rows}) == len(rows), "Duplicate reference key")
    return i, request, tuple(rows)


def _edit(messages, location, request, rows):
    kept = [f"{k} | {v}" for k, v in rows if v != MASK]
    if len(kept) == len(rows):
        return messages
    new = list(messages)
    text = request + (HEADER + "\n".join(kept) if kept else "")
    new[location] = {**messages[location], "content": text}
    return new


def omit(messages):
    """Remove exactly the masked rows. Preserve every other user and assistant turn."""
    return _edit(messages, *_table(messages))


def _transform(source):
    """Transform all unique public messages before joining any answer information."""
    mapping, payloads, tables = {}, {}, {}
    counts = Counter()
    for item in _lines(source / "inputs.jsonl"):
        _check(set(item) == {"pid", "messages"}, "Unexpected reader fields")
        pid, messages = item["pid"], item["messages"]
        _check(pid == _digest(messages) and pid not in mapping, "Input PID mismatch")
        i, request, original = _table(messages)
        edited = _edit(messages, i, request, original)
        remaining = tuple((k, v) for k, v in original if v != MASK)
        new_index, new_request, actual = _table(edited)
        _check(actual == remaining, "Edited evidence differs from the visible source rows")
        if original:
            _check(edited[:i] == messages[:i] and edited[i+1:] == messages[i+1:], "Changed conversation")
            if remaining:
                _check((new_index, new_request) == (i, request), "Changed request")
            else:
                _check(edited[i]["content"] == request and new_index is None, "Empty table not fully removed")
        for turn in edited:
            _check(MASK not in turn["content"], "Placeholder survived omission")
            # The pinned chats contain no table-formatted bindings in any other turn.
            _check(" | " not in turn["content"].split(HEADER)[0], "Unexpected binding outside table")
        data = _encode(edited)
        new = sha256(data).hexdigest()
        _check(payloads.setdefault(new, data) == data, "Conflicting PID")
        mapping[pid] = (new, tables.setdefault(original, original))
        _check((new == pid) == (remaining == original), "Unexpected change to public content")
        counts["changed" if new != pid else "unchanged"] += 1
        counts["rows_removed"] += len(original) - len(remaining)
        counts["tables_removed"] += int(bool(original) and not remaining)
    counts["merged_pids"] = len(mapping) - len(payloads)
    return mapping, payloads, dict(counts)


def _arm_check(chats, table, year):
    """Verify all seven arms independently, including the order of candidate keys."""
    direct = chats["direct"]
    _check(direct[-2] == {"role": "assistant", "content": YEAR if year else ENTRY}, "Clarifier changed")
    lead = "It was " if year else "I mean "
    options = []
    for j in range(2):
        single = chats[f"single{j}"]
        _check(single[:-1] == direct[:-1], "Single-intent conversation changed")
        chosen = [k for k, _ in table if single[-1] == {"role": "user", "content": lead + k + "."}]
        _check(len(chosen) == 1, "Unknown candidate")
        options.append(chosen[0])
    _check(options[0] != options[1], "Same candidate repeated")
    expected = f"{lead}either {options[0]} or {options[1]}."
    _check(direct[-1] == {"role": "user", "content": expected}, "Question order changed")
    repeated = direct[-3]["content"].split(HEADER)[0]
    responses = [chats["single0"][-1], chats["single1"][-1], direct[-1],
                 {"role": "user", "content": repeated}]
    for arm, response in zip(EXTRA, responses):
        _check(chats[arm] == direct + [{"role": "assistant", "content": FOLLOW}, response],
               "Dialogue control changed")
    return tuple(options)


@lru_cache(maxsize=4096)
def _word(value):
    return re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.IGNORECASE)


def _occurrences(chats, key, table, counts):
    """Measure pre-existing lexical overlap without erasing history or changing any label."""
    shown = {v.casefold() for _, v in table if v != MASK}
    hidden = {v for i, group in enumerate(key["answers"]) if i not in VISIBLE[key["evidence"]] for v in group}
    if any(v.casefold() in shown for v in hidden):
        counts["hidden_alias_also_shown_as_a_value"] += 1
    distinct = [v for v in hidden if v.casefold() not in shown]
    if not distinct:
        return
    # The other arms only add a fixed question, single-choice replies and
    # replayed turns. Check the union, separately from the direct prompt.
    direct = "\n".join(t["content"].split(HEADER)[0] for t in chats["direct"])
    extra = "\n".join(t["content"] for name in EXTRA for t in chats[name][-2:])
    found = any(_word(v).search(direct) for v in distinct)
    if found:
        counts["incidental_direct"] += 1
    if found or any(_word(v).search(extra) for v in distinct):
        counts["incidental_any_arm"] += 1


def _case_check(cases):
    """Reconstruct the expected partial displays from fully visible records."""
    for case, (metadata, tables) in cases.items():
        if set(tables) == {"closed"}:
            _check(not tables["closed"], "Closed condition acquired a table")
            continue
        _check(set(tables) == set(VISIBLE), "Incomplete evidence crossing")
        _, _, _, options, same, answers = metadata
        full = tables["both"]
        _check(all(v != MASK for _, v in full), "Masked full condition")
        values = [dict(full)[k] for k in options]
        _check(all(v in aliases for v, aliases in zip(values, answers)), "Wrong visible answer")
        _check((values[0] == values[1]) == same, "Gold equality inconsistent with full table")
        for mask in ("left", "right", "hidden"):
            allowed = {options[i] for i in VISIBLE[mask]}
            expected = tuple((k, v if k in allowed else MASK) for k, v in full)
            _check(tables[mask] == expected, f"Incorrect source masking at {case}/{mask}")


def _validate_balance(matched):
    balanced = Counter()
    for (section, evidence, kind, _), items in matched.items():
        _check(2 * sum(same for same, _ in items) == len(items), "Unbalanced exact prompt")
        _check(all(pids == items[0][1] for _, pids in items), "Hidden label changes an arm")
        balanced[f"{section}/{evidence}/{kind}"] += 1
    return dict(sorted(balanced.items()))


def _join(source, mapping, payloads):
    """Rekey the original seven arm IDs while leaving trial identities and keys alone."""
    links, cases, owners, original_ids = [], {}, {}, set()
    decisions, matched, overlaps = defaultdict(set), defaultdict(list), defaultdict(Counter)
    masks, changed = Counter(), Counter()
    previous = ""
    for key, link in zip_longest(_lines(source / "gold.jsonl"), _lines(source / "comparisons.jsonl")):
        _check(key and link and set(link) == {"trial", *ARMS}, "Broken comparison row")
        uid, family, case = key["trial"], key["family"], key["case"]
        evidence, section = key["evidence"], key["section"]
        _check(uid == link["trial"] == _digest([SALT, case, evidence]) and previous < uid, "Trial ID mismatch")
        previous = uid
        original_ids.update(link[arm] for arm in ARMS)
        table = mapping[link["direct"]][1]
        _check(all(mapping[link[arm]][1] == table for arm in ARMS), "A control used a different source table")
        new = {arm: mapping[link[arm]][0] for arm in ARMS}
        for arm, pid in new.items():
            _check(owners.setdefault(pid, family) == family, "Transformed PID shared across families")
            _check((link[arm] == pid) == (evidence in ("closed", "both")), "Wrong arm changed")
        masks[evidence] += 1
        if evidence in ("closed", "both"):
            changed["unchanged_trials"] += 1
        else:
            changed["changed_trials"] += 1
        if evidence == "closed":
            options = ()
            _check(key["source"] == "ambigqa" and not table, "Unrecognized closed input")
        else:
            year = key["source"] == "situated"
            _check(len(table) == (4 if year else 2), "Wrong table length")
            chats = {arm: json.loads(payloads[pid]) for arm, pid in new.items()}
            options = _arm_check(chats, table, year)
            if evidence != "both":
                _occurrences(chats, key, table, overlaps[section])
        fields = (family, section, key["fold"], options, key["same"], key["answers"])
        old, tables = cases.setdefault(case, (fields, {}))
        _check(old == fields and evidence not in tables, "Inconsistent case or duplicate mask")
        tables[evidence] = table
        links.append(_encode(dict(trial=uid, **new)) + b"\n")
        decisions[f"{section}/{evidence}"].add(new["direct"])
        if key["exact_match_pair"]:
            match = (section, evidence, key["exact_match_pair"], new["direct"])
            matched[match].append((key["same"], tuple(new.values())))
    _check(original_ids == mapping.keys() and owners.keys() == payloads.keys(), "Missing or unused PID")
    _case_check(cases)
    return links, dict(
        trials=len(links), cases=len(cases), families=len(set(owners.values())),
        unique_inputs=len(payloads), unique_decisions=len(set().union(*decisions.values())),
        direct_by_source_view={k: len(v) for k, v in sorted(decisions.items())},
        balanced_identical_prompt_groups=_validate_balance(matched), trials_by_mask=dict(masks),
        answer_word_overlap_by_section={k: dict(v) for k, v in sorted(overlaps.items())},
        **changed,
    )


def _write(path, chunks):
    """Never replace an existing file, even if another process created a different derivative."""
    expected = sha256()
    if path.exists():
        for chunk in chunks:
            expected.update(chunk)
        _check(_hash(path) == expected.hexdigest(), f"Existing derivative differs at {path}")
    else:
        with path.open("xb") as fp:
            for chunk in chunks:
                expected.update(chunk)
                fp.write(chunk)
    return expected.hexdigest()


def _public_lines(payloads):
    # payloads already holds the canonical JSON of each message list.
    for pid in sorted(payloads):
        yield b'{"messages":' + payloads[pid] + b',"pid":"' + pid.encode() + b'"}\n'


def build(primary):
    """Create primary/omission/ from the original three locked files. Select no queue."""
    source = Path(primary)
    for name, expected in SOURCE.items():
        _check(_hash(source / name) == expected, f"Wrong original snapshot at {name}")
    mapping, payloads, edits = _transform(source)
    links, stats = _join(source, mapping, payloads)
    _check(sum(stats["balanced_identical_prompt_groups"].values()) == 8442, "Exact-group census changed")
    _check(stats["unique_decisions"] == 31530 and stats["families"] == 1911, "Decision scope changed")
    folder = source / "omission"
    _check(not folder.is_symlink(), "Use an independent output directory")
    folder.mkdir(exist_ok=True)
    hashes = {
        "inputs.jsonl": _write(folder / "inputs.jsonl", _public_lines(payloads)),
        "comparisons.jsonl": _write(folder / "comparisons.jsonl", links),
        "gold.jsonl": _write(folder / "gold.jsonl", [(source / "gold.jsonl").read_bytes()]),
    }
    _check(hashes["gold.jsonl"] == SOURCE["gold.jsonl"], "Gold changed")
    report = dict(version="c5-omission-1", parent_signature=PRIMARY, parent_sha256=SOURCE,
                  input_edits=edits, sha256=hashes, **stats)
    report["signature"] = _digest(report)
    _check(report["signature"] == LOCK, "Omission sensitivity signature changed")
    _write(folder / "manifest.json", [(json.dumps(report, sort_keys=True, indent=2) + "\n").encode()])
    return report


def _manifest(folder):
    report = json.loads((folder / "manifest.json").read_bytes())
    actual = _digest({k: v for k, v in report.items() if k != "signature"})
    _check(report["signature"] == actual == LOCK and report["parent_signature"] == PRIMARY,
           "Unexpected omission manifest")
    return report


def verify(folder):
    """Check the derived build without requiring the original files."""
    folder = Path(folder)
    report = _manifest(folder)
    for name, expected in report["sha256"].items():
        _check(_hash(folder / name) == expected, f"Omission file changed at {name}")
    return report


# Optional scheduling. No schedule is generated by build() or the CLI.
NAMED = {"place_triad_named", "sgd_named", "multiwoz_named"}
OPAQUE = {name.replace("_named", "_opaque") for name in NAMED}
VIEWS = {
    "named_triple": NAMED,
    "anonymous": OPAQUE | {"place_square_opaque"},
    "paired_triples": NAMED | OPAQUE,
    "temporal": {"temporal"},
}


def _select(rows, *, view=None, families=None, n_families=None, trials=None, evidence=None, seed=20261226):
    """Use only trial, section, family and mask identifiers, never answer labels or outcomes."""
    _check(sum(v is not None for v in (families, n_families, trials)) == 1,
           "Specify exactly one of families, n_families or trials")
    if trials is not None:
        _check(view is None and evidence is None, "Explicit trial IDs specify the entire selection")
        ids = set(trials)
        chosen = {r["trial"]: r["family"] for r in rows if r["trial"] in ids}
        _check(bool(ids) and set(chosen) == ids, "Missing or empty trial IDs")
        return chosen
    _check(view in VIEWS, "Use a named queue view for family selection")
    masks = set(("left", "right", "hidden") if evidence is None else evidence)
    _check(bool(masks) and masks <= set(VISIBLE), "Invalid evidence masks")
    eligible = defaultdict(list)
    for row in rows:
        if row["section"] in VIEWS[view] and row["evidence"] in masks:
            eligible[row["family"]].append(row["trial"])
    if families is not None:
        selected = set(families)
        _check(bool(selected) and selected <= eligible.keys(), "Unknown family for this view")
    else:
        _check(type(n_families) is int and 0 < n_families <= len(eligible), "Invalid family count")
        order = sorted(eligible, key=lambda f: (_digest(["c5-omission/family", seed, f]), f))
        selected = order[:n_families]
    return {trial: family for family in selected for trial in eligible[family]}


def _schedule(chosen, links, controls):
    direct, singles, selected, covered = set(), set(), set(), set()
    arms = ARMS if controls else CORE
    for link in links:
        if link["trial"] in chosen:
            covered.add(link["trial"])
            direct.add(link["direct"])
            singles.update([link["single0"], link["single1"]])
            selected.update(link[a] for a in arms)
    _check(covered == chosen.keys() and selected, "Missing trials or prompts")
    return {pid: "direct" if pid in direct else "single" if pid in singles else "greedy"
            for pid in sorted(selected)}


def _queue_path(folder, name):
    _check(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), "Invalid queue name")
    return folder / "queues" / name


def build_queue(folder, name, *, view=None, families=None, n_families=None, trials=None,
                evidence=None, seed=20261226, controls=True):
    """Explicitly schedule a fixed set of trials or whole families in a named view."""
    folder = Path(folder)
    verify(folder)
    path = _queue_path(folder, name)
    chosen = _select(_lines(folder / "gold.jsonl"), view=view, families=families,
                     n_families=n_families, trials=trials, evidence=evidence, seed=seed)
    jobs = _schedule(chosen, _lines(folder / "comparisons.jsonl"), controls)
    ids = sorted(chosen)
    info = dict(name=name, seed=seed, families=len(set(chosen.values())), trials=len(ids),
                prompt_counts=dict(Counter(jobs.values())), input_signature=LOCK, view=view,
                levels_sha256=_digest(jobs), trials_sha256=_digest(ids), controls=controls)
    path.mkdir(parents=True, exist_ok=True)
    for key, data in (("jobs", jobs), ("trials", ids), ("summary", info)):
        _write(path / f"{key}.json", [_encode(data) + b"\n"])
    return info


def requests(folder, name):
    """Return public messages with extraction level and schedule metadata. Never read gold."""
    folder = Path(folder)
    manifest = _manifest(folder)
    path = _queue_path(folder, name)
    info = json.loads((path / "summary.json").read_bytes())
    jobs = json.loads((path / "jobs.json").read_bytes())
    ids = json.loads((path / "trials.json").read_bytes())
    _check(info["input_signature"] == LOCK and info["name"] == name
           and _digest(jobs) == info["levels_sha256"] and _digest(ids) == info["trials_sha256"],
           "Invalid omission schedule")
    data = folder / "inputs.jsonl"
    _check(_hash(data) == manifest["sha256"]["inputs.jsonl"], "Omission prompts changed")
    selected = []
    for item in _lines(data):
        pid = item["pid"]
        if pid in jobs:
            _check(set(item) == {"pid", "messages"} and _digest(item["messages"]) == pid, "Bad prompt")
            selected.append({**item, "level": jobs[pid]})
    _check(len(selected) == len(jobs), "Missing scheduled prompt")
    return selected, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, help="Directory containing the three primary JSONL files")
    args = parser.parse_args()
    build(args.primary)
    print(json.dumps(verify(args.primary / "omission"), indent=2))
