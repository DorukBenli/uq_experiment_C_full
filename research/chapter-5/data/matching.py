"""Outcome-only scoring for Chapter 5. Do not import keys into feature extraction.

Strict follows ask-again-uncertainty/analysis/verify.py, with accepted aliases.
Loose follows the token-based sensitivity in holdout/audit.py. See matching-notes.md.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import hmac
import json
import re
import unicodedata


CORE = ("direct", "single0", "single1")
BRANCHES = {
    "direct": (0, 1), "single0": (0,), "single1": (1,),
    "reply0": (0,), "reply1": (1,), "both_named": (0, 1), "reminder": (0, 1),
}


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Expected a string. Missing generations cannot be scored as empty.")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _aliases(aliases):
    if not isinstance(aliases, (list, tuple)) or not aliases:
        raise ValueError("Each branch requires a nonempty list of accepted answers")
    cleaned = [normalize(alias) for alias in aliases]
    if not all(cleaned):
        raise ValueError("Empty gold alias")
    return cleaned


def _tokens(text):
    return re.findall(r"\w+", text)


def _loose(response, gold):
    if response == gold:
        return True
    left, right = _tokens(response), _tokens(gold)
    if not left or not right:
        return False
    # Match sequences of complete tokens in either direction. The reverse
    # check deliberately preserves the archived partial-answer failure mode.
    a, b = " " + " ".join(left) + " ", " " + " ".join(right) + " "
    if a in b or b in a:
        return True
    shared = sum((Counter(left) & Counter(right)).values())
    return 10 * shared >= 3 * (len(left) + len(right))  # token multiset F1 >= 0.60


def correct(text: str, aliases: list[str], rule="strict") -> bool:
    """Return credit against any single alias. Loose is a sensitivity analysis."""
    response, gold = normalize(text), _aliases(aliases)
    if rule == "strict":
        return bool(response and "?" not in response and response in gold)
    if rule == "loose":
        return bool(response and any(_loose(response, alias) for alias in gold))
    raise ValueError("Use rule='strict' or rule='loose'")


def _targets(answers, outputs):
    if not isinstance(answers, (list, tuple)) or len(answers) != 2:
        raise ValueError("Expected two branch-specific lists of accepted answers")
    missing = [name for name in CORE if outputs.get(name) is None]
    if missing:
        raise ValueError("Missing required generations: " + ", ".join(missing))
    for arm, branches in BRANCHES.items():
        if outputs.get(arm) is not None:
            for i in branches:
                yield arm, i, outputs[arm], answers[i]


def measure(answers, outputs, rule="strict") -> dict:
    """Use the same direct answer twice. Substitution alone defines the label.

    Each *0 / *1 is an integer indicator. A rate with no eligible branches is
    None. Aggregate branch rates from total counts, not the mean of row rates.
    """
    result = {"rule": rule}
    for arm, i, text, aliases in _targets(answers, outputs):
        name = arm if len(BRANCHES[arm]) == 1 else f"{arm}{i}"
        result[name] = int(correct(text, aliases, rule))

    initially_right = result["direct0"] + result["direct1"]
    initially_wrong = 2 - initially_right
    known = result["single0"] + result["single1"]
    direct = initially_right / 2
    clarified = known / 2
    gain = clarified - direct
    for i in (0, 1):
        d, s = result[f"direct{i}"], result[f"single{i}"]
        result[f"fix{i}"] = (1 - d) * s
        result[f"harm{i}"] = d * (1 - s)
    fixes = result["fix0"] + result["fix1"]
    harms = result["harm0"] + result["harm1"]
    result.update(direct_accuracy=direct, clarified_accuracy=clarified, gain=gain,
                  helps=int(gain > 0), harm=int(gain < 0), known=known,
                  initially_wrong=initially_wrong, initially_right=initially_right,
                  fixes=fixes, harms=harms,
                  fix_rate=fixes / initially_wrong if initially_wrong else None,
                  harm_rate=harms / initially_right if initially_right else None)

    for name in ("reply", "both_named", "reminder"):
        left, right = name + "0", name + "1"
        if left in result and right in result:
            accuracy = (result[left] + result[right]) / 2
            result[name + "_accuracy"] = accuracy
            result[name + "_gain"] = accuracy - direct
            if name == "reply":
                result["reply_minus_single"] = accuracy - clarified
            else:
                result["single_minus_" + name] = clarified - accuracy
                if "reply_accuracy" in result:
                    result["reply_minus_" + name] = result["reply_accuracy"] - accuracy
    return result


def dispute_panel(rows, *, salt: str, control_fraction: float = 0.0):
    """Return (blinded list, private key) for response-by-intent adjudication.

    Supply a unique id for each reader/run/state and a private project salt.
    Rows require id, question, intents, answers and outputs. Each disputed
    comparison is included. Optional sampled agreements hide dispute status.
    """
    if not isinstance(salt, str) or not salt.strip():
        raise ValueError("Provide a nonempty private salt")
    if not 0 <= control_fraction <= 1:
        raise ValueError("control_fraction must be in [0,1]")

    def blind(purpose, payload):
        message = json.dumps([purpose, payload], ensure_ascii=False, separators=(",", ":"))
        return hmac.new(salt.encode(), message.encode(), "sha256").hexdigest()

    public, key, seen = [], {}, set()
    for row in rows:
        row_id = row["id"]
        if not isinstance(row_id, str) or not row_id or row_id in seen:
            raise ValueError("Each reader/run/state requires a distinct nonempty string id")
        seen.add(row_id)
        if (not isinstance(row["intents"], (list, tuple)) or len(row["intents"]) != 2
                or not all(normalize(t) for t in [row["question"], *row["intents"]])):
            raise ValueError("Provide the question and two resolved intents")
        for arm, i, text, aliases in _targets(row["answers"], row["outputs"]):
            strict = correct(text, aliases, "strict")
            loose = correct(text, aliases, "loose")
            target = [row_id, arm, i]
            if strict == loose and int(blind("control", target), 16) >= control_fraction * 2**256:
                continue
            visible = dict(question=row["question"], intent=row["intents"][i],
                           response=text, aliases=list(aliases))
            blind_id = blind("review", [target, visible])
            public.append(dict(blind_id=blind_id, **visible))
            key[blind_id] = dict(id=row_id, arm=arm, branch=i, strict=strict, loose=loose)
    public.sort(key=lambda item: item["blind_id"])
    return public, key


def alias_audit(cases) -> dict:
    """Probe the keys without reading outputs. Counts are by source and family.

    A collision occurs when an accepted answer on either side also earns credit
    on the opposite side, for a pair labeled different. Shared-token hazards
    and two-answer strings are separate stress tests, not model predictions.
    """
    groups = defaultdict(list)
    for case in cases:
        groups[case["source"]].append(case)
    result = {}
    for source, group in sorted(groups.items()):
        counts = Counter()
        families = defaultdict(set)
        for row in group:
            left, right = row["answers"]
            a, b = _aliases(left), _aliases(right)
            checks = {"rows": True}
            if row["same"]:
                checks.update(same=True, same_alias_mismatch=set(a) != set(b))
            else:
                checks["different"] = True
                for rule in ("strict", "loose"):
                    checks[rule + "_collision"] = any(
                        correct(alias, other, rule)
                        for refs, other in ((a, b), (b, a)) for alias in refs)
                common = {x for alias in a for x in _tokens(alias)} & {
                    x for alias in b for x in _tokens(alias)}
                checks["loose_shared_token"] = any(
                    correct(token, a, "loose") and correct(token, b, "loose") for token in common)
                both = a[0] + " or " + b[0]
                for rule in ("strict", "loose"):
                    checks[rule + "_two_answers"] = correct(both, a, rule) and correct(both, b, rule)
            for key, flag in checks.items():
                if flag:
                    counts[key] += 1
                    families[key].add(row["family"])
        names = ("rows", "same", "different", "same_alias_mismatch", "strict_collision",
                 "loose_collision", "loose_shared_token", "loose_two_answers", "strict_two_answers")
        result[source] = {k: {"cases": counts[k], "families": len(families[k])} for k in names}
    return result


def audit_gold(folder) -> dict:
    """Verify and audit the D4 answer file without reading predictions or prompts."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    blob = (folder / "gold.jsonl").read_bytes()
    fingerprint = sha256(blob).hexdigest()
    if fingerprint != manifest["sha256"]["gold.jsonl"]:
        raise ValueError("Changed gold file")
    cases, trials = {}, set()
    for line in blob.splitlines():
        row = json.loads(line)
        if row["trial"] in trials:
            raise ValueError("Repeated trial identifier")
        trials.add(row["trial"])
        old = cases.setdefault(row["case"], row)
        if any(row[k] != old[k] for k in ("family", "source", "section", "answers", "same")):
            raise ValueError("Key changed across evidence masks")
    if len(trials) != manifest["trials"] or len(cases) != manifest["checks"]["unique_ids"]:
        raise ValueError("Key counts disagree with manifest")

    stress = defaultdict(Counter)
    for row in cases.values():
        if row["same"]:
            continue
        if row["source"] == "geonames":
            probe = "America"
        elif row["target_type"] == "boolean":
            probe = "Yes or no?"
        else:
            continue
        record = stress[row["section"]]
        record["different"] += 1
        for rule in ("strict", "loose"):
            record[rule + "_both"] += int(all(correct(probe, g, rule) for g in row["answers"]))
    return dict(gold_sha256=fingerprint, trials=len(trials), cases=len(cases),
                by_source=alias_audit(cases.values()),
                by_section=alias_audit(dict(row, source=row["section"]) for row in cases.values()),
                fragment_stress={k: dict(v) for k, v in sorted(stress.items())})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="D4 build directory containing the gold manifest")
    print(json.dumps(audit_gold(parser.parse_args().folder), indent=2, sort_keys=True))
