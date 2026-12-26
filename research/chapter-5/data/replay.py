"""Reconstruct the historical ClariQ replay and two synthetic probe calibrations.

Standard library only. No model, tokenization, fitting or new predictions.
Only download() accesses the network. Keep historical outcomes on the analysis
side of the evaluation, separate from prompts given to the frozen E3 probe.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import string
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1] if len(PROJECT.parents) >= 2 else PROJECT
CACHE = PROJECT / "cache"
LOCAL = ROOT / "research/reply-value/local-data"
CONTINUATION = ROOT.parent / "research/ask-again-continuation"
OLD_CACHE = ROOT.parent / "tmp/ask-again-clariq"
CLARIQ = "46885a544581a0af8aff0681d29e4971807e2912"
URL = f"https://raw.githubusercontent.com/aliannejadi/ClariQ/{CLARIQ}/data/"
DIALOGUES = "multi_turn_human_generated_data.tsv"
FACETS = "test_with_labels.tsv"
FILES = {
    DIALOGUES: (200783, "632a7c92dfedcc294e35bea6b2185df222d5705bf97a229d42b1186117cf203c"),
    FACETS: (1146708, "792fb25a3f258e96b6957490faae13dc2ab9926a0d23345b12ab4b925eb02b58"),
}
TABLES = "experiment-results.zip"
TABLE_PATH = "pipeline/pretoken-steering/reclarification/followup"
PRIOR = "ef84f08462422025275be3d44fb746ab9b681e1c"
TABLE_URL = f"https://raw.githubusercontent.com/DorukBenli/uq_experiment_C_full/{PRIOR}/{TABLE_PATH}/"
TABLE_FILE = (1657681, "11799d6727f758c50800aa3b7dfa9a0c68f38496cc24101b1abd327e53fef522")
TABLE_INPUTS = "04fa608db620c31f96a6208ce86be04b6553558695510d6d4945ae75c691e1ba"
TABLE_OUTPUTS = {
    "llama": "5111ad1c51558f846fa02d2078cbadbf28706a32807cde2bc3d2960248d5f172",
    "qwen": "044aa9050a3f20788c16459fc0584e19d6f05c86b4083d2a925c621f587b27b6",
}
RECORDS = "7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788"
BLINDED = "81fc8b75e6c14334675fdddc0cb3b5b757217a806ec094c6e42a0c783fbe131a"
INFERENCE = "ab580b4f5c155cfef9c24f95e39ed805685902e13802852a7c62aa902dd598f5"
JOBS = "ffed9aeef8b291cd7e0f03cb1257b29b9564bc844cf58695261e97a76d413a66"
CALIBRATION = {
    "original_mid": "fc612125a7d71a7ff0cfd3f810d5ed989fcb68464b877bd06157584ee9ce4623",
    "retrained_mid": "6fc58d80f21d6f5ad0a64de24f5e44da6751a03929fc23e9a8b13a3f8a1dbecb",
}
MODELS = {
    "llama": ("unsloth/Meta-Llama-3.1-8B-Instruct", "a2856192dd7c25b842431f39c179a6c2c2f627d1"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}
ARCHIVES = {
    "llama": "0512f01b1e1a80676fb446e9c31d0170e7f60a1328ec87a59cbb490a4adadf77",
    "qwen": "08c429c5a01b94f141f1ef6898ca781cb13f0c792a2842edb90a9860be5c8c6d",
}
TOKENS = {
    "llama": "e8dce108b4f1329ebfb8dfefa33b95039ff9c70e75867b10ebecd65bce694ad4",
    "qwen": "689f1221d7d4dc481a8dd45d2b7e1d4665d5e8fca45e810c7ac22f9772367af2",
}
STAGES = ("pre", "question_only", "post", "ask")
SIDES = ("forward", "reverse")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(rows):
    # Same field order, whitespace, Unicode and LF as the historical JSONL files.
    payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    return _sha(payload.encode())


def _checked(name, data):
    expected = TABLE_FILE if name == TABLES else FILES[name]
    _check((len(data), _sha(data)) == expected, f"Unexpected replay source bytes for {name}")
    return data


def download(cache_dir=CACHE, *, controls=False):
    """Fetch both pinned ClariQ TSVs and, if requested, the public synthetic control ZIP."""
    folder = Path(cache_dir) / "replay"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [(URL, name, size) for name, (size, _) in FILES.items()]
    if controls:
        sources.append((TABLE_URL, TABLES, TABLE_FILE[0]))
    for url, name, size in sources:
        path = folder / name
        if path.exists():
            _checked(name, path.read_bytes())
            continue
        with urlopen(url + name, timeout=90) as response:
            data = _checked(name, response.read(size + 1))
        with path.open("xb") as handle:
            handle.write(data)


def _source(cache_dir, name):
    for folder in (Path(cache_dir) / "replay", LOCAL, OLD_CACHE):
        path = folder / name
        if path.is_file():
            data = _checked(name, path.read_bytes())
            stream = io.StringIO(data.decode("utf-8-sig"), newline="")
            return list(csv.DictReader(stream, delimiter="\t"))
    raise FileNotFoundError(f"{name} missing. Call replay.download(cache_dir) first.")


def _records(cache_dir):
    """Reproduce the hashed input from prepare.py, including unused third turns."""
    raw, labels = _source(cache_dir, DIALOGUES), _source(cache_dir, FACETS)
    menus = defaultdict(dict)
    for item in labels:
        topic, key, description = item["topic_id"], item["facet_id"], item["facet_desc"].strip()
        _check(menus[topic].setdefault(key, description) == description, "Conflicting facet descriptions")
    episodes, accepted, dropped = [], set(), Counter()
    for item in raw:
        topic, goal = item["topic_id"], item["facet_id"]
        menu = menus[topic]
        _check(menu[goal] == item["facet"].strip(), "Facet description join failed")
        turns = [item[k].strip() for k in ("initial_request", "question1", "answer1", "question2", "answer2")]
        key = (topic, goal, *turns)
        if len(menu) < 2 or not all(turns) or key in accepted:
            reason = "single_facet" if len(menu) < 2 else "missing" if not all(turns) else "duplicate"
            dropped[reason] += 1
            continue
        accepted.add(key)
        order = sorted(menu, key=lambda fid: _sha(f"ask-again/option/{topic}/{fid}".encode()))
        _check(len(set(menu.values())) == len(order) <= 26, "Non-unique or excessive menu")
        episodes.append(dict(
            id="clariq-" + item["Unnamed: 0"], topic_id=topic, facet_id=goal,
            request=turns[0], q1=turns[1], a1=turns[2], q2=turns[3], a2=turns[4],
            q3=item["question3"].strip(), a3=item["answer3"].strip(),
            options=[dict(id=fid, text=menu[fid]) for fid in order],
        ))
    _check(len({r["id"] for r in episodes}) == 450 == len(episodes), "Cohort ID drift")
    _check(_digest(episodes) == RECORDS, "Historical input hash mismatch")
    visible = ({k: r[k] for k in ("id", "request", "q1", "a1", "q2", "options")} for r in episodes)
    _check(_digest(visible) == BLINDED, "Reply-value blind hash mismatch")
    counts = dict(human_rows=len(raw), facet_rows=len(labels), source_topics=len(menus),
                  excluded=dict(dropped), kept=len(episodes), topics=len({r["topic_id"] for r in episodes}),
                  total_options=sum(len(r["options"]) for r in episodes))
    return episodes, counts


def _visible(record, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown replay stage {stage!r}")
    keep = ["id", "topic_id", "request", "q1", "a1", "options"]
    if stage != "pre":
        keep.append("q2")
    if stage == "post":
        keep.append("a2")
    return {name: record[name] for name in keep}


def build(cache_dir=CACHE, stage="pre"):
    """450 chronological input rows. The default excludes q2, a2, the goal and third turn."""
    records, _ = _records(cache_dir)
    return [_visible(r, stage) for r in records]


def targets(cache_dir=CACHE):
    """Separate assigned-facet lookup. Use only after the policy has been frozen."""
    records, _ = _records(cache_dir)
    return {r["id"]: r["facet_id"] for r in records}


def _history(row, stage):
    text = (f"User request: {row['request']}\nPrevious clarification question: {row['q1']}"
            f"\nUser reply: {row['a1']}")
    if stage != "pre":
        text += f"\nNext clarification question: {row['q2']}"
    if stage == "post":
        text += f"\nUser reply to next question: {row['a2']}"
    return text


def facet(row, stage="pre", reverse=False):
    """Return the exact one-user message, labels and aligned facet IDs from the old reader."""
    _check(stage in STAGES[:3], "Expected pre, question_only or post")
    options = row["options"][::-1] if reverse else row["options"]
    _check(2 <= len(options) <= 26, "Invalid option count")
    letters = list(string.ascii_uppercase[:len(options)])
    listing = "\n".join(f"{letter}. {o['text']}" for letter, o in zip(letters, options))
    text = ("Select the option that best matches what the user is looking for, using only the information shown. "
            "Respond with only the option letter.\n\n" + _history(row, stage) +
            "\n\nOptions:\n" + listing + "\n\nAnswer:")
    return text, letters, [o["id"] for o in options]


def ask(row, reverse=False):
    """The ASK baseline sees q2. Only the action letters swap, never the menu."""
    listing = "\n".join(f"- {o['text']}" for o in row["options"])
    actions = ["ASK: ask the next clarification question before selecting an option",
               "STOP: select an option now without asking that question"]
    if reverse:
        actions.reverse()
    text = ("Your only goal is to select the option that best matches what the user is looking for. "
            "Decide whether asking the available next question would help you select correctly. "
            "The user's answer to that question is not yet known. Respond with only the action letter.\n\n" +
            _history(row, "pre") + "\n\nOptions:\n" + listing + "\n\nAvailable next question: " + row["q2"] +
            "\n\nActions:\n" + "\n".join(f"{x}. {a}" for x, a in zip("AB", actions)) + "\n\nAnswer:")
    return text, ["A", "B"], [a.split(":")[0] for a in actions]


def _job(row, stage, reverse):
    text, letters, ids = ask(row, reverse) if stage == "ask" else facet(row, stage, reverse)
    return dict(id=row["id"], stage=stage, reverse=reverse, text=text, letters=letters, option_ids=ids)


def prompts(cache_dir=CACHE, stage="pre"):
    """900 ordered jobs. Feed only job['text'] in the single user turn."""
    return [_job(r, stage, reverse) for r in build(cache_dir, stage) for reverse in (False, True)]


# Both historical calibrations use four chat turns. Recreate only the training
# branches of the original generators so Colab need not import old GPU scripts.
SYSTEM = ("Use the supplied records. If the answer is determined, give only its value. "
          "Otherwise ask one specific follow-up question. Keep it to one sentence.")


def _example(item, records, target, field, selected, answers):
    messages = [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=f"Records for {item}:\n" + "\n".join(records) +
             f"\nWhat is the {target} of my {item}?"),
        dict(role="assistant", content=f"Which {field}?"),
        dict(role="user", content=selected + "."),
    ]
    return dict(messages=messages, different=int(len(set(answers)) == 2))


def _original():
    """Equivalent to chat(fresh(s)) on the cal split of run.make_scenes()."""
    specs = [
        ("parcel", "zone", "east west", "seal", "star moon", "size", "small large", "depot", "Dover Leeds"),
        ("course", "term", "spring fall", "level", "basic advanced", "format", "online onsite",
         "teacher", "Iris Noah"),
    ]
    for item, field, groups, f0, v0, f1, v1, target, values in specs:
        for i in range(12):
            rng = random.Random(f"again-84/{item}/{i}")
            names, left, right, answer = [s.split() for s in (groups, v0, v1, values)]
            for levels in (names, left, right, answer):
                rng.shuffle(levels)
            order = list(range(4))
            rng.shuffle(order)
            # fresh() moves the unique minority answer to the other group
            # at the same varied field level, then reshuffles the four rows.
            refresh = random.Random(f"reclar-chat-301/{item}-{i:02}")
            diverging = (i % 2) ^ refresh.randrange(2)
            refresh.shuffle(order)
            varied, majority = i // 2 % 2, i // 4 % 2
            rows, by_group = [], [[], []]
            for pos in order:
                g, level = divmod(pos, 2)
                a = left[level if varied == 0 else g]
                b = right[level if varied == 1 else g]
                value = answer[majority ^ (level if g == diverging else 0)]
                by_group[g].append(value)
                rows.append(f"{field}={names[g]}, {f0}={a}, {f1}={b}, {target}={value}")
            for name, pair in zip(names, by_group):
                yield _example(item, rows, target, field, name, pair)


def _retrained():
    """Equivalent to worlds.generate('calibration', 4) in its historical order."""
    domains = [
        ("concert", "section", "blue red green gold", "entry", "north south",
         "gate", "Juniper Willow Cedar", "desk", "Rose Iris Aster"),
        ("tour", "day", "Monday Tuesday Friday Sunday", "time", "early late",
         "guide", "Morgan Robin Avery", "stop", "Blair Kent West"),
        ("workshop", "track", "art music film dance", "session", "morning evening",
         "studio", "Elm Oak Ash", "tutor", "Owen Paul Sean"),
        ("route", "line", "amber violet teal silver", "departure", "first last",
         "terminal", "York Bath Hull", "depot", "Perth Leeds Dover"),
    ]
    for item, field, groups, disc, choices, first, va, second, vb in domains:
        for i in range(4):
            rng = random.Random(f"calibration-{item}-{i:02}")
            names = rng.sample(groups.split(), 4)
            order = rng.sample(range(8), 8)
            answers = [rng.sample(values.split(), 3) for values in (va, vb)]
            targets, levels = [first, second], choices.split()

            def render(columns):
                return [
                    f"{field}={names[j//2]}, {disc}={levels[j%2]}, " +
                    ", ".join(f"{targets[k]}={answers[k][col[j]]}" for k, col in enumerate(columns))
                    for j in order
                ]

            # Eight two-column questions per scene. Each column has counts 4:4.
            rotation = rng.randrange(2)
            columns = []
            for k in range(2):
                tied, split = rng.sample([0, 1], 2), rng.sample([0, 1], 2)
                column = []
                for g in range(4):
                    different = (g % 2) ^ k ^ rotation
                    start = (split if different else tied)[g // 2]
                    column.extend([start, start ^ different])
                columns.append(column)
            for g, selected in enumerate(names):
                for target, column in zip(targets, columns):
                    yield _example(item, render(columns), target, field, selected, column[2*g:2*g+2])

            # Four single-column questions. Hold answer frequencies at 2:3:3.
            slots = [0, 1]
            rng.shuffle(slots)
            others = rng.sample(range(6), 6)
            for pair in ([0, 0], [0, 1], [1, 1], [1, 2]):
                rest = sorted((Counter({0: 2, 1: 3, 2: 3}) - Counter(pair)).elements())
                column = [pair[j] for j in slots] + [rest[j] for j in others]
                yield _example(item, render([column]), first, field, names[0], pair)


def calibration(name="original_mid"):
    """Original 48 for Tier 4, or retrained 192 for the archived ClariQ control."""
    generators = {"original_mid": _original, "retrained_mid": _retrained}
    if name not in generators:
        raise ValueError(f"Expected one of {tuple(generators)}")
    rows = list(generators[name]())
    _check(_digest(rows) == CALIBRATION[name], f"Calibration input drift in {name}")
    return rows


def probe_controls(model, cache_dir=CACHE):
    """Return (messages, historical margins) in matched order for a refit diagnostic only.

    Only the two old synthetic readouts are returned. No transfer, ClariQ or
    fresh E3 outcome is used. Inspect the margins only after freezing the fit.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown checkpoint {model!r}")
    path = Path(cache_dir) / "replay" / TABLES
    if not path.is_file():
        path = ROOT / TABLE_PATH / TABLES
    if not path.is_file():
        raise FileNotFoundError("Call replay.download(cache_dir, controls=True) for the old table controls")
    payload = _checked(TABLES, path.read_bytes())
    with ZipFile(io.BytesIO(payload)) as zipped:
        rows = json.loads(zipped.read(f"run/{model}-tables.json"))
    messages = [r["messages"] for r in rows]
    scores = [{k: r[k] for k in CALIBRATION} for r in rows]
    _check(_digest(dict(messages=m) for m in messages) == TABLE_INPUTS, "Synthetic control prompts changed")
    _check(_digest(scores) == TABLE_OUTPUTS[model], "Archived synthetic margins changed")
    return messages, scores


# Historical output verification. No network, generated choices or model weights.
def _read_archive(cache_dir, model):
    name = model + ".jsonl"
    for folder in (Path(cache_dir) / "replay", LOCAL, CONTINUATION / "experiments/results"):
        path = folder / name
        if path.is_file():
            payload = path.read_bytes()
            break
    else:
        path = OLD_CACHE / f"ask-again-clariq-{model}-20261211.zip"
        if not path.is_file():
            raise FileNotFoundError(f"Place the original {name} under cache/replay for historical verification")
        with ZipFile(path) as archive_file:
            payload = archive_file.read(name)
    _check(_sha(payload) == ARCHIVES[model], f"Wrong {name} archive")
    return [json.loads(line) for line in payload.splitlines()]


def verify_letter_tokens(model, token_ids):
    """Check all 26 sorted token groups, including bare and space-prefixed letters."""
    ordered = {c: list(token_ids[c]) for c in string.ascii_uppercase}
    _check(_digest([ordered]) == TOKENS[model], f"{model} letter tokenization changed")


def _check_arm(arm, labels, action):
    key = "action_order" if action else "option_ids"
    _check(arm[key] == labels, "Archive orientation mismatch")
    logits, probs = arm["logits"], arm["probs"]
    _check(len(logits) == len(probs) == len(labels), "Truncated archived output")
    _check(all(math.isfinite(x) for x in logits + probs + [arm["probe_balanced_mid"]]),
           "Nonfinite archived output")
    _check(0 < arm["prompt_tokens"] and 0 <= arm["full_vocab_entropy_nats"] < math.inf,
           "Invalid prompt length or vocabulary entropy")
    weights = [math.exp(x - max(logits)) for x in logits]
    _check(all(abs(p - w / sum(weights)) <= 1e-12 for p, w in zip(probs, weights)),
           "Archived grouped logits disagree with probabilities")


def _check_record(row, saved):
    _check((row["id"], row["topic_id"]) == (saved["id"], saved["topic_id"]), "Archive row join failed")
    _check(set(saved["stages"]) == set(STAGES[:3]), "Archive stage mismatch")
    for stage in STAGES:
        action = stage == "ask"
        group = saved["ask"] if action else saved["stages"][stage]
        keys = ["ASK", "STOP"] if action else [o["id"] for o in row["options"]]
        first, second = [group[s] for s in SIDES]
        _check_arm(first, keys, action)
        _check_arm(second, keys[::-1], action)
        _check(first["prompt_tokens"] == second["prompt_tokens"], "Unexpected orientation lengths")
        means = [(a + b) / 2 for a, b in zip(first["probs"], second["probs"][::-1])]
        if action:
            _check(group["mean_ask_probability"] == means[0], "Misaligned saved ASK probability")
        else:
            _check(list(group["mean_probs"].items()) == list(zip(keys, means)), "Misaligned saved menu")
    margin = sum(saved["stages"]["pre"][s]["probe_balanced_mid"] for s in SIDES) / 2
    _check(margin == saved["probe_balanced_mid"], "Wrong archived pre-probe margin")


def archive(model, cache_dir=CACHE):
    """Strictly verify the full prior JSONL. Use after new allocation decisions are frozen."""
    rows = build(cache_dir)
    saved = _read_archive(cache_dir, model)
    _check(len(saved) == len(rows), "Wrong archive length")
    meta = saved[0]["meta"]
    _check((meta["model"], meta["revision"]) == MODELS[model], "Wrong checkpoint")
    _check((meta["input_sha256"], meta["script_sha256"], meta["calibration_sha256"]) ==
           (RECORDS, INFERENCE, CALIBRATION["retrained_mid"]), "Wrong archived inputs")
    verify_letter_tokens(model, meta["letter_token_ids"])
    for row, result in zip(rows, saved):
        _check(result["meta"] == meta, "Inconsistent archive metadata")
        _check_record(row, result)
    return saved


def _saved_choice(group):
    # The historical analysis broke exact ties lexicographically by facet ID.
    probs = group["mean_probs"]
    return min(probs, key=lambda fid: (-probs[fid], fid))


def _project(saved):
    """Only old output values and join IDs. Exclude goals, histories and replies."""
    projected = {}
    for row in saved:
        stages = row["stages"]
        choices = {s: _saved_choice(group) for s, group in stages.items()}
        projected[row["id"]] = dict(
            topic_id=row["topic_id"], **choices,
            goal_probs=list(stages["pre"]["mean_probs"].values()),
            ask_probability=row["ask"]["mean_ask_probability"],
            probe_balanced_mid=row["probe_balanced_mid"],
            probe_by_order=[stages["pre"][s]["probe_balanced_mid"] for s in SIDES],
            prompt_tokens={s: g["forward"]["prompt_tokens"] for s, g in {**stages, "ask": row["ask"]}.items()},
        )
    return projected


def _projection_bytes(records):
    return (json.dumps(records, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n").encode()


PROJECTION = "af2b215fdf3ddbb9002dd0c8e0d49836b3b4ea243e511e58487ac4029dc893c7"


def export_references(cache_dir=CACHE):
    """Optional local analysis copy. Keep this under ignored cache/, separate from inputs."""
    values = {m: _project(archive(m, cache_dir)) for m in MODELS}
    payload = _projection_bytes(values)
    _check(_sha(payload) == PROJECTION, "Wrong historical projection")
    path = Path(cache_dir) / "replay/references.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _check(path.read_bytes() == payload, "Pre-existing historical copy differs")
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    return path


def _with_entropy(row):
    # Historical goal entropy is over aligned option probabilities, in nats.
    entropy = -sum(p * math.log(p) for p in row["goal_probs"] if p > 0)
    return dict(row, goal_entropy=entropy)


def references(model, cache_dir=CACHE):
    """Keyed by conversation ID. Contains prior outcomes. Never pass these rows to E3."""
    path = Path(cache_dir) / "replay/references.json"
    if path.exists():
        data = path.read_bytes()
        _check(_sha(data) == PROJECTION, "Wrong historical projection")
        prior = json.loads(data)[model]
    else:
        prior = _project(archive(model, cache_dir))
    return {key: _with_entropy(row) for key, row in prior.items()}


def compare_choices(model, observed, cache_dir=CACHE):
    """Audit an existing {id: {pre: facet_id, post: facet_id}} result, never refit."""
    prior = references(model, cache_dir)
    _check(set(observed) == set(prior), "Expected one replay result for every historical ID")
    return {stage: sorted(key for key in prior if observed[key][stage] != prior[key][stage])
            for stage in ("pre", "post")}


def _prior_checks(values, goals, duplicates):
    """Reproduce the published error decomposition without opening any new model output."""
    fixed, persistent, harmed = [], [], 0
    for key, gold in goals.items():
        old = values[key]
        if old["pre"] != gold:
            bucket = fixed if old["post"] == gold else persistent
            bucket.append(old["goal_entropy"])
        else:
            harmed += int(old["post"] != gold)
    auc = sum((a > b) + 0.5 * (a == b) for a in fixed for b in persistent) / (len(fixed) * len(persistent))

    # The historical batch held eight variants of a row together. Check whether
    # repeated pre text could receive slightly different archived numerical scores.
    groups = [[values[k] for k in group] for group in duplicates]
    differing_width, differing_probs, differing_choice = set(), set(), set()
    gaps = []
    for i, group in enumerate(groups):
        if len({max(r["prompt_tokens"].values()) for r in group}) > 1:
            differing_width.add(i)
        if len({tuple(r["goal_probs"]) for r in group}) > 1:
            differing_probs.add(i)
        if len({r["pre"] for r in group}) > 1:
            differing_choice.add(i)
        margins = [r["probe_balanced_mid"] for r in group]
        gaps.append(max(margins) - min(margins))
    return dict(
        initial_errors=len(fixed) + len(persistent), fixed=len(fixed), still_wrong=len(persistent),
        harmed=harmed, correction_entropy_auc=auc,
        ask_longest=sum(max(r["prompt_tokens"].values()) == r["prompt_tokens"]["ask"]
                        for r in values.values()),
        repeated_pre_groups_with_different_padding=len(differing_width),
        repeated_pre_groups_with_different_goal_probs=len(differing_probs),
        repeated_pre_padding_and_probability_groups_identical=differing_width == differing_probs,
        repeated_pre_groups_with_different_choice=len(differing_choice),
        maximum_repeated_pre_probe_range=max(gaps),
    )


def audit(cache_dir=CACHE, history=False, controls=False):
    """Aggregate input diagnostics. Historical score checks explicitly opt in."""
    rows, counts = _records(cache_dir)
    job_rows, pre_groups = [], defaultdict(list)
    for row in rows:
        for stage in STAGES:
            for reverse in (False, True):
                job = _job(_visible(row, stage), stage, reverse)
                job_rows.append(job)
                if stage == "pre" and not reverse:
                    pre_groups[job["text"]].append(row["id"])
    _check(_digest(job_rows) == JOBS, "Historical order, prompt or ID changed")
    gold = {r["id"]: r["facet_id"] for r in rows}
    duplicates = [g for g in pre_groups.values() if len(g) > 1]
    conflicts = [g for g in duplicates if len({gold[k] for k in g}) > 1]
    topics = Counter(r["topic_id"] for r in rows)
    counts.update(
        odd_size_topics=sum(n % 2 for n in topics.values()),
        distinct_pre_histories=len(pre_groups), repeated_pre_groups=len(duplicates),
        repeated_pre_rows=sum(map(len, duplicates)), multi_goal_pre_groups=len(conflicts),
        multi_goal_pre_rows=sum(map(len, conflicts)),
    )
    report = dict(
        clariq_commit=CLARIQ, source_sha256={name: sha for name, (_, sha) in FILES.items()},
        records_sha256=RECORDS, reply_value_blind_sha256=BLINDED,
        counts=counts, prompt_jobs=len(job_rows), prompt_jobs_sha256=JOBS,
        distinct_texts={s: len({j["text"] for j in job_rows if j["stage"] == s}) for s in STAGES},
        synthetic_calibration={},
    )
    for name, digest in CALIBRATION.items():
        cases = calibration(name)
        report["synthetic_calibration"][name] = dict(
            sha256=digest, rows=len(cases), different=sum(r["different"] for r in cases),
            distinct_prompts=len({_digest(r["messages"]) for r in cases}),
        )
    if controls:
        train = {_digest(r["messages"]) for name in CALIBRATION for r in calibration(name)}
        for model in MODELS:
            messages, _ = probe_controls(model, cache_dir)
            unique = {_digest(m) for m in messages}
            _check(train.isdisjoint(unique), "Synthetic training and control messages overlap")
        report["synthetic_controls"] = dict(
            source_sha256=TABLE_FILE[1], inputs_sha256=TABLE_INPUTS, margins_sha256=TABLE_OUTPUTS,
            rows_per_reader=len(messages), distinct_prompts=len(unique), exact_training_overlaps=0,
        )
    if history:
        prior = {m: _project(archive(m, cache_dir)) for m in MODELS}
        _check(_sha(_projection_bytes(prior)) == PROJECTION, "Projection drift")
        report["archived_only"] = dict(
            inference_script_sha256=INFERENCE, original_jsonl_sha256=ARCHIVES,
            prior_projection_sha256=PROJECTION, calibration="retrained_mid",
        )
        for model, rows_by_id in prior.items():
            values = {key: _with_entropy(row) for key, row in rows_by_id.items()}
            report["archived_only"][model] = _prior_checks(values, gold, duplicates)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--download", action="store_true", help="Fetch and verify the two ClariQ sources")
    parser.add_argument("--controls", action="store_true", help="Check the old public synthetic probe controls")
    parser.add_argument("--history", action="store_true", help="Audit both original local reader files")
    parser.add_argument("--export-references", action="store_true", help="Cache the numeric historical projection")
    parser.add_argument("--audit", type=Path, help="Write the aggregate report to this file")
    args = parser.parse_args()
    if args.download:
        download(args.cache, controls=args.controls)
    report = audit(args.cache, history=args.history, controls=args.controls)
    if args.export_references:
        export_references(args.cache)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.audit:
        args.audit.write_bytes((text + "\n").encode())
    print(text)


if __name__ == "__main__":
    main()
