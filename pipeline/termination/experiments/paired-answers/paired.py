"""Prepare, score and audit reciprocal question/answer assignments on PopQA."""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


RELATIONS = ("author", "director", "capital of", "place of birth")
SEED = 73401
EXAMPLES = (("How many days are in a week?", "seven"),
            ("Which instrument measures temperature?", "thermometer"),
            ("What is the chemical symbol for iron?", "Fe"))
SEPARATORS = {"newline": "\n", "bar": "|"}


def norm(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def prepare(args):
    with args.tsv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    aliases = defaultdict(set)
    for r in rows:
        aliases[norm(r["question"])].update(norm(x) for x in [r["obj"], *json.loads(r["possible_answers"])])
    used_subjects, used_q = set(), set()
    rng = random.Random(SEED)
    pairs = []
    for relation in RELATIONS:
        pool = [r for r in rows if r["prop"] == relation and norm(r["obj"]) and
                not any(c in r["question"] + r["obj"] for c in "\r\n|\t")]
        rng.shuffle(pool)
        filled = 0
        while pool and filled < args.count:
            left = pool.pop()
            if left["subj_id"] in used_subjects or norm(left["question"]) in used_q:
                continue
            match = next((i for i, r in enumerate(pool)
                          if r["subj_id"] != left["subj_id"] and r["subj_id"] not in used_subjects
                          and norm(r["question"]) != norm(left["question"]) and norm(r["question"]) not in used_q
                          and r["obj_id"] != left["obj_id"] and
                          aliases[norm(r["question"])].isdisjoint(aliases[norm(left["question"])])), None)
            if match is None:
                continue
            right = pool.pop(match)
            pair = {"pair": f"{relation}-{filled:03d}", "relation": relation}
            for i, r in enumerate((left, right)):
                for src, dst in [("question", "q"), ("obj", "a"), ("id", "id"), ("subj_id", "subject"),
                                 ("s_pop", "pop"), ("obj_id", "object")]:
                    pair[f"{dst}{i}"] = r[src]
                used_q.add(norm(r["question"]))
                used_subjects.add(r["subj_id"])
            pairs.append(pair)
            filled += 1
        if filled != args.count:
            raise ValueError(f"{relation}: only {filled} eligible pairs")
    write_rows(args.out, pairs)
    print(f"{len(pairs)} pairs. Source SHA256 {hashlib.sha256(args.tsv.read_bytes()).hexdigest()}")


def prompt(q, fmt):
    end = SEPARATORS[fmt] + ("\n" if fmt == "bar" else "")
    few = "".join(f"Question: {ex}\nAnswer: {a}{end}" for ex, a in EXAMPLES)
    return few + f"Question: {q}\nAnswer:"


def popqa_candidates(pairs):
    for p in pairs:
        for fmt in SEPARATORS:
            for q in range(2):
                for a in range(2):
                    yield p[f"q{q}"], fmt, p[f"a{a}"], {"pair": p["pair"], "fmt": fmt, "q": q, "a": a}


def run(args, candidate_rows=None):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a GPU.")
    started = time.monotonic()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rev = args.revision if re.fullmatch(r"[0-9a-f]{40}", args.revision) else HfApi().model_info(args.model, revision=args.revision).sha
    tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=rev, torch_dtype=dtype, device_map={"": "cuda"}).eval()
    event = {k: tok.encode(v, add_special_tokens=False) for k, v in SEPARATORS.items()}
    if any(len(ids) != 1 for ids in event.values()):
        raise ValueError(f"Separators are not single tokens: {event}")
    event = {k: ids[0] for k, ids in event.items()}
    event["eos"] = tok.eos_token_id
    event_list = list(event.values())
    families = {}
    literal_bars = []
    if args.event_families:
        vocab = sorted(set(tok.get_vocab().values()))
        for off in range(0, len(vocab), 2048):
            batch = vocab[off:off+2048]
            texts = tok.batch_decode([[i] for i in batch], clean_up_tokenization_spaces=False)
            for i, s in zip(batch, texts):
                for key, delim in SEPARATORS.items():
                    if s.startswith(delim):
                        families.setdefault(key + "_start", []).append(i)
                if s == "|\n":
                    families.setdefault("bar_newline_exact", []).append(i)
                if s.startswith("|\n"):
                    families.setdefault("bar_newline_one_token_start", []).append(i)
                if s == "|":
                    literal_bars.append(i)
    records = [json.loads(line) for line in args.pairs.read_text(encoding="utf-8").splitlines()]
    if candidate_rows is None:
        candidates = list(popqa_candidates(records))
        if len(candidates) != 8 * len(records):
            raise AssertionError("Incomplete PopQA candidate grid")
        manifest_meta = {"pairs": len(records), "pair_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest()}
    else:
        candidates = candidate_rows
        manifest_meta = {"questions": len(records), "manifest_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest()}
    tasks = []
    for question, fmt, answer, item in candidates:
        context = prompt(question, fmt)
        prefix = tok.encode(context, add_special_tokens=True)
        full = tok.encode(context + " " + answer, add_special_tokens=True)
        if full[:len(prefix)] != prefix or len(full) <= len(prefix):
            raise ValueError(f"Answer token boundary failed for {item}")
        tasks.append((full, len(prefix), item))
    tasks.sort(key=lambda item: len(item[0]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    result = []
    with torch.inference_mode():
        for off in range(0, len(tasks), args.batch):
            chunk = tasks[off:off + args.batch]
            width = max(len(ids) for ids, _, _ in chunk)
            tokens = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _, _ in chunk], device="cuda")
            lengths = torch.tensor([len(ids) for ids, _, _ in chunk], device="cuda")
            mask = (torch.arange(width, device="cuda")[None, :] < lengths[:, None]).long()
            # Only project answer-predicting positions to the large vocabulary.
            hidden = model.base_model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
            needed = [(i, pos) for i, (ids, prefix, _) in enumerate(chunk) for pos in range(prefix - 1, len(ids))]
            ix, jx = zip(*needed)
            # For these Llama, Qwen and SmolLM base models the output head is linear.
            lp = model.get_output_embeddings()(hidden[list(ix), list(jx)]).float().log_softmax(dim=-1)
            second = {}
            if args.event_families:
                # A bar-newline byte prefix is either already emitted by one token,
                # or a literal bar token is followed by a newline-starting token.
                newmask = (torch.arange(width + 1, device="cuda")[None, :] <= lengths[:, None]).long()
                indices = torch.arange(len(chunk), device="cuda")
                for bar_id in literal_bars:
                    double = torch.nn.functional.pad(tokens, (0, 1), value=pad)
                    double[indices, lengths] = bar_id
                    nxt = model.base_model(input_ids=double, attention_mask=newmask, use_cache=False).last_hidden_state
                    after_bar = model.get_output_embeddings()(nxt[indices, lengths]).float().log_softmax(-1)
                    second[bar_id] = after_bar[:, families["newline_start"]].logsumexp(-1)
            if off == 0:
                check = model(input_ids=tokens[:1], attention_mask=mask[:1], use_cache=False).logits[0, len(chunk[0][0])-1].float().log_softmax(-1)
                pos = len(chunk[0][0]) - chunk[0][1]
                if (check[event_list] - lp[pos, event_list]).abs().max().item() > 0.3:
                    raise AssertionError("Base-model/head and reference full forward disagree")
            start = 0
            for b, (ids, prefix, item) in enumerate(chunk):
                n = len(ids) - prefix
                target = torch.tensor(ids[prefix:], device="cuda")
                ans = lp[start + torch.arange(n, device="cuda"), target]
                boundary = lp[start + n, event_list].tolist()
                extra = {key: lp[start + n, ids_].logsumexp(0).item() for key, ids_ in families.items()}
                if args.event_families:
                    terms = [lp[start + n, bar_id] + p[b] for bar_id, p in second.items()]
                    if "bar_newline_one_token_start" in extra:
                        terms.append(lp.new_tensor(extra["bar_newline_one_token_start"]))
                    extra["bar_newline_prefix"] = torch.stack(terms).logsumexp(0).item()
                result.append(dict(item, n=n, total=ans.sum().item(), **dict(zip(event, boundary)), **extra))
                start += n + 1
    if len(result) != len(candidates):
        raise AssertionError("Incomplete candidate grid")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, result)
    meta = {"model": args.model, "revision": rev, "seconds": time.monotonic() - started,
            "event_ids": event, "dtype": str(dtype), "gpu": torch.cuda.get_device_name(),
            "family_ids": families,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "batch": args.batch,
            **manifest_meta,
            "python": platform.python_version(), "versions": {p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "huggingface-hub", "tokenizers")}}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def win(values):
    import numpy as np
    return (np.sign(values) + 1) / 2


def draws(groups, count=2000):
    import numpy as np
    rng = np.random.default_rng(73402)
    pieces = [rng.choice(ix, size=(count, len(ix)), replace=True) for g in sorted(set(groups))
              if len(ix := np.flatnonzero(groups == g))]
    return np.concatenate(pieces, axis=1)


def interval(values, resamples):
    import numpy as np
    return [float(v) for v in np.quantile(values[resamples].mean(axis=1), [.025, .975])]


def summarize_assignments(pairs_path, scores, out):
    import numpy as np
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_json(pairs_path, lines=True).set_index("pair").sort_index()
    results, effects, relations, specificity, margins = [], [], [], [], []
    for path in scores:
        name = path.stem
        rows = pd.read_json(path, lines=True, precise_float=True)
        assert len(rows) == len(pairs) * 8 and {0, 1} == set(rows.q) == set(rows.a)
        assert not rows.duplicated(["pair", "q", "a", "fmt"]).any()
        assert set(rows.fmt) == {"bar", "newline"} and set(rows.pair) == set(pairs.index)
        values = ["length", "answer_sum", "answer_mean", "demonstrated", "other", "eos", "complete"]
        rows["length"] = rows.n
        rows["answer_sum"] = rows.total
        rows["answer_mean"] = rows.total / rows.n
        rows["demonstrated"] = np.where(rows.fmt == "bar", rows.bar, rows.newline)
        rows["other"] = np.where(rows.fmt == "bar", rows.newline, rows.bar)
        rows["complete"] = rows.answer_sum + rows.demonstrated
        assert np.isfinite(rows[values].to_numpy()).all()
        sign = np.where(rows.q == rows.a, 1, -1)
        signed = rows[values].mul(sign, axis=0)
        contrasts = signed.groupby([rows.fmt, rows.pair]).sum()
        assert (contrasts.length == 0).all()
        marg = contrasts.reset_index()
        marg["model"] = name
        margins.append(marg)
        per_fmt = {}
        for fmt in ["newline", "bar"]:
            d = contrasts.loc[fmt].reindex(pairs.index)
            group = pairs.relation.to_numpy()
            boot = draws(group)
            wins = {v: win(d[v].to_numpy()) for v in values}
            per_fmt[fmt] = wins
            for v in values:
                lo, hi = interval(wins[v], boot)
                results.append(dict(model=name, fmt=fmt, score=v, n=len(d), acc=wins[v].mean(),
                                    lo=lo, hi=hi, ties=int((d[v] == 0).sum()), mean_margin=d[v].mean()))
                for g in sorted(set(group)):
                    ix = group == g
                    relations.append(dict(model=name, fmt=fmt, score=v, relation=g, n=ix.sum(), acc=wins[v][ix].mean()))
            for test, ref in [("complete", "answer_sum"), ("demonstrated", "other"), ("demonstrated", "eos")]:
                delta = wins[test] - wins[ref]
                lo, hi = interval(delta, boot)
                effects.append(dict(model=name, fmt=fmt, test=test, ref=ref, n=len(d), diff=delta.mean(),
                                    lo=lo, hi=hi, gains=(delta > 0).sum(), losses=(delta < 0).sum()))
        for v in values:
            delta = per_fmt["bar"][v] - per_fmt["newline"][v]
            lo, hi = interval(delta, boot)
            specificity.append(dict(model=name, score=v, bar_minus_newline=delta.mean(), lo=lo, hi=hi))
    for fname, frame in [("accuracy", results), ("paired-differences", effects), ("by-relation", relations),
                         ("format-differences", specificity)]:
        pd.DataFrame(frame).to_csv(out / (fname + ".csv"), index=False)
    pd.concat(margins).to_csv(out / "assignment-margins.csv.gz", index=False, compression={"method":"gzip","mtime":0})


def words(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+", folded)


def key(text):
    return " ".join(words(text))


def trigrams(text):
    text = key(text)
    return set(text[i:i + 3] for i in range(len(text) - 2))


def jaccard(left, right):
    union = left | right
    return Fraction(len(left & right), len(union)) if union else Fraction(0)


def measure(subject, answer):
    s, a = set(words(subject)), set(words(answer))
    return {
        "shared_whole_token": int(bool(s & a)),
        "token_jaccard": jaccard(s, a),
        "character_trigram_jaccard": jaccard(trigrams(subject), trigrams(answer)),
    }


def summarize_overlap(rows):
    out = {"pairs": len(rows), "lexical_scores": {}}
    for metric in rows[0]["scores"]:
        scores = [row["scores"][metric] for row in rows]
        wins = sum(row["difference"] > 0 for row in scores)
        losses = sum(row["difference"] < 0 for row in scores)
        ties = len(scores) - wins - losses
        out["lexical_scores"][metric] = {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "assignment_accuracy_half_credit_ties": (wins + ties / 2) / len(scores),
            "true_cells_positive": sum(row["true_positive"] for row in scores),
            "swapped_cells_positive": sum(row["swapped_positive"] for row in scores),
            "mean_score_true_cells": float(sum(row["true_sum"] for row in scores) / (2 * len(scores))),
            "mean_score_swapped_cells": float(sum(row["swapped_sum"] for row in scores) / (2 * len(scores))),
        }
    for flag in ("multiple_subject_ids_same_question", "multiple_object_ids_same_question",
                 "source_wiki_title_omits_parenthetical_or_comma_qualifier",
                 "swapped_answer_in_source_question_aliases", "swapped_object_id_in_source_question"):
        out[flag] = sum(sum(row[flag]) for row in rows)
    objects = Counter(value for row in rows for value in row["object_ids"])
    out["distinct_object_ids"] = len(objects)
    out["repeated_object_ids"] = sum(count > 1 for count in objects.values())
    return out


def audit_candidate_words(tsv, pairs_path, out_path):
    with tsv.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source, delimiter="\t"))
    by_id = {r["id"]: r for r in records}
    assert len(by_id) == len(records)
    by_question = defaultdict(list)
    for r in records:
        by_question[key(r["question"])].append(r)
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines()]
    audits = []
    examples = defaultdict(list)
    pair_ids, used_questions, subjects = set(), set(), set()
    for pair in pairs:
        pair_id = pair["pair"]
        assert pair_id not in pair_ids
        pair_ids.add(pair_id)
        matched = [by_id[pair[f"id{i}"]] for i in (0, 1)]
        for i, r in enumerate(matched):
            assert [r["question"], r["obj"], r["subj_id"], r["obj_id"], r["prop"]] == [
                pair[f"q{i}"], pair[f"a{i}"], pair[f"subject{i}"], pair[f"object{i}"], pair["relation"]]
            assert key(r["question"]) not in used_questions and r["subj_id"] not in subjects
            used_questions.add(key(r["question"]))
            subjects.add(r["subj_id"])
        scores = [[measure(q["subj"], a["obj"]) for a in matched] for q in matched]
        audit = {"pair": pair_id, "relation": pair["relation"], "scores": {},
                 "object_ids": [r["obj_id"] for r in matched]}
        for metric in scores[0][0]:
            true = [scores[i][i][metric] for i in (0, 1)]
            swapped = [scores[i][1-i][metric] for i in (0, 1)]
            audit["scores"][metric] = {"true_sum": sum(true), "swapped_sum": sum(swapped),
                                       "difference": sum(true) - sum(swapped),
                                       "true_positive": sum(x > 0 for x in true),
                                       "swapped_positive": sum(x > 0 for x in swapped)}
        for i, r in enumerate(matched):
            group = by_question[key(r["question"])]
            foil = matched[1-i]
            aliases = {key(x) for entry in group for x in (entry["obj"], *json.loads(entry["possible_answers"]))}
            flags = {
                "multiple_subject_ids_same_question": len({x["subj_id"] for x in group}) > 1,
                "multiple_object_ids_same_question": len({x["obj_id"] for x in group}) > 1,
                "source_wiki_title_omits_parenthetical_or_comma_qualifier":
                    key(re.split(r"\s*\(|,", r["s_wiki_title"], maxsplit=1)[0]) == key(r["subj"])
                    and key(r["s_wiki_title"]) != key(r["subj"]),
                "swapped_answer_in_source_question_aliases": key(foil["obj"]) in aliases,
                "swapped_object_id_in_source_question": any(entry["obj_id"] == foil["obj_id"] for entry in group),
            }
            for name, value in flags.items():
                audit.setdefault(name, []).append(value)
                if value and len(examples[name]) < 10:
                    examples[name].append({"pair": pair_id, "question": r["question"],
                                           "wiki_title": r["s_wiki_title"], "gold": r["obj"], "foil": foil["obj"],
                                           "source_objects": sorted({x["obj"] for x in group})})
        if audit["scores"]["shared_whole_token"]["difference"] != 0:
            examples["non_tied_shared_token_pairs"].append(pair_id)
        audits.append(audit)
    selected = ["capital of-004", "capital of-043", "director-012", "place of birth-063"]
    review = [{key_: p[key_] for key_ in ("pair", "q0", "a0", "q1", "a1")} for p in pairs if p["pair"] in selected]
    verified = []
    for p in pairs:
        if (p["q1"], p["a1"], p["a0"]) == ("Who was the director of Pilot?", "Lesli Linka Glatter", "Jon Favreau"):
            verified.append({
                "pair": p["pair"], "question": p["q1"], "source_entity": by_id[p["id1"]]["s_wiki_title"],
                "source_gold": p["a1"], "foil": p["a0"], "unlisted_entity": "Pilot (Young Sheldon)",
                "evidence": "CBS's release names the episode Pilot and credits Jon Favreau as director. The displayed question names neither series. This case was selected by inspection and supplies no prevalence estimate.",
                "source_url": "https://www.paramountpressexpress.com/cbs-entertainment/releases/?view=48423",
            })
    result = {
        "source_sha256": hashlib.sha256(tsv.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
        "source_rows": len(records), "distinct_questions": len(used_questions), "distinct_subject_ids": len(subjects),
        "method": "Compare the subject span in the prompt with each candidate answer. Casefold, NFKC and split on non-alphanumeric characters, keeping all words. Use exact arithmetic for Jaccard contrasts. Positive scores mean at least one shared token or trigram. The shared-token heuristic has no training. The three metrics are exploratory, without model outcomes. Counts refer to individual question cells unless marked as pairs.",
        "quality_scope": "Source checks cover all PopQA TSV rows with the same normalized surface question. Qualifier omission compares the linked Wikipedia title to the displayed subject and is a proxy for underspecification. The targeted external check addresses a specific valid alternative reading. Other foils have not been independently adjudicated.",
        "verified_alternative_readings": verified,
        "slice_pairs": {
            "no_shared_token_decision": [r["pair"] for r in audits if r["scores"]["shared_whole_token"]["difference"] == 0],
            "exclude_capital_of": [r["pair"] for r in audits if r["relation"] != "capital of"],
            "single_subject_and_object_in_source": [
                r["pair"] for r in audits
                if not (any(r["multiple_subject_ids_same_question"]) or any(r["multiple_object_ids_same_question"]))
            ],
        },
        "relation_for_pair": {r["pair"]: r["relation"] for r in audits},
        "all": summarize_overlap(audits),
        "by_relation": {rel: summarize_overlap([r for r in audits if r["relation"] == rel])
                        for rel in sorted({r["relation"] for r in audits})},
        "examples": dict(examples), "illustrative_review_items": review,
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(audits)} pairs against {len(records)} source rows.")


def summarize_lexical_slices(margins_path, audit_path, output):
    import numpy as np
    import pandas as pd
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    relations = audit["relation_for_pair"]
    margins = pd.read_csv(margins_path, float_precision="round_trip")
    columns = ["demonstrated", "answer_sum", "complete"]
    assert np.isfinite(margins[columns].to_numpy()).all()
    assert not margins.duplicated(["model", "fmt", "pair"]).any()
    results = []
    for model, model_rows in margins.groupby("model"):
        assert set(model_rows["fmt"]) == {"bar", "newline"}
        for fmt, formatted in model_rows.groupby("fmt"):
            pairs = formatted.set_index("pair")
            assert set(pairs.index) == set(relations)
            for name, ids in audit["slice_pairs"].items():
                data = pairs.loc[sorted(ids)]
                groups = np.array([relations[i] for i in data.index])
                boot = draws(groups)
                wins = {score: win(data[score].to_numpy()) for score in columns}
                difference = wins["complete"] - wins["answer_sum"]
                low, high = interval(difference, boot)
                result = {
                    "model": model, "fmt": fmt, "slice": name, "pairs": len(data),
                    "relations": len(set(groups)),
                    **{f"{score}_acc": float(w.mean()) for score, w in wins.items()},
                    "complete_minus_answer_sum": float(difference.mean()),
                    "ci_low": low, "ci_high": high,
                    "pair_gains": int((difference > 0).sum()), "pair_losses": int((difference < 0).sum()),
                }
                results.append(result)
    if not results:
        raise ValueError("No complete model/format groups in margin file")
    pd.DataFrame(results).to_csv(output, index=False)
    print(f"Wrote {len(results)} model-format-slice summaries.")


def compare_tokenizations(pairs_file, directory, out):
    import numpy as np
    import pandas as pd
    pairs = pd.read_json(pairs_file, lines=True).set_index("pair").sort_index()
    boot = draws(pairs.relation.to_numpy())
    results = []
    for path in sorted(directory.glob("*-families.jsonl")):
        name = path.name.split("-")[0]
        keys = ["pair", "fmt", "q", "a"]
        scored = pd.read_json(path, lines=True, precise_float=True).set_index(keys).sort_index()
        original = pd.read_json(directory / (name + ".jsonl"), lines=True, precise_float=True).set_index(keys).sort_index()
        assert scored.index.equals(original.index)
        max_diff = (scored[["total", "bar", "newline"]] - original[["total", "bar", "newline"]]).abs().to_numpy().max()
        for fmt in ("newline", "bar"):
            g = scored.xs(fmt, level="fmt").reset_index()
            sign = np.where(g.q == g.a, 1, -1)

            def assign(scores):
                return win((scores * sign).groupby(g.pair).sum().reindex(pairs.index).to_numpy())

            literal = assign(g[fmt])
            baseline = assign(g.total)
            family = g[fmt + "_start"]
            assert np.min(family - g[fmt]) >= -1e-5
            if fmt == "bar":
                assert np.max(g["bar_newline_prefix"] - family) <= 1e-5
            summary = [(fmt, g[fmt]), (fmt + "_start", family)]
            if fmt == "bar":
                summary.append(("bar_newline_prefix", g.bar_newline_prefix))
            for event, scores in summary:
                w, joint = assign(scores), assign(scores + g.total)
                dlo, dhi = interval(w - literal, boot)
                blo, bhi = interval(joint - baseline, boot)
                lo, hi = interval(w, boot)
                results.append(dict(model=name, fmt=fmt, event=event, n=len(w), acc=w.mean(), lo=lo, hi=hi,
                    delta_vs_literal=(w-literal).mean(), delta_lo=dlo, delta_hi=dhi, joint=joint.mean(),
                    gain_over_answer_only=(joint-baseline).mean(), gain_lo=blo, gain_hi=bhi,
                    median_literal_share=np.median(np.exp(g[fmt]-family)),
                    median_event_probability=np.median(np.exp(scores)), max_exact_rerun_difference=max_diff))
    if not results:
        raise ValueError("No model output files matched *-families.jsonl")
    pd.DataFrame(results).to_csv(out, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Select reciprocal PopQA pairs")
    prep.add_argument("tsv", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--count", type=int, default=64)
    score = sub.add_parser("score", help="Score all candidate assignments with a checkpoint")
    score.add_argument("model")
    score.add_argument("pairs", type=Path)
    score.add_argument("out", type=Path)
    score.add_argument("--revision", default="main")
    score.add_argument("--batch", type=int, default=16)
    score.add_argument("--event-families", action="store_true", help="Also score all tokens whose decoding starts with the delimiter")
    results = sub.add_parser("analyze", help="Compute assignment accuracies and paired intervals")
    results.add_argument("pairs", type=Path)
    results.add_argument("out", type=Path)
    results.add_argument("scores", type=Path, nargs="+")
    audit = sub.add_parser("lexical-audit", help="Audit answer and question overlap against the source TSV")
    for name in ("tsv", "pairs", "output"):
        audit.add_argument(name, type=Path)
    slices = sub.add_parser("lexical-slices", help="Compare margins on the lexical audit subsets")
    for name in ("margins", "audit", "output"):
        slices.add_argument(name, type=Path)
    events = sub.add_parser("tokenization", help="Compare literal and printed endings on the same pairs")
    for name in ("pairs", "directory", "out"):
        events.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "score":
        run(args)
    elif args.command == "analyze":
        summarize_assignments(args.pairs, args.scores, args.out)
    elif args.command == "lexical-audit":
        audit_candidate_words(args.tsv, args.pairs, args.output)
    elif args.command == "lexical-slices":
        summarize_lexical_slices(args.margins, args.audit, args.output)
    else:
        compare_tokenizations(args.pairs, args.directory, args.out)


if __name__ == "__main__":
    main()
