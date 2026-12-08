"""Interchange one calibrated projection at the last prompt position of a frozen chat model."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from evaluate import PINS, Reader, menu
from replicate import chat, fresh
from run import make_scenes
from worlds import generate


FITS = ("original", "balanced")
ARMS = ("sham", "original", "original_orth", "balanced", "balanced_orth")
SEED = "interchange-2026-12-07-v1"
OPENERS = "which what when where who whose how is are am can could would do does did was were will have has may should".split()


def fit_direction(hidden, labels):
    x = hidden.astype(np.float64)
    x -= x.mean(0)
    x /= np.sqrt(np.mean(np.sum(x*x, axis=1)))
    w = LogisticRegression(C=10, max_iter=500).fit(x, labels).coef_[0]
    return (w / np.linalg.norm(w)).astype(np.float32)


def texts(reader, rows, fmt):
    messages = [r["messages"] if fmt == "native" else menu(r, "action", fmt == "ba")[0] for r in rows]
    return [reader.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]


def block_tensor(output):
    return output[0] if isinstance(output, tuple) else output


def read_mid(reader, prompts, batch):
    result = []
    def capture(module, inputs, output):
        result.append(block_tensor(output)[:, -1].float().cpu().numpy())
    hook = reader.blocks["mid"].register_forward_hook(capture)
    try:
        for i in range(0, len(prompts), batch):
            encoded = reader.encode(prompts[i:i+batch])
            assert torch.all(encoded.attention_mask[:, -1] == 1)
            reader.lm.model(**encoded, use_cache=False)
    finally:
        hook.remove()
    return np.concatenate(result)


def donors(rows):
    # Pair alternate questions about identical records, or alternate assignments at identical rarity.
    pairs = defaultdict(list)
    for i, r in enumerate(rows):
        held_fixed = r["group"] if r["dataset"] == "balanced" else r["rare"]
        pairs[(r["dataset"], r["scene_id"], held_fixed)].append(i)
    donor = np.full(len(rows), -1)
    for a, b in pairs.values():
        assert rows[a]["different"] != rows[b]["different"]
        donor[a], donor[b] = b, a
    assert (donor >= 0).all() and np.array_equal(donor[donor], np.arange(len(rows)))
    return donor


def get_deltas(hidden, donor, vectors):
    # Each recipient/donor pair shares a signed, random orthogonal intervention axis.
    # Both arms transport exactly |projection difference| before casting to model precision.
    rng = np.random.default_rng(90431)
    out = {"sham": np.zeros_like(hidden)}
    for name, w in vectors.items():
        alpha = (hidden[donor] - hidden) @ w
        noise = rng.standard_normal(hidden.shape, dtype=np.float32)
        noise -= (noise @ w)[:, None] * w[None, :]
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        noise = noise[np.minimum(np.arange(len(hidden)), donor)]
        assert np.max(np.abs(noise @ w)) < 1e-4
        out[name] = alpha[:, None] * w
        out[name+"_orth"] = alpha[:, None] * noise
        np.testing.assert_allclose(np.linalg.norm(out[name], axis=1),
                                   np.linalg.norm(out[name+"_orth"], axis=1), rtol=1e-4, atol=1e-6)
    return out


def token_ids(tok, words):
    ids = set()
    for w in words:
        for form in {w, w.capitalize(), " "+w, " "+w.capitalize()}:
            pieces = tok.encode(form, add_special_tokens=False)
            if len(pieces) == 1:
                ids.add(pieces[0])
    return sorted(ids)


class PrefillEdit:
    def __init__(self, delta):
        self.delta = delta
        self.applied = False
        self.actual = None

    def __call__(self, module, inputs, output):
        if self.applied:
            return
        x = block_tensor(output)
        if x.shape[1] <= 1:
            raise ValueError("Expected to edit a full chat prefill before decoding")
        self.applied = True
        old = x[:, -1]
        moved = (old.float() + torch.as_tensor(self.delta, device=x.device)).to(x.dtype)
        self.actual = torch.linalg.vector_norm(moved.float() - old.float(), dim=1).cpu().tolist()
        y = x.clone()
        y[:, -1] = moved
        return (y,) + output[1:] if isinstance(output, tuple) else y


def native_question(text):
    return int("?" in text)


def evidence_question(text, row):
    text = text.casefold()
    field = row["clarification"].removeprefix("Which ").rstrip("?").casefold()
    keys = [field] + [v.casefold() for v in row["clarifier_replies"]]
    import re
    return int(native_question(text) and any(re.search(r"\b"+re.escape(k)+r"\b", text) for k in keys))


def inspect_arm(reader, prompts, deltas, fmt, batch, openers, qmark):
    result = []
    for i in range(0, len(prompts), batch):
        encoded = reader.encode(prompts[i:i+batch])
        assert torch.all(encoded.attention_mask[:, -1] == 1)
        edit = PrefillEdit(deltas[i:i+batch])
        hook = reader.blocks["mid"].register_forward_hook(edit)
        try:
            state = reader.lm.model(**encoded, use_cache=False).last_hidden_state[:, -1]
            logits = reader.lm.get_output_embeddings()(state).float()
        finally:
            hook.remove()
        assert edit.applied
        if fmt == "native":
            p = logits.softmax(-1)
            top = p.argmax(1).cpu().tolist()
            values = p[:, openers].sum(1).cpu().tolist()
            marks = p[:, qmark].sum(1).cpu().tolist()
            for a, m, token, norm in zip(values, marks, top, edit.actual):
                result.append(dict(score=a, p_literal_question_mark=m, first_token=reader.tok.decode([token]),
                                   argmax_is_opener=int(token in openers), actual_norm=norm))
        else:
            actions = torch.stack([torch.logsumexp(logits[:, group], 1) for group in reader.letters[:2]], dim=1)
            p_ask = actions.softmax(1)[:, int(fmt == "ba")].cpu().tolist()
            mass = (actions.logsumexp(1)-logits.logsumexp(1)).exp().cpu().tolist()
            for a, m, norm in zip(p_ask, mass, edit.actual):
                result.append(dict(score=a, mass_valid_actions=m, actual_norm=norm))
    return result


def free_sample(rows):
    # One full scene in each domain, then one opposing-label pair in each construction.
    chosen = {}
    for r in rows:
        chosen.setdefault((r["dataset"], r["domain"]), r["scene_id"])
    return [i for i,r in enumerate(rows) if r["scene_id"] == chosen[r["dataset"],r["domain"]]
            and (r["group"] == 0 if r["dataset"] == "balanced" else r["rare"] == 0)]


def generate_sample(reader, rows, prompts, indices, deltas, batch):
    result = {}
    for lo in range(0, len(indices), batch):
        ids = indices[lo:lo+batch]
        encoded = reader.encode([prompts[i] for i in ids])
        assert torch.all(encoded.attention_mask[:, -1] == 1)
        edit = PrefillEdit(deltas[ids])
        hook = reader.blocks["mid"].register_forward_hook(edit)
        try:
            seq = reader.lm.generate(**encoded, do_sample=False, use_cache=True, max_new_tokens=44,
                                     pad_token_id=reader.tok.pad_token_id)
        finally:
            hook.remove()
        assert edit.applied
        generated = seq[:, encoded.input_ids.shape[1]:]
        for i,t in zip(ids, reader.tok.batch_decode(generated, skip_special_tokens=True)):
            result[i] = dict(text=t.strip(), has_question=native_question(t),
                             mentions_missing_field_in_question=evidence_question(t,rows[i]))
    return result


def clustered(rows, values):
    # Reversals and options from the same generated scene remain together.
    # This interval conditions on the four fixed domains and two specified checkpoints.
    per_domain = defaultdict(lambda: defaultdict(list))
    for r,v in zip(rows, values):
        per_domain[r["domain"]][r["scene_id"]].append(v)
    rng = np.random.default_rng(89573)
    draws = []
    for scenes in per_domain.values():
        a = np.array([np.mean(v) for v in scenes.values()])
        draws.append(rng.choice(a, (4000,len(a)), replace=True).mean(1))
    dist = np.mean(draws, axis=0)
    return dict(mean=float(np.mean(values)), interval=np.quantile(dist,[.025,.975]).tolist(),
                n_states=len(rows), n_scenes=sum(map(len,per_domain.values())))


def summarize(rows, raw, donor):
    summary = {}
    for dataset in ("balanced", "factorial"):
        js = [i for i,r in enumerate(rows) if r["dataset"] == dataset]
        subset = [rows[i] for i in js]
        sign = np.array([2*rows[donor[i]]["different"]-1 for i in js])
        group = summary[dataset] = {}
        def scores(formats, arm):
            return np.mean([[raw[i][f][arm]["score"] for i in js] for f in formats],axis=0)
        for endpoint,formats in [("action_p_ask",("ab","ba")), ("native_opener_mass",("native",))]:
            reports = group[endpoint] = {}
            sham = scores(formats,"sham")
            for name in FITS:
                move = scores(formats,name)
                control = scores(formats,name+"_orth")
                reports[name] = {k:clustered(subset, sign*d) for k,d in [
                    ("projection_minus_sham", move-sham), ("projection_minus_orthogonal",move-control),
                    ("orthogonal_minus_sham",control-sham)]}
    return summary


@torch.inference_mode()
def main(args):
    reader = Reader(args.model)
    assert reader.tok.padding_side == "left"
    source = [fresh(s) for s in make_scenes() if s["split"] == "cal"]
    cal = {
        "original": [dict(messages=chat(s),different=s["split_answer"]) for s in source],
        "balanced": generate("calibration",4),  # Same balanced + factorial mixture as evaluate.py.
    }
    rows = generate(SEED,args.scenes)
    donor = donors(rows)
    subset = free_sample(rows)
    raw = [dict() for r in rows]
    openers = token_ids(reader.tok,OPENERS)
    qmark = token_ids(reader.tok,["?"])
    assert openers and qmark and not set(openers).intersection(qmark)
    for fmt in ("ab","ba","native"):
        directions = {}
        for name, eligible in cal.items():
            obs = read_mid(reader,texts(reader,eligible,fmt),args.batch)
            directions[name] = fit_direction(obs, [r["different"] for r in eligible])
        prompts = texts(reader,rows,fmt)
        h = read_mid(reader,prompts,args.batch)
        deltas = get_deltas(h,donor,directions)
        for i,r in enumerate(raw):
            r[fmt] = {"cos_calibration_axes":float(directions["original"]@directions["balanced"])}
            for name,w in directions.items():
                r[fmt][name+"_projection_change"] = float((h[donor[i]]-h[i])@w)
        for arm in ARMS:
            score = inspect_arm(reader,prompts,deltas[arm],fmt,args.batch,openers,qmark)
            free = generate_sample(reader,rows,prompts,subset,deltas[arm],min(args.batch,8)) if fmt == "native" else {}
            for i,s in enumerate(score):
                r = raw[i][fmt]
                r[arm] = dict(s, requested_norm=float(np.linalg.norm(deltas[arm][i])))
                if i in free: r[arm].update(free[i])
            print(fmt,arm,len(score),flush=True)
    metadata = dict(model=args.model,checkpoint=PINS[args.model],seed=SEED,scenes_per_domain=args.scenes,
                    block_index=len(reader.lm.model.layers)//2-1,free_indices=subset,
                    opener_token_ids=openers,opener_words=OPENERS,question_mark_ids=qmark,
                    calibration_sizes={name:len(items) for name,items in cal.items()})
    result = dict(metadata=metadata,summary=summarize(rows,raw,donor),
                  states=[dict(row,row_index=i,donor_index=int(donor[i]),measures=raw[i]) for i,row in enumerate(rows)])
    path = args.out/f"{args.model}-causal.json"
    path.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    print("Saved",path,"scenes",args.scenes*4,"states",len(rows),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",choices=PINS)
    parser.add_argument("--scenes", type=int, default=6)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.scenes < 1 or args.batch < 1: parser.error("--scenes and --batch must be positive")
    main(args)
