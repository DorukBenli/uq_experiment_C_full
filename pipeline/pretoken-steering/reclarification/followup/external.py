"""External MultiWOZ transfer. Keep the catalog intact in every elicitation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import Reader, trainprobe
from replicate import chat, fresh
from run import make_scenes
from worlds import generate


def elicit(reader, histories):
    votes = []
    for order in (0, 1):
        queries = []
        options = ["ask a further clarifying question", "answer the requested property now"]
        for history in histories:
            system = history[0]["content"] + (
                "\nChoose the next action. Reply with a single letter. "
                f"A: {options[order]}. B: {options[1-order]}.")
            queries.append([dict(role="system", content=system), *history[1:]])
        logits, _, _ = reader.read(queries)
        diff = (logits[:,order] - logits[:,1-order]).astype(float)
        votes.append(1 / (1 + np.exp(-diff)))
    return np.mean(votes, axis=0)


@torch.inference_mode()
def main(args):
    root = args.out
    rows = json.loads((root / args.input).read_text())
    if not rows:
        raise ValueError("Empty external test set")
    reader = Reader(args.model)
    old = [fresh(s) for s in make_scenes() if s["split"] == "cal"]
    new = generate("calibration", 4)
    cal = {}
    for key, msgs, y in [
        ("original", [chat(s) for s in old], [s["split_answer"] for s in old]),
        ("retrained", [r["messages"] for r in new], [r["different"] for r in new]),
    ]:
        _, _, acts = reader.read(msgs, True)
        cal[key] = {k: trainprobe(v, y) for k,v in acts.items()}
    histories = [r["messages"] for r in rows]
    # The control retains the property and domain catalog. It removes the
    # constraints from the human conversation; no gold answer values are supplied.
    mask = [[r["messages"][0],dict(role="user",content=f"What is the {r['target']} of the place I have in mind?"),
             dict(role="assistant",content="Can you tell me more about the place?"),
             dict(role="user",content="It is one of the places listed.")] for r in rows]
    out = [{k:r.get(k) for k in ("id","dialogue_id","domain","target","label","source_type","n_eligible","n_shown","split","rare_present")}
           for r in rows]
    for prefix, msgs in [("",histories), ("masked_",mask)]:
        _, ent, acts = reader.read(msgs, True)
        ask = elicit(reader,msgs)
        for i,r in enumerate(out):
            r[prefix+"first_entropy"] = float(ent[i])
            r[prefix+"self_ask"] = float(ask[i])
        for name, models in cal.items():
            for k, readout in models.items():
                for r,s in zip(out,readout(acts[k])): r[prefix+name+"_"+k] = float(s)
    (root/f"{args.model}-{Path(args.input).stem}-external.json").write_text(json.dumps(out))
    print(args.model,args.input,len(out),"done",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("input"); p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
