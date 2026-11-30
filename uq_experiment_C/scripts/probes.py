"""Fit the original sparse probes, format baselines, and external replication models."""

import argparse
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def read_rows(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def read_cache(directory, *, include_em=True):
    directory = Path(directory)
    shards = sorted(p for p in directory.glob("shard_*") if (p / "done").exists())
    rows = [row for shard in shards for row in read_rows(shard / "rows.jsonl")]
    index = {row["id"]: i for i, row in enumerate(rows)}
    scores = {row["id"]: row["align"] for row in read_rows(directory / "align.jsonl")}
    labels = {"align": np.array([scores.get(row["id"], np.nan) for row in rows], dtype=np.float32)}
    if include_em:
        labels["em"] = np.array([row["correct"] for row in rows], dtype=np.float32)
    with (directory / "membership.json").open() as stream:
        membership = json.load(stream)["membership"]
    return shards, rows, index, labels, membership


def activations(shards, layer, feature):
    return np.concatenate([np.load(shard / f"L{layer}_{feature}.npy") for shard in shards]).astype(np.float32)


def prr(quality, uncertainty, *, stable=True):
    # The first pass used NumPy's default quicksort for ties. Follow-ups used stable order.
    def retained_area(scores):
        order = np.argsort(scores, kind="stable" if stable else "quicksort")
        return (np.cumsum(quality[order]) / np.arange(1, len(quality) + 1)).mean()

    random_area = quality.mean()
    return (retained_area(uncertainty) - random_area) / (retained_area(-quality) - random_area + 1e-12)


def corr_cols(activations, labels):
    centered = activations - activations.mean(0)
    target = labels - labels.mean()
    return (centered * target[:, None]).sum(0) / (np.sqrt((centered**2).sum(0) * (target**2).sum()) + 1e-12)


def load_sae(layer, device, release="llama_scope_lxr_8x"):
    from sae_lens import SAE

    result = SAE.from_pretrained(release, f"l{layer}r_8x", device=device)
    return result[0] if isinstance(result, tuple) else result


def encode(sae, values, device, batch_size=512):
    import torch

    with torch.no_grad():
        batches = []
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(device, dtype=sae.dtype)
            batches.append(sae.encode(batch).float().cpu().numpy())
    return np.concatenate(batches)


def log(*messages):
    print(*messages, flush=True)


LONG = {"pubmed_qa", "med_quad", "xsum", "cnn_dailymail", "samsum"}


def format_features(r, nt):
    s = r["pred"]
    lim = 128 if r["source"] in LONG else 24
    return [
        np.log1p(nt),
        np.log1p(len(s)),
        len(s.split()),
        float(s.rstrip().endswith(".")),
        len(re.findall(r"[.!?](\s|$)", s)),
        float(any(c.isdigit() for c in s)),
        float(not s.strip() or s.strip().lower() == "none"),
        sum(c.isalpha() for c in s) / max(len(s), 1),
        float(s[:1].isupper()),
        float(nt >= lim - 1),
    ]


def stack_fit(Ftr, ytr, Fev, extra_tr=None, extra_ev=None):
    A, B = Ftr, Fev
    if extra_tr is not None:
        A, B = np.c_[Ftr, extra_tr], np.c_[Fev, extra_ev]
    s = StandardScaler().fit(A)
    return Ridge(alpha=1.0).fit(s.transform(A), ytr), s, A, B


def initial(a):
    """Compare supervised probes and sparse features under the original shift settings."""
    out = a.out or os.path.join(a.run, "analysis")
    os.makedirs(out, exist_ok=True)
    shards, rows, idx, labels, mem = read_cache(a.run, include_em=False)
    y_all = labels["align"]
    print(f"{len(rows)} rows from {len(shards)} shards; {np.isnan(y_all).sum()} missing AlignScore", flush=True)
    res = []
    for layer in [int(l) for l in a.layers.split(",")]:
        sae = load_sae(layer, "cuda", a.sae_release)
        for feat in a.features.split(","):
            X_all = activations(shards, layer, feat)
            Z_all = encode(sae, X_all, "cuda", 2048)
            print(
                f"layer {layer} {feat}: X {X_all.shape}, Z {Z_all.shape}, mean L0 {(Z_all > 0).sum(1).mean():.1f}",
                flush=True,
            )
            for ds in a.datasets.split(","):
                for st in a.settings.split(","):
                    tr = np.array([idx[i] for i in mem[f"{ds}|{st}|train"] if i in idx])
                    ev = np.array([idx[i] for i in mem[f"{ds}|{st}|eval"] if i in idx])
                    tr = tr[~np.isnan(y_all[tr])]
                    ev = ev[~np.isnan(y_all[ev])]
                    ytr, yev = y_all[tr], y_all[ev]
                    sc = StandardScaler().fit(X_all[tr])
                    Xtr, Xev = sc.transform(X_all[tr]), sc.transform(X_all[ev])
                    preds = {}
                    preds["ridge"] = Ridge(alpha=100.0).fit(Xtr, ytr).predict(Xev)
                    preds["saplma"] = (
                        MLPRegressor(
                            hidden_layer_sizes=(256, 128, 64), max_iter=200, early_stopping=True, random_state=0
                        )
                        .fit(Xtr, ytr)
                        .predict(Xev)
                    )
                    Ztr, Zev = Z_all[tr], Z_all[ev]
                    c = np.nan_to_num(corr_cols(Ztr, ytr))
                    top = np.argsort(-np.abs(c))
                    j = top[0]
                    preds["sae_top1"] = np.sign(c[j]) * Zev[:, j]
                    k10 = top[:10]
                    mu, sd = Ztr[:, k10].mean(0), Ztr[:, k10].std(0) + 1e-6
                    preds["sae_top10"] = (((Zev[:, k10] - mu) / sd) * np.sign(c[k10])).sum(1)
                    k200 = top[:200]
                    zs = StandardScaler().fit(Ztr[:, k200])
                    preds["sae_ridge"] = (
                        Ridge(alpha=10.0).fit(zs.transform(Ztr[:, k200]), ytr).predict(zs.transform(Zev[:, k200]))
                    )
                    for m, pr in preds.items():
                        res.append(
                            dict(
                                layer=layer,
                                feature=feat,
                                dataset=ds,
                                setting=st,
                                method=m,
                                prr=prr(yev, -pr, stable=False),
                                n_train=len(tr),
                                n_eval=len(ev),
                                top_latent=int(j) if m == "sae_top1" else -1,
                                top_corr=float(c[j]) if m == "sae_top1" else np.nan,
                            )
                        )
                    print(ds, st, {m: round(r["prr"], 3) for m, r in zip(preds, res[-len(preds) :])}, flush=True)
            pd.DataFrame(res).to_csv(os.path.join(out, "results.csv"), index=False)

    df = pd.DataFrame(res)
    order = a.settings.split(",")
    summ = df.pivot_table(index=["layer", "feature", "method"], columns="setting", values="prr", aggfunc="mean")[
        order
    ]
    summ.to_csv(os.path.join(out, "summary.csv"))
    print(summ.round(3).to_string())
    print("ANALYSIS DONE", flush=True)


def bootstrap(a):
    """Repeat probe fitting with multiple seeds and paired bootstrap intervals."""
    import torch

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shards, rows, idx, Y, mem = read_cache(a.run)
    log(f"{len(rows)} rows, {len(shards)} shards, device={dev}")
    res, boots, lat, preds_store = [], [], {}, {}
    rng = np.random.default_rng(0)
    for layer in [int(l) for l in a.layers.split(",")]:
        X_all = activations(shards, layer, "mean")
        sae = load_sae(layer, dev)
        Z_all = encode(sae, X_all, dev, 1024)
        del sae
        log(f"layer {layer}: X {X_all.shape} Z {Z_all.shape}")
        for lab in a.labels.split(","):
            y_all = Y[lab]
            for ds in a.datasets.split(","):
                for st in a.settings.split(","):
                    tr = np.array([idx[i] for i in mem[f"{ds}|{st}|train"] if i in idx])
                    ev = np.array([idx[i] for i in mem[f"{ds}|{st}|eval"] if i in idx])
                    tr = tr[~np.isnan(y_all[tr])]
                    ev = ev[~np.isnan(y_all[ev])]
                    ytr, yev = y_all[tr], y_all[ev]
                    sc = StandardScaler().fit(X_all[tr])
                    Xtr, Xev = sc.transform(X_all[tr]), sc.transform(X_all[ev])
                    P = {"ridge": Ridge(alpha=100.0).fit(Xtr, ytr).predict(Xev)}
                    for s in range(a.seeds):
                        P[f"saplma_s{s}"] = (
                            MLPRegressor(
                                hidden_layer_sizes=(256, 128, 64),
                                max_iter=200,
                                early_stopping=True,
                                random_state=s,
                            )
                            .fit(Xtr, ytr)
                            .predict(Xev)
                        )
                    P["saplma"] = np.mean([P[f"saplma_s{s}"] for s in range(a.seeds)], 0)  # seed-averaged
                    Ztr, Zev = Z_all[tr], Z_all[ev]
                    c = np.nan_to_num(corr_cols(Ztr, ytr))
                    top = np.argsort(-np.abs(c))
                    P["sae_top1"] = np.sign(c[top[0]]) * Zev[:, top[0]]
                    k10 = top[:10]
                    mu, sd = Ztr[:, k10].mean(0), Ztr[:, k10].std(0) + 1e-6
                    P["sae_top10"] = (((Zev[:, k10] - mu) / sd) * np.sign(c[k10])).sum(1)
                    k200 = top[:200]
                    zs = StandardScaler().fit(Ztr[:, k200])
                    P["sae_ridge"] = (
                        Ridge(alpha=10.0).fit(zs.transform(Ztr[:, k200]), ytr).predict(zs.transform(Zev[:, k200]))
                    )
                    lat[f"L{layer}|{lab}|{ds}|{st}"] = [[int(j), round(float(c[j]), 4)] for j in k10]
                    key = f"L{layer}|{lab}|{ds}|{st}"
                    preds_store[key + "|y"] = yev
                    for m, pr in P.items():
                        preds_store[key + "|" + m] = pr.astype(np.float32)
                        res.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=m,
                                prr=prr(yev, -pr),
                                n_train=len(tr),
                                n_eval=len(ev),
                                base_rate=float(yev.mean()),
                            )
                        )
                    # paired bootstrap over eval examples
                    main = ["ridge", "saplma", "sae_top1", "sae_top10", "sae_ridge"]
                    B = np.zeros((a.n_boot, len(main)))
                    for b in range(a.n_boot):
                        ii = rng.integers(0, len(ev), len(ev))
                        B[b] = [prr(yev[ii], -P[m][ii]) for m in main]
                    for k, m in enumerate(main):
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=m,
                                lo=np.percentile(B[:, k], 2.5),
                                hi=np.percentile(B[:, k], 97.5),
                            )
                        )
                    for ref in ["saplma", "ridge"]:
                        d = B[:, main.index("sae_top10")] - B[:, main.index(ref)]
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=f"diff_top10_minus_{ref}",
                                lo=np.percentile(d, 2.5),
                                hi=np.percentile(d, 97.5),
                                mean=d.mean(),
                                p_le0=float((d <= 0).mean()),
                            )
                        )
                    log(layer, lab, ds, st, {m: round(prr(yev, -P[m]), 3) for m in main})
            pd.DataFrame(res).to_csv(os.path.join(a.out, "results2.csv"), index=False)
            pd.DataFrame(boots).to_csv(os.path.join(a.out, "boot2.csv"), index=False)
            json.dump(lat, open(os.path.join(a.out, "latents2.json"), "w"))
    np.savez_compressed(os.path.join(a.out, "preds2.npz"), **preds_store)
    log("ANALYSIS2 DONE")


def format_baselines(a):
    """Test the incremental PRR of learned features above answer format and length."""
    import torch
    from scipy.stats import spearmanr

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shards, rows, idx, Y, mem = read_cache(a.run)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        ntok = np.array([len(tok.encode(r["pred"], add_special_tokens=False)) for r in rows], dtype=np.float32)
        log("token counts from", a.tokenizer)
    except Exception as e:
        log("tokenizer failed, using word count*1.3:", repr(e)[:100])
        ntok = np.array([1.3 * len(r["pred"].split()) for r in rows], dtype=np.float32)
    F_all = np.array([format_features(r, n) for r, n in zip(rows, ntok)], dtype=np.float32)
    log(f"{len(rows)} rows; format features {F_all.shape}")
    res, boots = [], []
    rng = np.random.default_rng(0)
    main = ["len_tok", "fmt_ridge", "ridge", "saplma", "sae_top10", "fmt_top10", "fmt_saplma"]
    for layer in [int(l) for l in a.layers.split(",")]:
        X_all = activations(shards, layer, "mean")
        sae = load_sae(layer, dev)
        Z_all = encode(sae, X_all, dev)
        del sae
        torch.cuda.empty_cache()
        log(f"layer {layer}: X {X_all.shape} Z {Z_all.shape}")
        for lab in a.labels.split(","):
            y_all = Y[lab]
            for ds in a.datasets.split(","):
                for st in a.settings.split(","):
                    tr = np.array([idx[i] for i in mem[f"{ds}|{st}|train"] if i in idx])
                    ev = np.array([idx[i] for i in mem[f"{ds}|{st}|eval"] if i in idx])
                    tr = tr[~np.isnan(y_all[tr])]
                    ev = ev[~np.isnan(y_all[ev])]
                    ytr, yev = y_all[tr], y_all[ev]
                    P = {}
                    # format-only baselines
                    sgn = np.sign(np.corrcoef(ntok[tr], ytr)[0, 1]) or 1.0
                    P["len_tok"] = sgn * ntok[ev]
                    Ftr, Fev = F_all[tr], F_all[ev]
                    m, s, A, B = stack_fit(Ftr, ytr, Fev)
                    P["fmt_ridge"] = m.predict(s.transform(B))
                    # activation probes
                    sc = StandardScaler().fit(X_all[tr])
                    Xtr, Xev = sc.transform(X_all[tr]), sc.transform(X_all[ev])
                    P["ridge"] = Ridge(alpha=100.0).fit(Xtr, ytr).predict(Xev)
                    sp_tr, sp_ev = [], []
                    for sd in range(a.seeds):
                        mlp = MLPRegressor(
                            hidden_layer_sizes=(256, 128, 64), max_iter=200, early_stopping=True, random_state=sd
                        ).fit(Xtr, ytr)
                        sp_ev.append(mlp.predict(Xev))
                        sp_tr.append(mlp.predict(Xtr))
                    P["saplma"] = np.mean(sp_ev, 0)
                    saplma_tr = np.mean(sp_tr, 0)
                    Ztr, Zev = Z_all[tr], Z_all[ev]
                    c = np.nan_to_num(corr_cols(Ztr, ytr))
                    k10 = np.argsort(-np.abs(c))[:10]
                    mu, sd_ = Ztr[:, k10].mean(0), Ztr[:, k10].std(0) + 1e-6
                    t10 = lambda Z: (((Z[:, k10] - mu) / sd_) * np.sign(c[k10])).sum(1)
                    P["sae_top10"] = t10(Zev)
                    # does the SAE / probe add anything on top of format?
                    m, s, A, B = stack_fit(Ftr, ytr, Fev, t10(Ztr)[:, None], P["sae_top10"][:, None])
                    P["fmt_top10"] = m.predict(s.transform(B))
                    m, s, A, B = stack_fit(Ftr, ytr, Fev, saplma_tr[:, None], P["saplma"][:, None])
                    P["fmt_saplma"] = m.predict(s.transform(B))
                    rho = spearmanr(P["sae_top10"], ntok[ev]).correlation
                    rho_y = spearmanr(ntok[ev], yev).correlation
                    for mth in main:
                        res.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=mth,
                                prr=prr(yev, -P[mth]),
                                n_train=len(tr),
                                n_eval=len(ev),
                                rho_top10_len=rho,
                                rho_len_y=rho_y,
                            )
                        )
                    Bm = np.zeros((a.n_boot, len(main)))
                    for b in range(a.n_boot):
                        ii = rng.integers(0, len(ev), len(ev))
                        Bm[b] = [prr(yev[ii], -P[mth][ii]) for mth in main]
                    for k, mth in enumerate(main):
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=mth,
                                lo=np.percentile(Bm[:, k], 2.5),
                                hi=np.percentile(Bm[:, k], 97.5),
                            )
                        )
                    for x, ref in [
                        ("sae_top10", "fmt_ridge"),
                        ("saplma", "fmt_ridge"),
                        ("fmt_top10", "fmt_ridge"),
                        ("fmt_saplma", "fmt_ridge"),
                        ("sae_top10", "saplma"),
                        ("fmt_top10", "fmt_saplma"),
                    ]:
                        d = Bm[:, main.index(x)] - Bm[:, main.index(ref)]
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                dataset=ds,
                                setting=st,
                                method=f"diff_{x}_minus_{ref}",
                                lo=np.percentile(d, 2.5),
                                hi=np.percentile(d, 97.5),
                                mean=d.mean(),
                                p_le0=float((d <= 0).mean()),
                            )
                        )
                    log(
                        layer,
                        lab,
                        ds,
                        st,
                        f"rho(top10,len)={rho:.2f}",
                        {mth: round(prr(yev, -P[mth]), 3) for mth in main},
                    )
                pd.DataFrame(res).to_csv(os.path.join(a.out, "results3.csv"), index=False)
                pd.DataFrame(boots).to_csv(os.path.join(a.out, "boot3.csv"), index=False)
    log("ANALYSIS3 DONE")


def replication(a):
    """Experiment C replication: does the SAE top-10 signal transfer to NEW open-domain QA sets,
    and does it carry information beyond answer length / format?

    PRE-REGISTERED (written 2026-11-28 before any replication result was inspected)
      Eval sets   : NQ-Open, PopQA, WebQuestions (1000 each, seed 0), never in any ProbeDrift split.
      Model/feats : Llama-3.1-8B base, resid_post mean over answer tokens, LlamaScope l{L}r_8x SAE.
      Training    : PRIMARY = ProbeDrift trivia_qa|OOD_LEAVE_ONE_OUT|train pool (the recipe where top-10
                    beat format on TriviaQA). SECONDARY = sciq LOO pool, and all cached ProbeDrift rows.
      Layer       : PRIMARY 24; secondary 16.   Label: PRIMARY AlignScore; secondary exact-match.
      Methods     : len_tok, fmt_ridge (format-only), ridge, saplma (3 seeds averaged), sae_top10,
                    fmt_top10 (format + top-10 score), fixed5 (the 5 recurring L24 latents from follow-up 1,
                    signs re-estimated on train; L24 only).
      Hypotheses  : H1 sae_top10 > fmt_ridge ; H2 fmt_top10 > fmt_ridge ; H3 sae_top10 > saplma.
      Test        : paired bootstrap (2000) on each eval set; "holds" = 95% CI of the difference > 0.
      Decision    : the layer-24 edge counts as REPLICATED only if H2 holds on >= 2 of 3 datasets in the
                    primary cell (L24, AlignScore, TriviaQA-LOO pool). Everything else is exploratory.
    """
    import torch

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("unsloth/Meta-Llama-3.1-8B")
    shards, trows, tidx, TY, mem = read_cache(a.train_run)

    def feats(row):
        return format_features(row, len(tok.encode(row["pred"], add_special_tokens=False)))

    TF = np.array([feats(r) for r in trows], np.float32)
    pools = {
        "triviaLOO": np.array(sorted({tidx[i] for i in mem["trivia_qa|OOD_LEAVE_ONE_OUT|train"] if i in tidx})),
        "sciqLOO": np.array(sorted({tidx[i] for i in mem["sciq|OOD_LEAVE_ONE_OUT|train"] if i in tidx})),
        "all": np.arange(len(trows)),
    }
    pools = {name: pools[name] for name in a.pools.split(",")}
    erows = read_rows(Path(a.rep) / "rows.jsonl")
    ealign = {r["id"]: r["align"] for r in read_rows(Path(a.rep) / "align.jsonl")}
    EY = {
        "align": np.array([ealign.get(r["id"], np.nan) for r in erows], np.float32),
        "em": np.array([float(r["correct"]) for r in erows], np.float32),
    }
    EF = np.array([feats(r) for r in erows], np.float32)
    esrc = np.array([r["source"] for r in erows])
    log(f"train rows {len(trows)}, pools", {k: len(v) for k, v in pools.items()}, f"eval rows {len(erows)}")

    def fmt_fit(Ftr, ytr, Fev, xtr=None, xev=None):
        model, scale, _, test = stack_fit(Ftr, ytr, Fev, xtr, xev)
        return model.predict(scale.transform(test))

    FIXED5 = [10624, 29371, 22805, 15923, 310]
    res, boots, lat = [], [], {}
    rng = np.random.default_rng(0)
    DS = ["nq_open", "popqa", "web_questions"]
    for layer in [int(l) for l in a.layers.split(",")]:
        TX = activations(shards, layer, "mean")
        EX = np.load(os.path.join(a.rep, f"L{layer}_mean.npy")).astype(np.float32)
        sae = load_sae(layer, dev)
        TZ = encode(sae, TX, dev)
        EZ = encode(sae, EX, dev)
        del sae
        torch.cuda.empty_cache()
        log(f"layer {layer} encoded")
        for lab in ["align", "em"]:
            for pool, tr in pools.items():
                tr = tr[~np.isnan(TY[lab][tr])]
                ytr = TY[lab][tr]
                ntr = np.expm1(TF[tr, 0])
                sgn = np.sign(np.corrcoef(ntr, ytr)[0, 1]) or 1.0
                sc = StandardScaler().fit(TX[tr])
                Xtr = sc.transform(TX[tr])
                Xev = sc.transform(EX)
                Pall = {
                    "len_tok": sgn * np.expm1(EF[:, 0]),
                    "fmt_ridge": fmt_fit(TF[tr], ytr, EF),
                    "ridge": Ridge(alpha=100.0).fit(Xtr, ytr).predict(Xev),
                }
                Pall["saplma"] = np.mean(
                    [
                        MLPRegressor(
                            hidden_layer_sizes=(256, 128, 64), max_iter=200, early_stopping=True, random_state=s
                        )
                        .fit(Xtr, ytr)
                        .predict(Xev)
                        for s in range(3)
                    ],
                    0,
                )
                c = np.nan_to_num(corr_cols(TZ[tr], ytr))
                k10 = np.argsort(-np.abs(c))[:10]
                mu, sd = TZ[tr][:, k10].mean(0), TZ[tr][:, k10].std(0) + 1e-6
                t10 = lambda Z: (((Z[:, k10] - mu) / sd) * np.sign(c[k10])).sum(1)
                Pall["sae_top10"] = t10(EZ)
                Pall["fmt_top10"] = fmt_fit(TF[tr], ytr, EF, t10(TZ[tr])[:, None], Pall["sae_top10"][:, None])
                if layer == 24:
                    f5 = np.array(FIXED5)
                    m5, s5 = TZ[tr][:, f5].mean(0), TZ[tr][:, f5].std(0) + 1e-6
                    Pall["fixed5"] = (((EZ[:, f5] - m5) / s5) * np.sign(c[f5])).sum(1)
                lat[f"L{layer}|{lab}|{pool}"] = [[int(j), round(float(c[j]), 4)] for j in k10]
                meths = list(Pall)
                for ds in DS + ["pooled"]:
                    ev = np.where((esrc == ds) if ds != "pooled" else np.ones(len(esrc), bool))[0]
                    ev = ev[~np.isnan(EY[lab][ev])]
                    yev = EY[lab][ev]
                    for m in meths:
                        res.append(
                            dict(
                                layer=layer,
                                label=lab,
                                pool=pool,
                                dataset=ds,
                                method=m,
                                prr=prr(yev, -Pall[m][ev]),
                                n_train=len(tr),
                                n_eval=len(ev),
                                base=float(yev.mean()),
                            )
                        )
                    B = np.zeros((a.n_boot, len(meths)))
                    for b in range(a.n_boot):
                        ii = rng.integers(0, len(ev), len(ev))
                        B[b] = [prr(yev[ii], -Pall[m][ev][ii]) for m in meths]
                    for k, m in enumerate(meths):
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                pool=pool,
                                dataset=ds,
                                method=m,
                                lo=np.percentile(B[:, k], 2.5),
                                hi=np.percentile(B[:, k], 97.5),
                            )
                        )
                    for h, (x, ref) in {
                        "H1": ("sae_top10", "fmt_ridge"),
                        "H2": ("fmt_top10", "fmt_ridge"),
                        "H3": ("sae_top10", "saplma"),
                    }.items():
                        d = B[:, meths.index(x)] - B[:, meths.index(ref)]
                        boots.append(
                            dict(
                                layer=layer,
                                label=lab,
                                pool=pool,
                                dataset=ds,
                                method=h,
                                mean=d.mean(),
                                lo=np.percentile(d, 2.5),
                                hi=np.percentile(d, 97.5),
                                holds=bool(np.percentile(d, 2.5) > 0),
                            )
                        )
                    log(
                        layer,
                        lab,
                        pool,
                        ds,
                        {m: round(res[-len(meths) + k]["prr"], 3) for k, m in enumerate(meths)},
                    )
                pd.DataFrame(res).to_csv(os.path.join(a.out, "rep_results.csv"), index=False)
                pd.DataFrame(boots).to_csv(os.path.join(a.out, "rep_boot.csv"), index=False)
    json.dump(lat, open(os.path.join(a.out, "rep_latents.json"), "w"))
    log("REP ANALYSIS DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("initial", help="compare supervised and sparse probes")
    p.add_argument("--run", default="/content/llama_run")
    p.add_argument("--layers", default="16")
    p.add_argument("--features", default="mean,last")
    p.add_argument("--datasets", default="sciq,trivia_qa,qa")
    p.add_argument(
        "--settings",
        default="ID,OOD_LEAVE_ONE_OUT,OOD_ONE_DATASET_SAME_TASK,OOD_DIFF_TASK,OOD_ONE_DATASET_DIFF_TASK",
    )
    p.add_argument("--sae_release", default="llama_scope_lxr_8x")
    p.add_argument("--out", default=None)
    p.set_defaults(run_command=initial)

    p = commands.add_parser("bootstrap", help="bootstrap probe comparisons across seeds")
    p.add_argument("--run", required=True)
    p.add_argument("--layers", default="8,16,24")
    p.add_argument("--labels", default="align,em")
    p.add_argument("--datasets", default="sciq,trivia_qa,qa")
    p.add_argument(
        "--settings",
        default="ID,OOD_LEAVE_ONE_OUT,OOD_ONE_DATASET_SAME_TASK,OOD_DIFF_TASK,OOD_ONE_DATASET_DIFF_TASK",
    )
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--out", required=True)
    p.set_defaults(run_command=bootstrap)

    p = commands.add_parser("format", help="compare with answer-length and format baselines")
    p.add_argument("--run", required=True)
    p.add_argument("--layers", default="24,16")
    p.add_argument("--labels", default="align,em")
    p.add_argument("--datasets", default="sciq,trivia_qa,qa")
    p.add_argument(
        "--settings",
        default="ID,OOD_LEAVE_ONE_OUT,OOD_ONE_DATASET_SAME_TASK,OOD_DIFF_TASK,OOD_ONE_DATASET_DIFF_TASK",
    )
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--tokenizer", default="unsloth/Meta-Llama-3.1-8B")
    p.add_argument("--out", required=True)
    p.set_defaults(run_command=format_baselines)

    p = commands.add_parser("replication", help="evaluate probes on the three external datasets")
    p.add_argument("--train_run", default="/content/uq/llama_run")
    p.add_argument("--rep", default="/content/rep")
    p.add_argument("--layers", default="24,16")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out", default="/content/rep_res")
    p.add_argument("--pools", default="triviaLOO,sciqLOO,all", help="comma-separated source pools")
    p.set_defaults(run_command=replication)

    args = parser.parse_args()
    args.run_command(args)


if __name__ == "__main__":
    main()
