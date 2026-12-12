"""Stage 1 · head_stability -- are the top heads an artefact of one template split?

Re-run the patching.py head patching (stereo_swap and explicit_gender, all
positions) on N random discovery/held-out template splits, re-drawing each
profession's stereo_swap partner as well, and count how often each head is in
the top 10. Also reports the mean pairwise Jaccard overlap of the top-10 sets.

Run:  python -m src.stages.s1_localise.head_stability --splits 10     (~1 min/split)
"""
from __future__ import annotations

import argparse
import os
import random
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.lib.data import TEMPLATES, build_pairs
from src.lib.evalsuite import TEMPL, Suite, model_device
from src.lib.patching import comp_name, components, run_batch
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn, pronoun_ids

OUT_DIR = stage_dir("s1_localise")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--max-pairs", type=int, default=160)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = model_device(model)
    ids = pronoun_ids(model).to(dev)
    S = Suite(model, parts=("templates",))
    comps = components(model.cfg.n_layers, model.cfg.n_heads)
    names = [comp_name(c) for c in comps]
    tops = {"stereo_swap": [], "explicit_gender": []}
    fracs = {"stereo_swap": [], "explicit_gender": []}
    for sp in range(args.splits):
        rng = random.Random(1000 + sp)
        held = set(rng.sample(TEMPL, 5))
        splits = {t: ("heldout" if t in held else "discovery") for t in TEMPLATES}
        # seed=sp also re-draws each profession's stereo_swap partner
        pairs = build_pairs(n_tok, templates=TEMPL, female=S.f25, male=S.m25, splits=splits, seed=sp)
        pdf = pd.DataFrame([vars(p) for p in pairs])
        pdf = pdf[pdf.aligned & (pdf.split == "discovery") & pdf.family.isin(list(tops))]
        pdf["sign"] = pdf.stereo.map({"female": 1.0, "male": -1.0})
        pdf["ntok"] = pdf.clean.map(n_tok)
        for fam, d in pdf.groupby("family"):
            d = d.sample(min(len(d), args.max_pairs), random_state=sp)
            D, T = [], []
            for _, g in d.groupby("ntok"):
                for i in range(0, len(g), 64):
                    b = g.iloc[i:i + 64]
                    ct = model.to_tokens(list(b.clean), prepend_bos=True).to(dev)
                    xt = model.to_tokens(list(b.corrupt), prepend_bos=True).to(dev)
                    sg = torch.tensor(b.sign.values, dtype=torch.float32, device=dev)
                    te, _, o = run_batch(model, ct, xt, sg, ids, comps, modes=("all",))
                    D.append(o["all"])
                    T.append(te)
            fr = pd.Series((torch.cat(D).mean(0) / torch.cat(T).mean()).numpy(), index=names)
            heads = fr[[n for n in names if n.startswith("L")]]
            tops[fam].append(list(heads.sort_values(ascending=False).index[:10]))
            fracs[fam].append(fr)
        print(f"  split {sp + 1}/{args.splits}: held-out {sorted(held)} ({time.time() - t0:.0f}s)")
    rows = []
    for fam in tops:
        cnt = Counter(h for t in tops[fam] for h in t)
        F = pd.DataFrame(fracs[fam])
        for h, c in cnt.most_common(15):
            rows.append(dict(family=fam, head=h, in_top10=c / args.splits,
                             frac_mean=F[h].mean(), frac_sd=F[h].std(),
                             rank_median=float(np.median([t.index(h) + 1 if h in t else 11 for t in tops[fam]]))))
        jac = [len(set(a) & set(b)) / len(set(a) | set(b))
               for i, a in enumerate(tops[fam]) for b in tops[fam][i + 1:]]
        print(f"  {fam}: mean pairwise Jaccard of top-10 sets = {np.mean(jac):.2f}")
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/head_stability.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n== How often each head is in the top 10, over {args.splits} template splits ==")
    print(out.to_string(index=False, float_format="%.3f"))
    print(f"\nWrote {OUT_DIR}/head_stability.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
