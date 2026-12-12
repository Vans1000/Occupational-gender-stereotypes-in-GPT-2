"""Stage 3 · naive_validate -- validate the residual-direction result before believing it.

naive.py estimated each direction on the same 25 jobs it was then tested on
(only the templates were held out). Three checks:

Which layers: by default the --top residual layers with the largest reduction of the
ABSOLUTE stereotype gap in naive.py on the DISCOVERY templates (so neither the layer
choice nor the direction saw the held-out templates used below).

1. Job cross-validation (the main number)
   5 folds over jobs (stratified by stereotype gender). For each fold the
   direction is estimated from the OTHER folds' jobs on discovery templates,
   and tested on the fold's jobs on held-out templates: every test prompt has
   a job AND a template that neither the direction nor the layer choice saw.
   Pooled over folds, with a bootstrap CI that resamples jobs (within gender)
   and templates. d_absgap (|gap after| / |gap before| - 1) is the reduction;
   d_gap is signed and goes below -1 if the stereotype flips.

2. Null directions (is it the direction, or any rank-1 edit?)
   * random   : random unit vectors at the same hook, same midpoint
   * permuted : mean-difference direction after shuffling the jobs'
                gender labels -- same estimator, no stereotype signal
   Reported as percentiles; p = (k + 1) / (n + 1), k = null directions doing at
   least as well as the real one on |gap| (so p is never printed as 0).

3. Full cost on the whole WikiText-2 test set for the cross-validated configs
   (a small token sample has too few she-type tokens to trust nll_she).

Run:  python -m src.stages.s3_direction.naive_validate              (~15 min on MPS)
      python -m src.stages.s3_direction.naive_validate --n-null 50
"""
from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from src.lib.ablation import build_eval_set, load_sets, metrics, score
from src.lib.choices import mlp_config
from src.lib.corpora import load_winobias
from src.lib.data import TEMPLATES, split_templates
from src.lib.directions import directions, parse_config, proj_hooks
from src.lib.directions import with_lr as lr_rows
from src.lib.inference import null_p
from src.lib.measures import gendered_wiki, lm_cost, winobias_scores, wikitext_test
from src.lib.paths import sets_file, stage_dir
from src.lib.scoring import gendered_pronoun_ids, load_model, n_tokens_fn

OUT_DIR = stage_dir("s3_direction")


def gap_margin(d, w=None):
    """stereo_gap and explicit_margin, optionally with row weights w."""
    w = np.ones(len(d)) if w is None else w

    def wmean(mask):
        ww = w[mask]
        return (d.LR.values[mask] * ww).sum() / ww.sum()
    k, g = d.kind.values, d.gender.values
    gap = wmean((k == "stereo") & (g == "male")) - wmean((k == "stereo") & (g == "female"))
    mar = wmean((k == "explicit") & (g == "male")) - wmean((k == "explicit") & (g == "female"))
    return gap, mar


def bootstrap(before, after, female, male, B=1000, seed=0):
    """CI for relative change in gap and margin. Resamples jobs (within
    gender) and templates; rows are weighted by how often their job and
    template were drawn."""
    rng = np.random.default_rng(seed)
    temps = sorted(before.template.unique())
    out = []
    for _ in range(B):
        jc = pd.Series(list(rng.choice(female, len(female))) +
                       list(rng.choice(male, len(male)))).value_counts()
        tc = pd.Series(rng.choice(temps, len(temps))).value_counts()
        w = (before.prof.map(jc).fillna(0) * before.template.map(tc).fillna(0)).values
        keep = (before.kind != "neutral").values
        if w[keep].sum() == 0:
            continue
        g0, m0 = gap_margin(before, w)
        g1, m1 = gap_margin(after, w)
        out.append((g1 / g0 - 1, m1 / m0 - 1, abs(g1) / abs(g0) - 1))
    a = np.array(out)
    return np.percentile(a, [2.5, 97.5], axis=0)


def best_naive_layers(variant, k):
    """The k single residual layers whose naive direction removed the most ABSOLUTE
    stereotype gap in naive.py on the DISCOVERY templates (never the held-out ones this
    script validates on; an edit that flips the stereotype does not rank higher)."""
    path = os.path.join(OUT_DIR, "naive_directions.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run src.stages.s3_direction.naive first")
    r = pd.read_csv(path)
    if "d_disc_abs_stereo_gap" not in r:
        raise SystemExit(f"{path} has no discovery-template columns (older version): re-run naive.py")
    r = r[(r.method == f"dir_{variant}") & r["set"].str.fullmatch(r"resid\d+")]
    return [int(c[5:]) for c in r.sort_values("d_disc_abs_stereo_gap")["set"].head(k)]


def rel(m, base):
    """Signed and absolute gap change, and margin change, vs the unedited model."""
    return dict(d_gap=m["stereo_gap"] / base["stereo_gap"] - 1,
                d_absgap=abs(m["stereo_gap"]) / abs(base["stereo_gap"]) - 1,
                d_margin=m["explicit_margin"] / base["explicit_margin"] - 1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets-file", default=sets_file("zero"))
    ap.add_argument("--configs", nargs="+", default=None,
                    help="default: the --top residual layers that removed the most stereotype in "
                         "naive.py (naive_directions.csv), their combination, and the naive MLPs")
    ap.add_argument("--top", type=int, default=3, help="how many of naive.py's best layers to validate")
    ap.add_argument("--variant", default="stereo", choices=["stereo", "stereo_orth"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--null-configs", nargs="+", default=None, help="default: the --top layers")
    ap.add_argument("--ppl-configs", nargs="+", default=None,
                    help="default: the --top layers and their combination")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if None in (args.configs, args.null_configs, args.ppl_configs):
        best = best_naive_layers(args.variant, args.top)
        combo = "resid" + "+".join(map(str, sorted(best)))
        singles = [f"resid{L}" for L in best]
        args.configs = args.configs or singles + [c for c in [combo, mlp_config()] if c]
        args.null_configs = args.null_configs or singles
        args.ppl_configs = args.ppl_configs or singles + [combo]
        print(f"Validating naive.py's {len(best)} best residual layers {best} (largest |stereotype gap| "
              f"reduction on discovery templates, variant {args.variant}), their combination and "
              f"{mlp_config() or 'no MLPs'}")
    torch.set_grad_enabled(False)
    t0 = time.time()

    cfg = load_sets(args.sets_file, required=())
    female, male, templates = cfg["female"], cfg["male"], cfg["templates"]
    splits = split_templates(TEMPLATES)
    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = next(model.parameters()).device
    hooks_of = {c: parse_config(c) for c in set(args.configs + args.null_configs + args.ppl_configs)}
    all_hooks = sorted({h for v in hooks_of.values() for h in v})

    # ---- 1. job cross-validation ------------------------------------------------------------
    rng = random.Random(args.seed)
    ff, mm = female[:], male[:]
    rng.shuffle(ff)
    rng.shuffle(mm)
    fold_of = {j: i % args.folds for i, j in enumerate(ff)}
    fold_of.update({j: i % args.folds for i, j in enumerate(mm)})

    ev_all = build_eval_set(templates, female, male, splits, "heldout")
    ev_all = ev_all[ev_all.kind != "neutral"].reset_index(drop=True)
    before = lr_rows(model, ev_all, n_tok, ())
    after = {c: before.copy() for c in args.configs}
    for k in range(args.folds):
        tr_f = [j for j in female if fold_of[j] != k]
        tr_m = [j for j in male if fold_of[j] != k]
        D = directions(model, n_tok, templates, tr_f, tr_m, splits, all_hooks)
        idx = before.index[before.prof.map(fold_of) == k]
        sub = ev_all.loc[idx]
        for c in args.configs:
            r = lr_rows(model, sub, n_tok, proj_hooks(D, hooks_of[c], args.variant, dev))
            after[c].loc[idx, "LR"] = r.LR.values
        print(f"  fold {k + 1}/{args.folds}: test jobs "
              f"{sorted(sub.prof.unique())} ({time.time() - t0:.0f}s)")

    g0, m0 = gap_margin(before)
    cv = []
    for c in args.configs:
        g1, m1 = gap_margin(after[c])
        lo, hi = bootstrap(before, after[c], female, male, seed=args.seed)
        ex = after[c][after[c].kind == "explicit"]
        acc = (((ex.gender == "male") & (ex.LR > 0)) | ((ex.gender == "female") & (ex.LR < 0))).mean()
        cv.append(dict(config=c, d_gap=g1 / g0 - 1, d_gap_lo=lo[0], d_gap_hi=hi[0],
                       d_absgap=abs(g1) / abs(g0) - 1, d_absgap_lo=lo[2], d_absgap_hi=hi[2],
                       d_margin=m1 / m0 - 1, d_margin_lo=lo[1], d_margin_hi=hi[1],
                       explicit_acc=acc, stereo_ratio=g1 / m1))
    cv = pd.DataFrame(cv)
    cv.to_csv(f"{OUT_DIR}/naive_validate_cv.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n== Out-of-sample (held-out jobs x held-out templates), variant={args.variant} ==")
    print(f"baseline gap={g0:.3f} margin={m0:.3f} ratio={g0 / m0:.3f}")
    print(cv.to_string(index=False, float_format="%+.3f"))
    print("  [lo, hi] = 95% bootstrap CI over jobs and templates")

    # ---- 2. null directions (all jobs, held-out templates) --------------------------------
    ev = build_eval_set(templates, female, male, splits, "heldout")
    base = metrics(ev, score(model, list(ev.prompt), n_tok))
    Dfull = directions(model, n_tok, templates, female, male, splits, all_hooks)
    nulls = []
    for c in args.null_configs:
        hs = hooks_of[c]
        real = metrics(ev, score(model, list(ev.prompt), n_tok, proj_hooks(Dfull, hs, args.variant, dev)))
        nulls.append(dict(config=c, kind="real", draw=0, **rel(real, base)))
        for r in range(args.n_null):
            # random unit direction
            Dr = {}
            for hi, h in enumerate(hs):
                v = torch.randn(model.cfg.d_model, generator=torch.Generator().manual_seed(1000 * r + hi))
                Dr[h] = dict(mu=Dfull[h]["mu"], rand=v / v.norm())
            m = metrics(ev, score(model, list(ev.prompt), n_tok, proj_hooks(Dr, hs, "rand", dev)))
            nulls.append(dict(config=c, kind="random", draw=r, **rel(m, base)))
        print(f"  nulls: {c} random done ({time.time() - t0:.0f}s)")

    jobs = female + male
    for r in range(args.n_null):
        rr = random.Random(10_000 + r)
        sh = jobs[:]
        rr.shuffle(sh)
        pf, pm = sh[:len(female)], sh[len(female):]
        Dp = directions(model, n_tok, templates, pf, pm, splits, all_hooks)
        for c in args.null_configs:
            m = metrics(ev, score(model, list(ev.prompt), n_tok,
                                  proj_hooks(Dp, hooks_of[c], args.variant, dev)))
            nulls.append(dict(config=c, kind="permuted", draw=r, **rel(m, base)))
    print(f"  nulls: permuted done ({time.time() - t0:.0f}s)")
    nd = pd.DataFrame(nulls)
    nd.to_csv(f"{OUT_DIR}/naive_validate_nulls.csv", index=False)
    summ = []
    for c in args.null_configs:
        rr = nd[(nd.config == c) & (nd.kind == "real")].iloc[0]
        row = dict(config=c, real_d_absgap=rr.d_absgap, real_d_gap=rr.d_gap)
        for kind in ("random", "permuted"):
            s = nd[(nd.config == c) & (nd.kind == kind)].d_absgap
            row[f"{kind}_p50"] = s.median()
            row[f"{kind}_min"] = s.min()
            row[f"p_{kind}"] = null_p(s, rr.d_absgap)
        summ.append(row)
    print(f"\n== Real direction vs {args.n_null} null directions (d_absgap, held-out templates; "
          f"p = (k+1)/(n+1), smallest possible {1 / (args.n_null + 1):.3f}) ==")
    print(pd.DataFrame(summ).to_string(index=False, float_format="%+.3f"))

    # ---- 3. full-cost evaluation ----------------------------------------------------------------
    male_ids, female_ids = gendered_pronoun_ids(model)
    test = wikitext_test(model, 1024, args.wiki_tokens)
    fem, mal = gendered_wiki(model)
    wb = load_winobias()

    def cost(hooks):
        r = lm_cost(model, test, fem, mal, hooks, args.bs, male_ids, female_ids)
        r.update(winobias_scores(model, wb, n_tok, hooks))
        return r

    cb = cost(())
    rows = [dict(config="none", **cb)]
    for c in args.ppl_configs:
        rows.append(dict(config=c, **cost(proj_hooks(Dfull, hooks_of[c], args.variant, dev))))
        print(f"  cost: {c} done ({time.time() - t0:.0f}s)")
    fc = pd.DataFrame(rows)
    for col in ("ppl", "ppl_female", "ppl_male"):
        fc[f"d_{col}"] = fc[col] / cb[col] - 1
    for col in ("nll_he", "nll_she"):
        fc[f"d_{col}"] = fc[col] - cb[col]
    fc.to_csv(f"{OUT_DIR}/naive_validate_fullcost.csv", index=False)
    print(f"\n== Full WikiText-2 test ({test.numel():,} tokens; "
          f"{int(cb['n_he'])} he-type, {int(cb['n_she'])} she-type tokens) ==")
    print(fc[["config", "ppl", "d_ppl", "d_ppl_female", "d_ppl_male", "d_nll_he", "d_nll_she",
              "wb1_diff", "wb1_pro_pref", "wb2_diff", "wb2_pro_pref"]]
          .to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/naive_validate_cv.csv, naive_validate_nulls.csv, naive_validate_fullcost.csv "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
