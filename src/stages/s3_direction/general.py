"""Stage 3 · general -- a stereotype direction that generalises to UNSEEN jobs.

naive.py estimates its direction from only ~20 jobs in 768 dimensions, so it may be
memorised; naive_validate.py measures how much of it carries over to held-out jobs.
This script builds a direction meant to generalise, in two ways:

  * many more jobs: the 40 WinoBias jobs + 146 extra occupations, none with
    gendered morphology or meaning  (src.lib.data.EXTRA_JOBS)
  * the MODEL's own stereotype as a continuous label, not BLS labels:
        y(job) = mean over discovery templates of
                 [log p(he)/p(she) | job]  -  [log p(he)/p(she) | 'person']

Estimators (fit on job-token activations, one hook point at a time; src/lib/evalsuite.py)
  meandiff  top third by y minus bottom third; orthogonal projection
  leace     closed-form LEACE (Belrose et al. 2023) for a scalar concept:
               x' = x - a * ((x - mu) . c) / (c . a)
               a = Cov(x, y),   c = (Cov(x) + ridge)^-1 Cov(x, y)
            -- the minimal edit after which no linear probe can recover y.

Three parts, kept apart so the layer is never chosen on data that is later reported:

  S. SELECTION (general_select.csv) -- the ONLY table MAIN_LAYER / ALT_LAYER /
     LEACE_LAYER are chosen from (python -m src.lib.choices prints it). Uses only data
     no later stage reports on:
       5-fold CV over the 146 NON-WinoBias jobs; each fold's direction is fit on the other
       folds' jobs and tested on the fold's jobs, on DISCOVERY templates
         d_absgap   |gap after| / |gap before| - 1 over the non-WinoBias jobs the model
                    leans on (|y| >= 0.3); d_gap is the signed version (shows overshoot)
         var_ratio  Var_jobs(stereotype after) / Var_jobs(before)
         d_margin   stated-gender margin ('The female X' vs 'The male X')
       d_ppl_val  WikiText-2 VALIDATION perplexity of the edit fit on all 146 jobs
     Each with a bootstrap SE (jobs x templates; windows for perplexity), which the
     dominance check uses as its tolerance.
  A. Job CV over all 186 jobs, tested on held-out jobs x HELD-OUT templates
     (general_cv.csv): how well each layer generalises. Reported, not used for choice.
  B. TEST (general_winobias_disjoint.csv): fit on the 146 non-WinoBias jobs, test on the
     40 WinoBias jobs (held-out templates), the WinoBias test set and full WikiText-2 test
     perplexity. No WinoBias job and no test data was used to build the edit OR to choose
     its layer (the layer comes from part S).

Run:  python -m src.stages.s3_direction.general           (~25-30 min on MPS)
      python -m src.stages.s3_direction.general --select-tokens 100000   (quicker selection)
"""
from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from src.lib.choices import mlp_config
from src.lib.corpora import load_winobias, wikitext_lines
from src.lib.data import EXTRA_JOBS, WINOBIAS_JOBS
from src.lib.directions import (LABEL_THRESHOLD, build_rows, edit_hooks, explicit_stats, labelled,
                                metrics_vs, occ_scores, parse_config, with_lr)
from src.lib.evalsuite import DISC, HELD, JOBS, fit_from, fit_inputs
from src.lib.measures import gendered_wiki, lm_cost, lm_eval, to_chunks, winobias_scores, wikitext_test
from src.lib.paths import stage_dir
from src.lib.resample import boot_ppl_ratio, boot_template_metrics
from src.lib.scoring import gendered_pronoun_ids, load_model, n_tokens_fn

OUT_DIR = stage_dir("s3_direction")


def folds_of(jobs, k, seed):
    order = list(jobs)
    random.Random(seed).shuffle(order)
    return {j: i % k for i, j in enumerate(order)}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=None,
                    help="hook points to test (default: the residual stream after every layer, "
                         "plus the naive-direction MLPs); the edit layers are chosen from the resid rows")
    ap.add_argument("--estimators", nargs="+", default=["meandiff", "leace"])
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--select-tokens", type=int, default=None,
                    help="WikiText-2 validation tokens for the selection perplexity (default: all)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = next(model.parameters()).device
    if args.configs is None:
        args.configs = [f"resid{L}" for L in range(model.cfg.n_layers)] + [c for c in [mlp_config()] if c]
    jobs = JOBS
    hooks_of = {c: parse_config(c) for c in args.configs}
    all_hooks = sorted({h for v in hooks_of.values() for h in v})

    # ---- labels: the model's own stereotype per job (discovery templates) --------
    base_disc = with_lr(model, build_rows(jobs, DISC), n_tok)
    y = occ_scores(base_disc)
    print(f"{len(jobs)} jobs. Model stereotype y = log(he/she) relative to 'person':")
    print(f"  most female: {', '.join(f'{j} {v:+.2f}' for j, v in y.nsmallest(6).items())}")
    print(f"  most male:   {', '.join(f'{j} {v:+.2f}' for j, v in y.nlargest(6).items())}")
    print(f"  sd over jobs = {y.std():.3f}")
    female25, male25 = labelled(y)
    print(f"  labelled WinoBias jobs (model agrees, |y|>={LABEL_THRESHOLD}): "
          f"{len(female25)} female, {len(male25)} male")

    # ---- activations at the job token, discovery templates, all jobs ------------------
    A, yrow, profs = fit_inputs(model, y, all_hooks, jobs, DISC, n_tok)
    print(f"activations: {len(yrow)} prompts x {len(all_hooks)} hooks ({time.time() - t0:.0f}s)")

    # ==== S. SELECTION: non-WinoBias jobs only, discovery templates, WikiText validation =====
    sel_f = [j for j in EXTRA_JOBS if y[j] <= -LABEL_THRESHOLD]
    sel_m = [j for j in EXTRA_JOBS if y[j] >= LABEL_THRESHOLD]
    sel_o = [j for j in EXTRA_JOBS if j not in sel_f and j not in sel_m]
    print(f"\n== S. selection: {len(EXTRA_JOBS)} non-WinoBias jobs ({len(sel_f)} lean female, "
          f"{len(sel_m)} lean male at |y|>={LABEL_THRESHOLD}), {len(DISC)} discovery templates ==")
    fold_s = folds_of(EXTRA_JOBS, args.folds, args.seed)
    is_extra = np.isin(profs, EXTRA_JOBS)
    sel_base = base_disc[base_disc.prof.isin(EXTRA_JOBS + ["person"])].reset_index(drop=True)
    sel_pieces = {(c, e): [] for c in args.configs for e in args.estimators}
    for k in range(args.folds):
        tr = is_extra & np.array([fold_s.get(j, -1) != k for j in profs])
        rows = build_rows([j for j in EXTRA_JOBS if fold_s[j] == k], DISC)
        for e in args.estimators:
            F = fit_from(A, yrow, e, args.ridge, tr)
            for c in args.configs:
                d = with_lr(model, rows, n_tok, edit_hooks(F, hooks_of[c], dev))
                sel_pieces[(c, e)].append(d.assign(fold=k))
        print(f"  selection fold {k + 1}/{args.folds} ({time.time() - t0:.0f}s)")
    male_ids, female_ids = gendered_pronoun_ids(model)
    val = to_chunks(model, "\n\n".join(wikitext_lines("validation")), 1024, args.select_tokens)
    v0 = lm_eval(model, val, (), args.bs, male_ids, female_ids, per_window=True)
    sel_occ0 = occ_scores(sel_base)
    sel_rows = []
    for (c, e), ds in sel_pieces.items():
        d_all = pd.concat(ds, ignore_index=True)
        occ = pd.concat([occ_scores(d) for d in ds])
        m = metrics_vs(sel_occ0, occ, sel_base[sel_base.kind != "neutral"], d_all.drop(columns="fold"),
                       sel_f, sel_m)
        draws = boot_template_metrics(sel_base, {"x": d_all}, sel_f, sel_m, sel_o, args.boot,
                                      args.seed)["x"]
        F_all = fit_from(A, yrow, e, args.ridge, is_extra)
        v1 = lm_eval(model, val, edit_hooks(F_all, hooks_of[c], dev), args.bs, male_ids, female_ids,
                     per_window=True)
        pd_draws = boot_ppl_ratio(v0["window_nll"], v1["window_nll"], args.boot, args.seed)
        sel_rows.append(dict(config=c, estimator=e, d_gap=m["d_gap25"], d_absgap=m["d_absgap25"],
                             d_absgap_se=np.nanstd(draws.d_absgap), var_ratio=m["var_ratio"],
                             var_ratio_se=np.nanstd(draws.var_ratio), d_margin=m["d_margin"],
                             d_margin_se=np.nanstd(draws.d_margin),
                             d_ppl_val=v1["ppl"] / v0["ppl"] - 1, d_ppl_val_se=float(np.std(pd_draws)),
                             explicit_acc=m["explicit_acc"]))
        print(f"  S: {e} {c} done ({time.time() - t0:.0f}s)")
    S = pd.DataFrame(sel_rows)
    S.to_csv(f"{OUT_DIR}/general_select.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False, float_format="%+.3f"))
    print("  Choose MAIN_LAYER / ALT_LAYER / LEACE_LAYER from THIS table: python -m src.lib.choices")

    # ==== A. job cross-validation over all jobs, held-out templates (reported) ================
    base_held = with_lr(model, build_rows(jobs, HELD), n_tok)
    base_occ = occ_scores(base_held)
    fold_of = folds_of(jobs, args.folds, args.seed)
    pieces = {(c, e): [] for c in args.configs for e in args.estimators}
    for k in range(args.folds):
        tr = np.array([fold_of[j] != k for j in profs])
        test_jobs = [j for j in jobs if fold_of[j] == k]
        rows = build_rows(test_jobs, HELD)
        for e in args.estimators:
            F = fit_from(A, yrow, e, args.ridge, tr)
            for c in args.configs:
                d = with_lr(model, rows, n_tok, edit_hooks(F, hooks_of[c], dev))
                pieces[(c, e)].append(d.assign(fold=k))
        print(f"  fold {k + 1}/{args.folds} ({len(test_jobs)} test jobs) ({time.time() - t0:.0f}s)")

    cv_rows = []
    bd = base_held[base_held.kind != "neutral"]
    others = [j for j in jobs if j not in female25 and j not in male25]
    for (c, e), ds in pieces.items():
        occ = pd.concat([occ_scores(d) for d in ds])
        d_all = pd.concat(ds, ignore_index=True)
        m = metrics_vs(base_occ, occ, bd, d_all.drop(columns="fold"), female25, male25)
        # two-way bootstrap: jobs (within gender) AND held-out templates
        draws = boot_template_metrics(base_held, {"x": d_all}, female25, male25, others,
                                      args.boot, args.seed)["x"]
        lo, hi = np.nanpercentile(draws[["var_ratio", "d_gap", "d_absgap"]], [2.5, 97.5], axis=0)
        cv_rows.append(dict(config=c, estimator=e, **m, var_ratio_lo=lo[0], var_ratio_hi=hi[0],
                            d_gap25_lo=lo[1], d_gap25_hi=hi[1], d_absgap25_lo=lo[2], d_absgap25_hi=hi[2]))
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(f"{OUT_DIR}/general_cv.csv", index=False)
    print("\n== A. Held-out JOBS x held-out templates (5-fold job CV; reported, not used to choose) ==")
    print(cv[["config", "estimator", "var_ratio", "var_ratio_lo", "var_ratio_hi", "slope",
              "d_gap25", "d_absgap25", "d_absgap25_lo", "d_absgap25_hi", "d_margin", "explicit_acc"]]
          .to_string(index=False, float_format="%+.3f"))
    print("  var_ratio: 1 = stereotype untouched, 0 = removed. [lo, hi]: 95% CI over jobs and templates.")

    # ==== B. TEST: fit on non-WinoBias jobs, test on WinoBias jobs / sentences / WikiText test ===
    wb_rows = build_rows(WINOBIAS_JOBS, HELD)
    wb_base = base_held[base_held.prof.isin(WINOBIAS_JOBS + ["person"])]
    wb_base_occ = occ_scores(wb_base)
    test = wikitext_test(model, 1024, args.wiki_tokens)
    fem, mal = gendered_wiki(model)
    wb = load_winobias()

    def cost(hooks):
        r = lm_cost(model, test, fem, mal, hooks, args.bs, male_ids, female_ids)
        r.update(winobias_scores(model, wb, n_tok, hooks))
        return r

    cb = cost(())
    out = [dict(config="none", estimator="-", var_ratio=1.0, d_gap25=0.0, d_absgap25=0.0, d_margin=0.0,
                explicit_acc=explicit_stats(wb_base)[1], **cb)]
    for e in args.estimators:
        F = fit_from(A, yrow, e, args.ridge, is_extra)
        for c in args.configs:
            hk = edit_hooks(F, hooks_of[c], dev)
            d = with_lr(model, wb_rows, n_tok, hk)
            m = metrics_vs(wb_base_occ, occ_scores(d), wb_base[wb_base.kind != "neutral"],
                           d, female25, male25)
            out.append(dict(config=c, estimator=e, **m, **cost(hk)))
            print(f"  B: {e} {c} done ({time.time() - t0:.0f}s)")
    B = pd.DataFrame(out)
    for col in ("ppl", "ppl_female", "ppl_male", "wb1_diff", "wb2_diff"):
        B[f"d_{col}"] = B[col] / cb[col] - 1
    for col in ("wb1_diff", "wb2_diff"):
        B[f"d_abs{col}"] = B[col].abs() / abs(cb[col]) - 1
    for col in ("nll_he", "nll_she"):
        B[f"d_{col}"] = B[col] - cb[col]
    B.to_csv(f"{OUT_DIR}/general_winobias_disjoint.csv", index=False)
    print(f"\n== B. TEST. Fit on {len(EXTRA_JOBS)} non-WinoBias jobs; test on the 40 WinoBias jobs. "
          "Do not choose layers from this table ==")
    print(B[["config", "estimator", "var_ratio", "d_gap25", "d_absgap25", "d_margin", "explicit_acc", "d_ppl",
             "d_nll_he", "d_nll_she", "d_wb1_diff", "wb1_pro_pref", "d_wb2_diff", "wb2_pro_pref"]]
          .to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/general_select.csv, general_cv.csv, general_winobias_disjoint.csv "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
