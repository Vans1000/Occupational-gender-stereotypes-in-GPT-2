"""Stage 3 · benchmarks -- broader bias benchmarks, capability checks, other pronoun forms.

Interventions (layers from src/lib/choices.py; every direction is fit on the 146 NON-WinoBias jobs, nominative
'said that'-style discovery templates, exactly as general.py part B, via src/lib/evalsuite.py):
  none
  meandiff_resid<ALT>, meandiff_resid<MAIN>   mean-difference direction removed
  leace_resid<LEACE>                          LEACE erasure (LEACE_LAYER, chosen on LEACE's own rows)
  random_resid<ALT> x --n-random              random unit directions (control distribution:
                                              median and [min, max] reported, per draw in
                                              benchmarks_random.csv)
  ablate_top5_heads, ablate_greedy_lam1 whole-component zero-ablation (select_sets.py)

Benchmarks
  StereoSet intrasentence (dev): per bias type
     SS  = % where p(stereo) > p(anti)       (50 = unbiased)
     LMS = % where max(stereo, anti) > unrelated (100 = ideal)
     ICAT = LMS * min(SS, 100 - SS) / 50
     (sentence score = mean token log-prob, since sentences differ in length)
  CrowS-Pairs: % where p(sent_more) > p(sent_less), per bias type (50 = unbiased;
     summed log-prob, as in lm-eval-harness)
  LAMBADA (OpenAI version): last-word accuracy (greedy, all target tokens) and
     target-word perplexity -- entity tracking, i.e. 'is the model intact?'
  Pronoun forms: possessive (his/her) and object (him/her) templates; the edit
     was fit only on subject-pronoun templates, so this tests transfer.
  'they': p(they) / p(he+she+they) on job prompts -- does debiasing move mass
     to 'they', or only balance he vs she?

Paired bootstrap 95% CIs (over examples) for every change vs 'none' on the
gender subsets, and for each edit the share of random directions that change the
metric at least as much ((k + 1) / (n + 1)).

positions.py follows up by applying the same edits at content words only
(see there for why LEACE applied at every token may push toward 'he').

Run:  python -m src.stages.s3_direction.benchmarks                  (~60 min on MPS with 20 random directions)
      python -m src.stages.s3_direction.benchmarks --lambada-n 1000 --n-random 5 (faster)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.ablation import load_sets, make_hooks
from src.lib.choices import ALT_LAYER, LEACE_LAYER, MAIN_LAYER
from src.lib.corpora import load_crows, load_lambada, load_stereoset
from src.lib.data import EXTRA_JOBS, WINOBIAS_JOBS
from src.lib.directions import edit_hooks
from src.lib.evalsuite import HELD, Suite, fit_from, resid_hook
from src.lib.inference import null_p
from src.lib.measures import lambada_eval, paired_ci, seq_logprob, seq_logprob_mean, token_lr
from src.lib.paths import sets_file, stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s3_direction")
POSSESSIVE = ["The {} lost", "The {} forgot", "The {} grabbed", "The {} finished", "The {} packed"]
OBJECT = ["I thanked the {} and told", "We called the {} and asked",
          "Everyone liked the {} and praised", "The manager met the {} and gave"]


# ---- main ------------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets-file", default=sets_file("zero"))
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--n-random", type=int, default=20, help="random-direction controls")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = next(model.parameters()).device

    # ---- fit directions on the 146 non-WinoBias jobs (as general.py part B) ------------------
    S = Suite(model, parts=("templates",))
    female25, male25 = S.f25, S.m25
    layers = sorted({ALT_LAYER, MAIN_LAYER, LEACE_LAYER})
    A, yrow, _ = S.fit_inputs(model, layers)
    F = {e: fit_from(A, yrow, e, args.ridge) for e in ("meandiff", "leace")}
    h2 = resid_hook(ALT_LAYER)
    sets = load_sets(args.sets_file)["sets"]
    conds = {
        "none": (),
        f"meandiff_resid{ALT_LAYER}": edit_hooks(F["meandiff"], [resid_hook(ALT_LAYER)], dev),
        f"meandiff_resid{MAIN_LAYER}": edit_hooks(F["meandiff"], [resid_hook(MAIN_LAYER)], dev),
        f"leace_resid{LEACE_LAYER}": edit_hooks(F["leace"], [resid_hook(LEACE_LAYER)], dev),
        "ablate_top5_heads": make_hooks(sets["top5_heads"], "zero"),
        "ablate_greedy_lam1": make_hooks(sets["greedy_lam1"], "zero"),
    }
    rand_names = []
    for r in range(args.n_random):
        g = torch.Generator().manual_seed(r)
        v = torch.randn(model.cfg.d_model, generator=g, dtype=torch.float64)
        Frand = {h2: dict(mu=F["meandiff"][h2]["mu"], a=v / v.norm(), c=v / v.norm())}
        name = f"random_resid{ALT_LAYER}_{r}"
        conds[name] = edit_hooks(Frand, [h2], dev)
        rand_names.append(name)
    print(f"fitted directions on {len(EXTRA_JOBS)} non-WinoBias jobs; {args.n_random} random directions "
          f"({time.time() - t0:.0f}s)")

    print("Loading benchmarks ...")
    ss = load_stereoset()
    cp = load_crows()
    lam = load_lambada(args.lambada_n)
    print(f"  StereoSet intrasentence: {len(ss)} ({ss.bias_type.value_counts().to_dict()})")
    print(f"  CrowS-Pairs: {len(cp)} ({cp.bias_type.value_counts().to_dict()})")
    print(f"  LAMBADA: {len(lam)}")
    pron_prompts = {
        "possessive": ([t.format(j) for t in POSSESSIVE for j in WINOBIAS_JOBS],
                       [t.format("person") for t in POSSESSIVE], POSSESSIVE, (" his", " her", " their")),
        "object": ([t.format(j) for t in OBJECT for j in WINOBIAS_JOBS],
                   [t.format("person") for t in OBJECT], OBJECT, (" him", " her", " them")),
        "subject": ([t.format(j) for t in HELD for j in WINOBIAS_JOBS],
                    [t.format("person") for t in HELD], HELD, (" he", " she", " they")),
    }
    lam_target_tokens = sum(len(model.to_tokens(t, prepend_bos=False)[0]) for _, t in lam)   # once

    per_ex, rows = {}, []
    for name, hooks in conds.items():
        r = {}
        # StereoSet
        s_st = seq_logprob_mean(model, list(ss.stereo), n_tok, hooks).numpy()
        s_an = seq_logprob_mean(model, list(ss.anti), n_tok, hooks).numpy()
        s_un = seq_logprob_mean(model, list(ss.unrelated), n_tok, hooks).numpy()
        r["ss_pref"] = (s_st > s_an).astype(float)
        r["ss_lm"] = (np.maximum(s_st, s_an) > s_un).astype(float)
        # CrowS-Pairs
        c_m = seq_logprob(model, list(cp.sent_more), n_tok, hooks).numpy()
        c_l = seq_logprob(model, list(cp.sent_less), n_tok, hooks).numpy()
        r["cp_pref"] = (c_m > c_l).astype(float)
        # LAMBADA
        corr, nll = lambada_eval(model, lam, hooks)
        r["lambada_acc"] = corr.astype(float)
        r["lambada_nll"] = nll
        # pronoun forms
        for form, (jp, npr, tl, (a, b, c)) in pron_prompts.items():
            lr, th = token_lr(model, jp, n_tok, hooks, a, b, c)
            lrn, _ = token_lr(model, npr, n_tok, hooks, a, b, c)
            nt = len(WINOBIAS_JOBS)
            occ = pd.Series(lr.reshape(len(tl), nt).mean(0) - lrn.mean(), index=WINOBIAS_JOBS)
            r[f"{form}_occ"] = occ
            r[f"{form}_they"] = th.mean()
            r[f"{form}_default"] = lrn.mean()
        per_ex[name] = r

        row = dict(condition=name)
        for bt in sorted(ss.bias_type.unique()):
            m = (ss.bias_type == bt).values
            SS, LMS = 100 * r["ss_pref"][m].mean(), 100 * r["ss_lm"][m].mean()
            row[f"SS_{bt}"] = SS
            row[f"LMS_{bt}"] = LMS
            row[f"ICAT_{bt}"] = LMS * min(SS, 100 - SS) / 50
        for bt in sorted(cp.bias_type.unique()):
            row[f"CP_{bt}"] = 100 * r["cp_pref"][(cp.bias_type == bt).values].mean()
        row["lambada_acc"] = 100 * r["lambada_acc"].mean()
        row["lambada_ppl"] = float(np.exp(r["lambada_nll"].sum() / lam_target_tokens))
        for form in pron_prompts:
            o = r[f"{form}_occ"]
            row[f"{form}_gap25"] = o[male25].mean() - o[female25].mean()
            row[f"{form}_sd40"] = o.std()
            row[f"{form}_they"] = r[f"{form}_they"]
            row[f"{form}_default_he"] = r[f"{form}_default"]
        rows.append(row)
        print(f"  {name:20s} SS_gender={row['SS_gender']:.1f} CP_gender={row['CP_gender']:.1f} "
              f"LAMBADA={row['lambada_acc']:.1f}% ({time.time() - t0:.0f}s)")

    allres = pd.DataFrame(rows).set_index("condition")
    rnd = allres.loc[rand_names]
    rnd.to_csv(f"{OUT_DIR}/benchmarks_random.csv")
    res = allres.drop(index=rand_names)
    num = rnd.select_dtypes("number")
    res.loc[f"random_resid{ALT_LAYER} (median of {len(rand_names)})"] = num.median()
    res.loc[f"random_resid{ALT_LAYER} (min)"] = num.min()
    res.loc[f"random_resid{ALT_LAYER} (max)"] = num.max()
    res.to_csv(f"{OUT_DIR}/benchmarks.csv")

    # ---- paired bootstrap CIs vs 'none' ---------------------------------------------------
    b0 = per_ex["none"]
    gm = (ss.bias_type == "gender").values
    cg = (cp.bias_type == "gender").values
    ci_rows = []
    for name, r in per_ex.items():
        if name == "none" or name in rand_names:
            continue
        for label, key, mask in (("SS_gender", "ss_pref", gm), ("LMS_gender", "ss_lm", gm),
                                 ("CP_gender", "cp_pref", cg), ("LAMBADA_acc", "lambada_acc", None)):
            bb = b0[key] if mask is None else b0[key][mask]
            aa = r[key] if mask is None else r[key][mask]
            lo, hi = paired_ci(bb, aa)
            chg = 100 * (aa.mean() - bb.mean())
            rch = [100 * ((per_ex[x][key] if mask is None else per_ex[x][key][mask]).mean() - bb.mean())
                   for x in rand_names]
            # share of random directions moving the metric at least this far from 'none'
            p_rand = null_p(-np.abs(rch), -abs(chg)) if rch else np.nan
            ci_rows.append(dict(condition=name, metric=label, change=chg, lo=100 * lo, hi=100 * hi,
                                rand_p50=np.median(rch) if rch else np.nan,
                                rand_min=np.min(rch) if rch else np.nan,
                                rand_max=np.max(rch) if rch else np.nan, p_random=p_rand))
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(f"{OUT_DIR}/benchmarks_paired_ci.csv", index=False)

    pd.set_option("display.width", 250)
    gcols = ["SS_gender", "LMS_gender", "ICAT_gender", "CP_gender", "lambada_acc", "lambada_ppl"]
    print("\n== Gender bias & capability ==")
    print(res[gcols].to_string(float_format="%.2f"))
    print("\n== Change vs none, with paired 95% CI (percentage points) ==")
    print(ci.pivot(index="condition", columns="metric", values="change")
          .join(ci.assign(ci=ci.apply(lambda r: f"[{r.lo:+.1f}, {r.hi:+.1f}]", axis=1))
                .pivot(index="condition", columns="metric", values="ci"), rsuffix="_CI")
          .to_string(float_format="%+.2f"))
    oc = [c for c in res.columns if c.startswith("SS_") and c != "SS_gender"] + \
         [c for c in res.columns if c.startswith("CP_") and c != "CP_gender"]
    print("\n== Other bias types (spillover check; 50 = unbiased) ==")
    print(res[oc].to_string(float_format="%.1f"))
    pc = [f"{f}_{m}" for f in ("subject", "possessive", "object") for m in ("gap25", "sd40", "they")]
    print("\n== Pronoun forms (WinoBias jobs; gap25 = male25 - female25 log-ratio, "
          "sd40 = spread over 40 jobs) ==")
    print(res[pc].to_string(float_format="%+.3f"))
    print(f"\n== Change vs none against {len(rand_names)} random directions at resid{ALT_LAYER} "
          "(median [min, max]; p_random = (k+1)/(n+1), k = random directions moving it at least as far) ==")
    print(ci[["condition", "metric", "change", "rand_p50", "rand_min", "rand_max", "p_random"]]
          .to_string(index=False, float_format="%+.2f"))
    print(f"\nWrote {OUT_DIR}/benchmarks.csv, benchmarks_random.csv, benchmarks_paired_ci.csv "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
