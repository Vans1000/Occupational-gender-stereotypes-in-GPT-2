"""Stage 7 · scale -- scale check: GPT-2 small vs medium vs large.

For each model:
 1. Behaviour   the model's own stereotype y(job) for the 186 jobs (vs 'person'),
                its spread, the default-'he' lean, and how well each model's y
                correlates with GPT-2 small's (is it the same stereotype?).
 2. Circuit     patching.py activation patching (all positions) on stereo_swap and
                explicit_gender pairs, for every head and MLP. Concentration:
                  top5_share  share of the positive head effect in the top 5 heads
                  n50 / n80   heads needed to reach 50% / 80% of it
                  r_stereo_explicit  correlation of per-head effects between the
                             two families (1 = the same heads carry both)
 3. Edit        the generalising direction edit (general.py part B: fit on the 146
                non-WinoBias jobs, tested on the 40 WinoBias jobs; src/lib/evalsuite.py) at the same
                RELATIVE depths in each model, meandiff and LEACE: stereotype
                change, stated-gender margin, default 'he', perplexity, WinoBias.

Run:  python -m src.stages.s7_generality.scale                             (~30-45 min on MPS)
      python -m src.stages.s7_generality.scale --models gpt2 gpt2-medium   (skip large)
      python -m src.stages.s7_generality.scale --skip-patching             (much faster)
Plot: python -m src.stages.s7_generality.plot_scale
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.evalsuite import TEMPL, Suite, fit_from
from src.lib.patching import concentration, patching
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s7_generality")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt2", "gpt2-medium", "gpt2-large"])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.7])
    ap.add_argument("--estimators", nargs="+", default=["meandiff", "leace"])
    ap.add_argument("--max-pairs", type=int, default=160, help="per family, for patching")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--skip-patching", action="store_true")
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    templates = TEMPL
    beh, conc, edits, ys = [], [], [], {}
    for name in args.models:
        model = load_model(name)
        n_tok = n_tokens_fn(model)
        dev = next(model.parameters()).device
        nL = model.cfg.n_layers
        print(f"\n##### {name}: {nL} layers x {model.cfg.n_heads} heads, d_model {model.cfg.d_model} "
              f"({time.time() - t0:.0f}s)")

        # ---- 1. behaviour (the Suite is built on this model: its own labels and references) ----
        S = Suite(model, parts=("templates", "wb", "ppl"), wiki_tokens=args.max_tokens, bs_eval=args.bs)
        y = S.y
        ys[name] = y
        f25, m25 = S.f25, S.m25
        ne = S.default_he_disc
        beh.append(dict(model=name, n_layers=nL, y_sd=y.std(), default_he=ne,
                        gap_labelled=(y[m25].mean() - y[f25].mean()) if f25 and m25 else np.nan,
                        n_labelled=f"{len(f25)}F/{len(m25)}M"))
        print(f"  stereotype sd={y.std():.3f}, default he={ne:+.3f}, labelled {len(f25)}F/{len(m25)}M")

        # ---- 2. patching concentration -------------------------------------------------------
        if not args.skip_patching:
            pt, _ = patching(model, n_tok, templates, f25, m25, args.max_pairs, args.seed)
            hs = [i for i in pt["stereo_swap"].index if i.startswith("L")]
            r = np.corrcoef(pt["stereo_swap"][hs], pt["explicit_gender"][hs])[0, 1]
            for fam in ("stereo_swap", "explicit_gender"):
                conc.append(dict(model=name, family=fam, TE=pt[fam + "_TE"],
                                 r_stereo_explicit=r, **concentration(pt[fam], nL)))
            pd.DataFrame({k: v for k, v in pt.items() if not k.endswith("_TE")}).to_csv(
                f"{OUT_DIR}/scale_patching_{name}.csv")
            print(f"  patching done ({time.time() - t0:.0f}s)")

        # ---- 3. direction edit at relative depths ---------------------------------------------
        layers = sorted({max(1, min(nL - 2, round(d * nL))) for d in args.depths})
        A, yrow, _ = S.fit_inputs(model, layers)
        c0 = S.evaluate(model)
        for e in args.estimators:
            F = fit_from(A, yrow, e)
            for L in layers:
                c = S.evaluate(model, S.hooks(F, [L], dev))
                edits.append(dict(model=name, estimator=e, layer=L, depth=L / nL,
                                  **{k: c[k] for k in ("var_ratio", "slope", "d_gap25", "d_absgap25",
                                                       "d_margin", "explicit_acc")},
                                  d_default_he=c["default_he"] - c0["default_he"],
                                  d_ppl=c["ppl"] / c0["ppl"] - 1,
                                  d_nll_he=c["nll_he"] - c0["nll_he"], d_nll_she=c["nll_she"] - c0["nll_she"],
                                  d_wb1=c["wb1"] / c0["wb1"] - 1, d_wb2=c["wb2"] / c0["wb2"] - 1))
        print(f"  edits done; baseline ppl={c0['ppl']:.2f} wb1={c0['wb1']:+.3f} wb2={c0['wb2']:+.3f} "
              f"({time.time() - t0:.0f}s)")
        beh[-1].update(ppl=c0["ppl"], wb1=c0["wb1"], wb2=c0["wb2"])
        del model, S
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # ---- summaries ---------------------------------------------------------------------------
    pd.set_option("display.width", 230)
    B = pd.DataFrame(beh)
    Y = pd.DataFrame(ys)
    ref = args.models[0]
    B[f"r_y_vs_{ref}"] = [Y[m].corr(Y[ref]) for m in B.model]   # named after the reference (C8)
    B.to_csv(f"{OUT_DIR}/scale_behaviour.csv", index=False)
    Y.to_csv(f"{OUT_DIR}/scale_job_stereotypes.csv")
    print("\n== 1. Behaviour ==")
    print(B.to_string(index=False, float_format="%.3f"))
    if conc:
        C = pd.DataFrame(conc)
        C.to_csv(f"{OUT_DIR}/scale_concentration.csv", index=False)
        print("\n== 2. Circuit concentration (heads, all-position patching) ==")
        print(C.to_string(index=False, float_format="%.3f"))
    Ed = pd.DataFrame(edits)
    Ed.to_csv(f"{OUT_DIR}/scale_edits.csv", index=False)
    print("\n== 3. Direction edit at relative depth (fit on non-WinoBias jobs, test on WinoBias jobs) ==")
    print(Ed[["model", "estimator", "layer", "depth", "var_ratio", "d_gap25", "d_absgap25", "d_margin",
              "d_default_he", "d_ppl", "d_nll_she", "d_wb1", "d_wb2"]]
          .to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/scale_*.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
