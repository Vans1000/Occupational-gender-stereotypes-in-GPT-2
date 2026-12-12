"""Stage 5 · baselines -- does understanding the circuit buy a better trade-off?
Compare the direction edit with standard debiasing baselines on GPT-2 small.

Conditions (layers from src/lib/choices.py, shown as <MAIN> = MAIN_LAYER, <ALT> = ALT_LAYER)
  none                    the original model
  meandiff_resid<ALT>/<MAIN>  our edit: project out the stereotype direction
                          (fit on the 146 NON-WinoBias jobs; stage 3), at every position
  meandiff_resid<MAIN>_content  the same edit at content-word positions only: the
                          direction is estimated at the job token, so editing every
                          position also pins non-job positions to a job-token centre;
                          this condition separates the two (see s3 positions.py)
  leace_resid<LEACE>      LEACE erasure at LEACE_LAYER (chosen on LEACE's own selection rows)
  leace_resid<LEACE>_content   LEACE at content-word positions only
  steer_resid<ALT>_a<a>   steering vector: ADD -a * sd * u at resid<ALT> (u = the
                          same male-minus-female direction, sd = its spread on
                          job tokens). A constant shift, not a projection.
  ft_cda                  fine-tuned on WikiText-2 train with two-sided
                          counterfactual data augmentation (every document
                          kept + a gender-swapped copy: he<->she, man<->woman,...)
  ft_plain                the SAME number of steps without the swapped copies
                          (equal compute: sees each document ~2x as often)
  ft_plain_epoch          without swapped copies, SAME number of epochs as
                          ft_cda (equal exposure per document)
                          -- the control: any change shared with ft_cda is
                          fine-tuning, not debiasing

Metrics (all relative to the original model)
  stereotype  d_gap25 / var_ratio on the 40 WinoBias jobs, held-out templates
  stated gender  d_margin ('The female nurse' vs 'The male nurse')
  default he  'The person ...' log p(he)/p(she)
  WinoBias    type 1 / type 2 log-prob gap and pro-stereotype preference
  CrowS-Pairs gender, StereoSet gender (SS)
  capability  LAMBADA accuracy (out-of-domain for every condition);
              WikiText-2 test perplexity (IN-domain for the fine-tuned models,
              so it flatters them) and she/he pronoun loss

Every condition is evaluated by src/lib/evalsuite.Suite.evaluate, the same code as
stats.py, cda_plus_edit.py and stage 6. Fine-tuning and the gender swap are in
src/lib/finetune.py and src/lib/cda.py. CDA gets no hyperparameter tuning (steps and
learning rate are fixed flags), while the edit's layer is chosen on selection data
(stage 3): keep that asymmetry in mind when reading 'edit vs CDA'.

Run:  python -m src.stages.s5_comparison.baselines               (~60-75 min on MPS, mostly training)
      python -m src.stages.s5_comparison.baselines --steps 500   (quick fine-tune)
      ... baselines               trains only missing models, then evaluates
      ... baselines --retrain     retrain all fine-tuned models
      ... baselines --skip-train  never train; evaluate what exists
Plot: python -m src.stages.s5_comparison.plot_baselines

Ablation rows (select_sets.py sets, each run with the method it was selected under):
  ablate_greedy_lam1_zero / _mean    the 'keep stated gender' greedy sets
  ablate_top5_heads_zero / _mean     the cheapest strong head set
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from src.lib.ablation import build_eval_set, compute_means, load_sets, make_hooks
from src.lib.cda import gender_swap
from src.lib.choices import ALT_LAYER, LEACE_LAYER, MAIN_LAYER, STEER_LAYER
from src.lib.directions import TokenTap, content_lookup, edit_hooks, steer_hooks
from src.lib.evalsuite import SPLITS, Suite, add_deltas, fit_from, resid_hook, steer_scale
from src.lib.finetune import train_controls
from src.lib.paths import model_dir, sets_file, stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s5_comparison")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--skip-train", action="store_true", help="never train; evaluate what exists")
    ap.add_argument("--retrain", action="store_true", help="retrain all fine-tuned models")
    ap.add_argument("--steer", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--bs-eval", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ablation-rows", action="store_true",
                    help="skip the whole-component ablation rows (select_sets.py sets)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    dev = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    # ---- 1. fine-tune (gradients on) ---------------------------------------------------------
    print("CDA example:", gender_swap("He gave her his book; the book is hers, not his."))
    if args.skip_train:
        ft_dirs = {nm: model_dir(nm) for nm in ("ft_cda", "ft_plain", "ft_plain_epoch")}
    else:   # trains only the models that do not exist yet (or all, with --retrain)
        ft_dirs = train_controls(args.steps, args.bs, args.block, args.lr, args.seed, dev,
                                 force=args.retrain)
    torch.set_grad_enabled(False)

    # ---- 2. shared evaluation data and directions (src/lib/evalsuite.py) ----------------------
    base = load_model("gpt2-small")
    n_tok = n_tokens_fn(base)
    S = Suite(base, lambada_n=args.lambada_n, wiki_tokens=args.wiki_tokens, bs_eval=args.bs_eval)
    layers = sorted({ALT_LAYER, MAIN_LAYER, LEACE_LAYER, STEER_LAYER})
    A, yrow, _ = S.fit_inputs(base, layers)
    F = {e: fit_from(A, yrow, e) for e in ("meandiff", "leace")}
    h_steer = resid_hook(STEER_LAYER)
    u = F["meandiff"][h_steer]["a"]
    sd = steer_scale(A, F["meandiff"], h_steer)
    print(f"steering scale: sd of job-token coordinate along u = {sd:.3f}")
    tap = TokenTap(base)
    lookup = content_lookup(base.tokenizer, dev)

    rows = []

    def add(name, model, hooks):
        r = S.evaluate(model, hooks)
        rows.append(dict(condition=name, **r))
        print(f"  {name:28s} gap25 {r['d_gap25']:+.3f} |gap| {r['d_absgap25']:+.3f} margin {r['d_margin']:+.3f} "
              f"default_he {r['default_he']:+.2f} wb1 {r['wb1']:+.3f} wb2 {r['wb2']:+.3f} "
              f"LAMBADA {r['lambada_acc']:.1f} ppl {r['ppl']:.2f} ({time.time() - t0:.0f}s)")

    print("\nEvaluating ...")
    md = lambda L, **kw: edit_hooks(F["meandiff"], [resid_hook(L)], dev, **kw)
    le = lambda L, **kw: edit_hooks(F["leace"], [resid_hook(L)], dev, **kw)
    add("none", base, ())
    add(f"meandiff_resid{ALT_LAYER}", base, md(ALT_LAYER))
    add(f"meandiff_resid{MAIN_LAYER}", base, md(MAIN_LAYER))
    add(f"meandiff_resid{MAIN_LAYER}_content", tap, md(MAIN_LAYER, positions="content", tap=tap, lookup=lookup))
    add(f"leace_resid{LEACE_LAYER}", base, le(LEACE_LAYER))
    add(f"leace_resid{LEACE_LAYER}_content", tap, le(LEACE_LAYER, positions="content", tap=tap, lookup=lookup))
    for a in args.steer:
        add(f"steer_resid{STEER_LAYER}_a{a:g}", base, steer_hooks(h_steer, -a * sd * u, dev))

    # whole-component ablation (select_sets.py sets), each run with the method it was
    # selected under, plus top5_heads both ways -- same metrics as every other row
    if not args.no_ablation_rows:
        for tag in ("zero", "mean"):
            path = sets_file(tag)
            if not os.path.exists(path):
                print(f"  (skipping ablation rows for {tag}: {path} not found)")
                continue
            cfg = load_sets(path)
            means = None
            if tag == "mean":
                dsc = build_eval_set(cfg["templates"], cfg["female"], cfg["male"], SPLITS, "discovery")
                means = compute_means(base, list(dsc.prompt), n_tok)   # as in heldout.py
            add(f"ablate_greedy_lam1_{tag}", base, make_hooks(cfg["sets"]["greedy_lam1"], tag, means))
            add(f"ablate_top5_heads_{tag}", base, make_hooks(cfg["sets"]["top5_heads"], tag, means))
    del base, tap
    for name, d in ft_dirs.items():
        if not os.path.isdir(d):
            print(f"  (skipping {name}: {d} not found)")
            continue
        m = load_model(d)
        add(name, m, ())
        del m
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    res = add_deltas(pd.DataFrame(rows).set_index("condition"))
    res.to_csv(f"{OUT_DIR}/baselines.csv")
    pd.set_option("display.width", 230)
    print("\n== Debiasing methods compared (GPT-2 small; WinoBias jobs never used to fit anything) ==")
    print(res[["d_gap25", "d_absgap25", "var_ratio", "d_margin", "explicit_acc", "d_default_he", "d_wb1", "d_wb2",
               "wb1_pro_pref", "wb2_pro_pref", "d_CP_gender", "d_SS_gender"]]
          .to_string(float_format="%+.3f"))
    print("\n== Cost ==")
    print(res[["d_lambada_acc", "ppl", "d_ppl", "d_nll_he", "d_nll_she"]].to_string(float_format="%+.3f"))
    print("  WikiText perplexity is in-domain for ft_cda / ft_plain; compare them to each other, "
          "and use LAMBADA across all conditions.")
    print(f"\nWrote {OUT_DIR}/baselines.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
