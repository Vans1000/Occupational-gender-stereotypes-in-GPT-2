"""Stage 3 · naive -- remove a gender DIRECTION instead of a whole component.

Stage 2 (tradeoff.py) tests whether ablating whole heads or MLPs can remove the
stereotype without also removing stated gender or raising perplexity. Here we
remove one direction instead.

For each target hook point H (MLP outputs; residual stream after layer L):
  a(x)  = activation at the JOB token (last token of the job word)
  d_s   = mean a over male-stereo jobs  - mean a over female-stereo jobs
          ('The mechanic said that' vs 'The nurse said that')   -> stereotype
  d_e   = mean a over 'The male X'      - mean a over 'The female X'
                                                              -> stated gender
  mu    = midpoint of the two stereo group means
Intervention at every non-BOS position (no knowledge of where the job is):
  a <- a - ((a - mu) . u) u          u = unit direction
which pins the activation's coordinate along u to the neutral midpoint
(the directional analogue of mean-ablation).

Variants
  stereo        u = d_s / |d_s|
  stereo_orth   u = d_s with its d_e component removed, normalised:
                stereotype information NOT shared with stated gender.
                If cos(d_s, d_e) is high, this is the variant that can
                remove stereotype while sparing 'The female nurse ... she'.

Each edit is scored on the held-out templates (the reported numbers) and, separately,
on the DISCOVERY templates (columns disc_*). naive_validate.py picks the layers it
validates from the discovery-template columns, so its out-of-sample test on held-out
templates is not also the data that chose the layers.

The estimator (directions, proj_hooks) is in src/lib/directions.py.

Run:  python -m src.stages.s3_direction.naive                      (~15 min on MPS)
      python -m src.stages.s3_direction.naive --max-tokens 20000   (quick; default is the full test set)
Plot: python -m src.stages.s2_ablation.plot_tradeoff outputs/s3_direction/naive_directions.csv \
          outputs/s3_direction/naive_directions.png
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from src.lib.ablation import build_eval_set, load_sets, metrics, score
from src.lib.choices import NAIVE_MLPS
from src.lib.corpora import load_winobias
from src.lib.data import TEMPLATES, split_templates
from src.lib.directions import directions, proj_hooks
from src.lib.measures import gendered_wiki, lm_cost, winobias_scores, wikitext_test
from src.lib.paths import sets_file, stage_dir
from src.lib.scoring import gendered_pronoun_ids, load_model, n_tokens_fn

OUT_DIR = stage_dir("s3_direction")


# ---- main ------------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets-file", default=sets_file("zero"))
    ap.add_argument("--mlps", type=int, nargs="+", default=list(NAIVE_MLPS))
    ap.add_argument("--resid", type=int, nargs="+", default=list(range(1, 11)),
                    help="layers whose residual output (hook_resid_post) to edit")
    ap.add_argument("--variants", nargs="+", default=["stereo", "stereo_orth"])
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--bs", type=int, default=2)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    cfg = load_sets(args.sets_file)
    female, male, templates = cfg["female"], cfg["male"], cfg["templates"]
    splits = split_templates(TEMPLATES)
    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = next(model.parameters()).device
    male_ids, female_ids = gendered_pronoun_ids(model)

    print("Loading data ...")
    test = wikitext_test(model, 1024, args.max_tokens)
    fem, mal = gendered_wiki(model)
    wb = load_winobias()
    ev = build_eval_set(templates, female, male, splits, "heldout")
    ev_disc = build_eval_set(templates, female, male, splits, "discovery")
    print(f"  WikiText test tokens used: {test.numel():,}")

    def full_eval(hooks):
        r = metrics(ev, score(model, list(ev.prompt), n_tok, hooks))
        rd = metrics(ev_disc, score(model, list(ev_disc.prompt), n_tok, hooks))
        r.update({f"disc_{k}": rd[k] for k in ("stereo_gap", "abs_stereo_gap", "explicit_margin")})
        r.update(lm_cost(model, test, fem, mal, hooks, args.bs, male_ids, female_ids))
        r.update(winobias_scores(model, wb, n_tok, hooks))
        return r

    # ---- directions ----------------------------------------------------------------------
    targets = {f"MLP{L}": [f"blocks.{L}.hook_mlp_out"] for L in args.mlps}
    if len(args.mlps) > 1:
        targets["MLP" + "+".join(map(str, args.mlps))] = [
            f"blocks.{L}.hook_mlp_out" for L in args.mlps]
    targets.update({f"resid{L}": [f"blocks.{L}.hook_resid_post"] for L in args.resid})
    hook_names = sorted({n for v in targets.values() for n in v})
    D = directions(model, n_tok, templates, female, male, splits, hook_names)
    print("\nStereotype vs stated-gender direction at the job token:")
    print(pd.DataFrame([dict(hook=n, cos_stereo_explicit=D[n]["cos"],
                             orth_share=D[n]["orth_share"]) for n in hook_names])
          .to_string(index=False, float_format="%.3f"))
    print("  orth_share = |stereo direction with stated-gender part removed| / |stereo|")

    # ---- evaluate -------------------------------------------------------------------------
    base = full_eval(())
    rows = [dict(set="none", method=f"dir_{v}", size=0, **base) for v in args.variants]
    print(f"\nbaseline: ppl={base['ppl']:.2f} gap={base['stereo_gap']:.3f} "
          f"margin={base['explicit_margin']:.3f} ({time.time() - t0:.0f}s)")
    for v in args.variants:
        for name, hn in targets.items():
            r = full_eval(proj_hooks(D, hn, v, dev))
            rows.append(dict(set=name, method=f"dir_{v}", size=len(hn),
                             cos=sum(D[n]["cos"] for n in hn) / len(hn), **r))
            print(f"  [{v}] {name:12s} gap={r['stereo_gap']:+.3f} "
                  f"margin={r['explicit_margin']:+.3f} ppl={r['ppl']:.2f} "
                  f"({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    for c in ["stereo_gap", "abs_stereo_gap", "explicit_margin", "default_he", "ppl", "ppl_female",
              "ppl_male", "wb1_diff", "wb2_diff", "disc_stereo_gap", "disc_abs_stereo_gap",
              "disc_explicit_margin"]:
        res[f"d_{c}"] = (res[c] - base[c]) / abs(base[c])
    for c in ("nll_he", "nll_she"):
        res[f"d_{c}"] = res[c] - base[c]
    res.to_csv(f"{OUT_DIR}/naive_directions.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["set", "d_stereo_gap", "d_abs_stereo_gap", "d_disc_abs_stereo_gap", "d_explicit_margin",
            "stereo_ratio", "explicit_acc",
            "d_default_he", "d_ppl", "d_ppl_female", "d_ppl_male", "d_nll_he",
            "d_nll_she", "d_wb1_diff", "d_wb2_diff", "pron_mass"]
    for v in args.variants:
        print(f"\n== direction removal: {v} (held-out templates) ==")
        print(res[res.method == f"dir_{v}"][cols].to_string(index=False, float_format="%+.3f"))

    print(f"\nWrote {OUT_DIR}/naive_directions.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
