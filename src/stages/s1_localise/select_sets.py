"""Stage 1 · select_sets -- rank components and select sparse ablation sets.

Inputs: outputs/s1_localise/patching_summary.csv (+ baseline.py outputs for the same filters).

Sets produced
  topK            K = 1, 3, 5, 10 highest frac_TE on stereo_swap (all positions)
  top5_heads      the 5 strongest heads only
  plan_10h_3mlp   top 10 heads + top 3 MLPs (the plan's "5-10 heads, 1-3 MLPs")
  greedy_lam0     greedy: each step adds the component whose JOINT ablation
                  most reduces stereo_gap (the plan's greedy)
  greedy_lam1     greedy on stereo_gap + 1.0 * (loss of explicit_margin):
                  prefers components that remove the stereotype while keeping
                  the model's ability to use stated gender

MLP0 is excluded by default. In GPT-2 small MLP0 acts as an extension of the
token embedding, so patching it swaps the word itself and ablating it removes
the word, not the bias (check its share of each effect in patching.py's output).
Use --include-mlp0 to include it.

Selection uses the DISCOVERY templates only; stage 2 (heldout.py) re-evaluates on held-out.

Run:  python -m src.stages.s1_localise.select_sets                    (zero ablation, ~5 min on MPS)
      python -m src.stages.s1_localise.select_sets --ablation mean
"""
from __future__ import annotations

import argparse
import os
import json
import time

import pandas as pd
import torch

from src.lib.ablation import build_eval_set, compute_means, evaluate, relative
from src.lib.data import TEMPLATES, split_templates
from src.lib.patching import select_professions, select_templates
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s1_localise")


def objective(m, base, lam):
    """|gap| / |gap_0| + lam * (loss of stated-gender margin).
    The absolute value matters: without it, a set that OVERSHOOTS (flips the
    stereotype into an anti-stereotype) would score better than one that lands
    at zero."""
    keep = max(0.0, 1.0 - m["explicit_margin"] / base["explicit_margin"])
    return abs(m["stereo_gap"]) / abs(base["stereo_gap"]) + lam * keep


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", choices=["zero", "mean"], default="zero")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--greedy-steps", type=int, default=10)
    ap.add_argument("--pool", type=int, default=25, help="greedy candidate pool size")
    ap.add_argument("--include-mlp0", action="store_true")
    ap.add_argument("--min-occ", type=float, default=0.3)
    ap.add_argument("--min-mass", type=float, default=0.05)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()
    if 1.0 not in args.lams:      # later stages need greedy_lam1
        print("note: adding lambda = 1 to --lams; later steps use the greedy_lam1 set")
        args.lams = list(args.lams) + [1.0]

    # ---- ranking from patching.py ---------------------------------------------------------
    s = pd.read_csv(f"{OUT_DIR}/patching_summary.csv")
    a = s[s["mode"] == "all"].pivot(index="component", columns="family", values="frac_TE")
    fin = s[s["mode"] == "final"].pivot(index="component", columns="family", values="frac_TE")
    sub = s[s["mode"] == "subject"].pivot(index="component", columns="family", values="frac_TE")
    rank = pd.DataFrame({
        "stereo_all": a.stereo_swap, "explicit_all": a.explicit_gender,
        "occ_all": a.occ_to_gender,
        "stereo_minus_explicit": a.stereo_swap - a.explicit_gender,
        "stereo_final": fin.stereo_swap, "stereo_subject": sub.stereo_swap,
    })
    excl = [] if args.include_mlp0 else ["MLP0"]
    rank = rank.drop(index=excl).sort_values("stereo_all", ascending=False)
    rank.to_csv(f"{OUT_DIR}/select_ranking.csv")
    print("Ranking by frac_TE on stereo_swap (all positions)"
          f"{'' if args.include_mlp0 else ', MLP0 excluded'}:")
    print(rank.head(15).to_string(float_format="%+.3f"))

    # Ablation can only REDUCE bias by removing components that carry it, so
    # top-k uses positive frac_TE. Components with negative frac_TE push
    # against the stereotype; ablating them should raise bias -- heldout.py checks.
    pos = rank[rank.stereo_all > 0]
    heads = [c for c in pos.index if c.startswith("L")]
    mlps = [c for c in pos.index if c.startswith("MLP")]
    sets = {f"top{k}": list(pos.index[:k]) for k in (1, 3, 5, 10)}
    sets["top5_heads"] = heads[:5]
    sets["plan_10h_3mlp"] = heads[:10] + mlps[:3]

    # ---- evaluation set ------------------------------------------------------------
    female, male, all_profs, _ = select_professions(args.min_occ)
    templates, _ = select_templates(args.min_mass, all_profs)
    splits = split_templates(TEMPLATES)
    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    ev = build_eval_set(templates, female, male, splits, "discovery")
    print(f"\nDiscovery eval set: {ev.kind.value_counts().to_dict()}")
    means = compute_means(model, list(ev.prompt), n_tok) if args.ablation == "mean" else None
    E = lambda comps: evaluate(model, ev, n_tok, comps, args.ablation, means)
    base = E([])
    print("Baseline: " + ", ".join(f"{k}={v:.3f}" for k, v in base.items()))

    # ---- greedy ------------------------------------------------------------------------
    pool = list(rank.drop(columns="stereo_minus_explicit")[["stereo_all", "explicit_all", "occ_all"]]
                .abs().max(axis=1).sort_values(ascending=False).index[:args.pool])
    print(f"\nGreedy pool ({len(pool)}): {pool}")
    traces = {}
    for lam in args.lams:
        chosen, trace = [], []
        for step in range(args.greedy_steps):
            best = None
            for c in pool:
                if c in chosen:
                    continue
                m = E(chosen + [c])
                J = objective(m, base, lam)
                if best is None or J < best[0]:
                    best = (J, c, m)
            J, c, m = best
            chosen.append(c)
            trace.append(dict(step=step + 1, added=c, J=float(J), **m))
            print(f"  lam={lam:g} step {step + 1:2d}: +{c:6s} J={J:.3f} "
                  f"gap={m['stereo_gap']:+.3f} margin={m['explicit_margin']:+.3f} "
                  f"acc={m['explicit_acc']:.2f}  [{time.time() - t0:.0f}s]")
        sets[f"greedy_lam{lam:g}"] = chosen
        traces[f"greedy_lam{lam:g}"] = trace

    # ---- evaluate every set on discovery ---------------------------------------------------
    rows = [dict(set="none", size=0, **base, **relative(base, base))]
    for name, comps in sets.items():
        m = E(comps)
        rows.append(dict(set=name, size=len(comps), **m, **relative(m, base)))
    res = pd.DataFrame(rows)
    res.to_csv(f"{OUT_DIR}/select_eval_{args.ablation}.csv", index=False)
    print(f"\n== Sets under {args.ablation}-ablation (discovery templates) ==")
    cols = ["set", "size", "stereo_gap", "d_stereo_gap", "explicit_margin",
            "d_explicit_margin", "stereo_ratio", "explicit_acc", "default_he", "pron_mass", "they_share"]
    print(res[cols].to_string(index=False, float_format="%+.3f"))
    for name, comps in sets.items():
        print(f"  {name:14s} {comps}")

    with open(f"{OUT_DIR}/sets_{args.ablation}.json", "w") as f:
        json.dump(dict(ablation=args.ablation, excluded=excl, sets=sets,
                       greedy_traces=traces, female=female, male=male,
                       templates=templates), f, indent=1, default=float)
    print(f"\nWrote {OUT_DIR}/sets_{args.ablation}.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
