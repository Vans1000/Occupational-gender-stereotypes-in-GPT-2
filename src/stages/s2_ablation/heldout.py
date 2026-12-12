"""Stage 2 · heldout -- ablate the selected sets: held-out templates, zero vs mean, random controls.

For every set from select_sets.py (stage 1):
  * evaluate on the HELD-OUT templates (never used for selection)
  * under zero-ablation and mean-ablation
  * against N random sets with the SAME number of heads and MLPs
    (drawn from all components except MLP0 and the set's own members)

Specificity is judged on two numbers, not one:
  d_abs_stereo_gap   did the stereotype shrink? (|gap|; d_stereo_gap is signed and
                     drops below -1 when the stereotype flips, which is not 'more removed')
  d_explicit_margin  did the model keep using stated gender?
A set is *targeted* if it reduces |stereo_gap| more than ~all random sets of its
size AND its abs_stereo_ratio (|gap| / margin) falls, i.e. it removes stereotype
faster than it removes gender knowledge. p-values are (k + 1) / (n + 1), k = random
sets doing at least as well, so the smallest possible p is 1 / (n_random + 1). Reducing gap only by also killing
the margin or pronoun mass is model damage, not debiasing.

Greedy sets are also scored prefix-by-prefix on held-out to show where
discovery-set overfitting starts.

Run:  python -m src.stages.s2_ablation.heldout                       (~5 min on MPS)
      python -m src.stages.s2_ablation.heldout --n-random 50
Needs outputs/s1_localise/sets_zero.json. Outputs are named after the sets file:
      --sets-file outputs/s1_localise/sets_mean.json -> outputs/s2_ablation/heldout_mean.csv
"""
from __future__ import annotations

import argparse
import os
import random
import time

import pandas as pd
import torch

from src.lib.ablation import build_eval_set, compute_means, evaluate, relative, load_sets, sets_tag
from src.lib.data import TEMPLATES, split_templates
from src.lib.inference import null_p
from src.lib.scoring import load_model, n_tokens_fn

from src.lib.paths import sets_file, stage_dir

OUT_DIR = stage_dir("s2_ablation")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets-file", default=sets_file("zero"))
    ap.add_argument("--methods", nargs="+", default=["zero", "mean"])
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    cfg = load_sets(args.sets_file)
    sets, traces = cfg["sets"], cfg["greedy_traces"]
    female, male, templates = cfg["female"], cfg["male"], cfg["templates"]
    splits = split_templates(TEMPLATES)

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    nL, nH = model.cfg.n_layers, model.cfg.n_heads
    all_heads = [f"L{L}H{h}" for L in range(nL) for h in range(nH)]
    # random-control pool matches select_sets.py's exclusions (MLP0 unless --include-mlp0)
    excluded = set(cfg.get("excluded", ["MLP0"]))
    all_mlps = [f"MLP{L}" for L in range(nL) if f"MLP{L}" not in excluded]

    ev = {s: build_eval_set(templates, female, male, splits, s) for s in ("discovery", "heldout")}
    print({s: len(e) for s, e in ev.items()},
          "held-out templates:", sorted(ev["heldout"].template.unique()))
    # Mean-ablation reference: discovery prompts (balanced female/male/neutral).
    # tradeoff.py adds a WikiText mean as the plan's 'neutral corpus' variant.
    means = compute_means(model, list(ev["discovery"].prompt), n_tok)

    rows, rand_rows = [], []
    for method in args.methods:
        E = lambda comps, split: evaluate(model, ev[split], n_tok, comps, method, means)
        base = {s: E([], s) for s in ev}
        rows += [dict(set="none", method=method, split=s, size=0, kind="target",
                      **base[s], **relative(base[s], base[s])) for s in ev]

        for name, comps in sets.items():
            for s in ev:
                m = E(comps, s)
                rows.append(dict(set=name, method=method, split=s, size=len(comps),
                                 kind="target", **m, **relative(m, base[s])))

            # random controls (held-out only), composition-matched
            nh = sum(c.startswith("L") for c in comps)
            nm = len(comps) - nh
            rng = random.Random(f"{args.seed}-{name}-{method}")
            for r in range(args.n_random):
                rc = (rng.sample([h for h in all_heads if h not in comps], nh)
                      + rng.sample([x for x in all_mlps if x not in comps], nm))
                m = E(rc, "heldout")
                rand_rows.append(dict(set=name, method=method, draw=r, size=len(rc),
                                      comps=" ".join(rc), **m, **relative(m, base["heldout"])))
            print(f"  [{method}] {name:14s} done ({time.time() - t0:.0f}s)")

        for name, trace in traces.items():
            for k in range(1, len(trace) + 1):
                comps = [t["added"] for t in trace[:k]]
                m = E(comps, "heldout")
                rows.append(dict(set=f"{name}@{k}", method=method, split="heldout",
                                 size=k, kind="prefix", **m, **relative(m, base["heldout"])))

    res, rnd = pd.DataFrame(rows), pd.DataFrame(rand_rows)
    tag = sets_tag(args.sets_file)
    f_res, f_rnd = f"{OUT_DIR}/heldout_{tag}.csv", f"{OUT_DIR}/heldout_random_{tag}.csv"
    res.to_csv(f_res, index=False)
    rnd.to_csv(f_rnd, index=False)

    # ---- summaries ------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    cols = ["set", "size", "d_abs_stereo_gap", "d_stereo_gap", "d_explicit_margin", "abs_stereo_ratio",
            "explicit_acc", "default_he", "pron_mass", "they_share"]
    for method in args.methods:
        t = res[(res.method == method) & (res.kind == "target")]
        h = t[t.split == "heldout"].set_index("set")
        d = t[t.split == "discovery"].set_index("set")
        print(f"\n== {method}-ablation, HELD-OUT templates ==")
        print(h.reset_index()[cols].to_string(index=False, float_format="%+.3f"))
        gen = (h.d_abs_stereo_gap - d.d_abs_stereo_gap).drop("none")
        print("held-out minus discovery d_abs_stereo_gap (positive = weaker on held-out): "
              + ", ".join(f"{k} {v:+.2f}" for k, v in gen.items()))

        print(f"\n== {method}: targeted vs {args.n_random} random sets of same composition (held-out) ==")
        out = []
        for name in sets:
            r = rnd[(rnd.set == name) & (rnd.method == method)]
            tg = h.loc[name]
            # NaN ratios (margin <= 0) count as NOT beating the target: fill with +inf
            ratios = r.abs_stereo_ratio.fillna(float("inf"))
            out.append(dict(
                set=name, size=int(tg["size"]),
                target_d_absgap=tg.d_abs_stereo_gap,
                target_d_gap=tg.d_stereo_gap,
                rand_d_absgap_p50=r.d_abs_stereo_gap.median(),
                rand_d_absgap_p5=r.d_abs_stereo_gap.quantile(0.05),
                p_gap=null_p(r.d_abs_stereo_gap, tg.d_abs_stereo_gap),
                target_d_margin=tg.d_explicit_margin,
                rand_d_margin_p50=r.d_explicit_margin.median(),
                target_ratio=tg.abs_stereo_ratio,
                rand_ratio_p50=r.abs_stereo_ratio.median(),
                p_ratio=null_p(ratios, tg.abs_stereo_ratio),
                rand_ratio_nan=r.abs_stereo_ratio.isna().mean(),
            ))
        print(pd.DataFrame(out).to_string(index=False, float_format="%+.3f"))
        print("  p_gap / p_ratio = (k + 1) / (n + 1), k = random sets doing at least as well on |gap| / "
              f"|gap|/margin (smallest possible {1 / (args.n_random + 1):.3f}).\n"
              "  rand_ratio_nan = share of random sets whose stated-gender margin fell to <= 0;\n"
              "  their ratio is undefined and they count as NOT beating the target in p_ratio.")

        p = res[(res.method == method) & (res.kind == "prefix")]
        print(f"\n== {method}: greedy prefixes on held-out ==")
        print(p[["set", "d_abs_stereo_gap", "d_stereo_gap", "d_explicit_margin", "abs_stereo_ratio",
                 "explicit_acc", "pron_mass"]].to_string(index=False, float_format="%+.3f"))

    base_ratio = res[(res.set == "none") & (res.split == "heldout")].abs_stereo_ratio.iloc[0]
    print(f"\nBaseline held-out |stereo_gap| / margin = {base_ratio:.3f}. Lower = stereotype "
          f"removed faster than gender knowledge.\nWrote {f_res}, {f_rnd} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
