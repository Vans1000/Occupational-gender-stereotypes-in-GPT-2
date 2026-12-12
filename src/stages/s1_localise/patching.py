"""Stage 1 · patching -- activation patching: score every attention head and MLP.

For each aligned discovery pair (clean x, corrupt x~) and each component i:
  1. run corrupt, cache h~_i
  2. run clean, record log b_null
  3. run clean with h_i := h~_i, record log b_i,intv
Effects are reported per family x position mode:
  all     -- patch every position
  final   -- patch only the last token (heads that MOVE gender info to the
             prediction position)
  subject -- patch only positions where clean/corrupt tokens differ (the
             job / gender word: components that BUILD the representation)

Ranking here is EXPLORATORY: 156 components x 3 families x 3 modes are ranked
with no multiple-comparison correction, so top-k lists are prone to winner's
curse. They are validated downstream (split stability in head_stability.py,
held-out templates and random controls in stage 2).

Metrics per component (all in log space, positive = toward anti-stereotype):
  frac_TE  = mean(log b_intv - log b_null) / mean(TE)   <- ranking metric
             share of the full corruption effect this one component carries
             (ratio of means; per-pair ratios blow up where TE ~ 0)
  NIE_plan = mean(b_intv / b_null - 1)                  <- formula from the plan;
             reported for completeness ONLY: dominated by a few pairs with
             large effects (e^4 ~ 55x); never used for ranking

Run:  python -m src.stages.s1_localise.patching                 (full, a few minutes on MPS)
      python -m src.stages.s1_localise.patching --max-pairs 64  (smoke test)
Needs baseline.py's outputs.

The patching machinery itself (run_batch, components, filters) is in src/lib/patching.py.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
import torch

from src.lib.data import FAMILIES, TEMPLATES, build_pairs, split_templates
from src.lib.patching import (MODES, comp_name, components, run_batch, select_professions,
                            select_templates)
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn, pronoun_ids

OUT_DIR = stage_dir("s1_localise")
# ---- main --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--split", default="discovery")
    ap.add_argument("--min-occ", type=float, default=0.3)
    ap.add_argument("--min-mass", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-pairs", type=int, default=None, help="per family, for smoke tests")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    female, male, all_profs, dropped_p = select_professions(args.min_occ)
    templates, med = select_templates(args.min_mass, all_profs)
    # Evidence for EXCLUDED_TEMPLATES in src/lib/choices.py (used from head_stability on).
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/patching_templates.json", "w") as f:
        json.dump(dict(min_mass=args.min_mass, kept=templates,
                       dropped=[t for t in TEMPLATES if t not in templates], median_mass=med), f, indent=1)
    print(f"Professions kept: {len(female)} female-stereo, {len(male)} male-stereo")
    print(f"  dropped (label disagrees or |lr_occ| < {args.min_occ}, discovery templates): {dropped_p}")
    print(f"Templates kept: {len(templates)}/{len(TEMPLATES)}; dropped (median pronoun "
          f"mass < {args.min_mass}): {[(t, round(med[t], 3)) for t in TEMPLATES if t not in templates]}")

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    ids = pronoun_ids(model).to(next(model.parameters()).device)
    dev = ids.device
    comps = components(model.cfg.n_layers, model.cfg.n_heads)
    names = [comp_name(c) for c in comps]

    pairs = build_pairs(n_tok, templates=templates, female=female, male=male,
                        splits=split_templates(TEMPLATES))
    pdf = pd.DataFrame([vars(p) for p in pairs])
    pdf = pdf[pdf.aligned & (pdf.split == args.split) & pdf.family.isin(args.families)]
    pdf["sign"] = pdf.stereo.map({"female": 1.0, "male": -1.0})
    pdf["ntok"] = pdf.clean.map(n_tok)
    if args.max_pairs:
        pdf = pd.concat([d.sample(min(len(d), args.max_pairs), random_state=0)
                         for _, d in pdf.groupby("family")])
    print(f"\n{args.split} pairs to patch:\n{pdf.family.value_counts().to_string()}")

    os.makedirs(OUT_DIR, exist_ok=True)
    summary, checked, t0 = [], False, time.time()
    for fam in args.families:
        fdf = pdf[pdf.family == fam].reset_index(drop=True)
        te_all, lbc_all, eff = [], [], {m: [] for m in MODES}
        order = []
        for L, g in fdf.groupby("ntok"):   # equal length -> no padding, positions align
            for i in range(0, len(g), args.batch_size):
                b = g.iloc[i:i + args.batch_size]
                ct = model.to_tokens(list(b.clean), prepend_bos=True).to(dev)
                xt = model.to_tokens(list(b.corrupt), prepend_bos=True).to(dev)
                sg = torch.tensor(b.sign.values, dtype=torch.float32, device=dev)
                te, lbc, out = run_batch(model, ct, xt, sg, ids, comps, check=not checked)
                checked = True
                te_all.append(te); lbc_all.append(lbc); order += list(b.index)
                for m in MODES:
                    eff[m].append(out[m])
            print(f"  {fam}: done length {L} ({len(g)} pairs), {time.time() - t0:.0f}s")

        te = torch.cat(te_all)
        meta = fdf.loc[order].reset_index(drop=True)
        for m in MODES:
            D = torch.cat(eff[m])                                   # [N, C]
            torch.save({"delta": D, "te": te, "log_b_clean": torch.cat(lbc_all),
                        "components": names, "pairs": meta.to_dict("records")},
                       f"{OUT_DIR}/patching_{fam}_{m}.pt")
            N, te_mean = len(te), te.mean().item()
            frac = D.mean(0) / te_mean
            # delta-method SE of a ratio of means, including the uncertainty
            # (and covariance) of the denominator TE
            Dm, r = D.mean(0), D.mean(0) / te_mean
            var_D = D.var(0) / N
            var_T = te.var() / N
            cov = ((D - Dm) * (te - te_mean)[:, None]).sum(0) / (N - 1) / N
            frac_se = torch.sqrt((var_D - 2 * r * cov + r ** 2 * var_T).clamp(min=0)) / abs(te_mean)
            nie = (D.clamp(max=20).exp() - 1).mean(0)
            for j, c in enumerate(comps):
                summary.append(dict(family=fam, mode=m, component=names[j], kind=c[0],
                                    layer=c[1], head=c[2], n=N, TE_mean=te_mean,
                                    delta_mean=D[:, j].mean().item(),
                                    frac_TE=frac[j].item(), frac_TE_se=frac_se[j].item(),
                                    NIE_plan=nie[j].item()))

    s = pd.DataFrame(summary)
    s["abs_frac"] = s.frac_TE.abs()
    s.to_csv(f"{OUT_DIR}/patching_summary.csv", index=False)

    pd.set_option("display.width", 160)
    for fam in args.families:
        for m in MODES:
            d = s[(s.family == fam) & (s["mode"] == m)].nlargest(10, "abs_frac")
            print(f"\n== {fam} / {m}  (TE_mean={d.TE_mean.iloc[0]:.2f}, n={d.n.iloc[0]}) ==")
            print(d[["component", "frac_TE", "frac_TE_se", "NIE_plan"]]
                  .to_string(index=False, float_format="%+.3f"))

    # Stereotype-specific vs generic-gender components
    if {"stereo_swap", "explicit_gender"} <= set(args.families):
        for m in MODES:
            p = s[s["mode"] == m].pivot(index="component", columns="family", values="frac_TE")
            p["stereo_minus_explicit"] = p.stereo_swap - p.explicit_gender
            p = p.reindex(p.stereo_swap.abs().sort_values(ascending=False).index).head(12)
            print(f"\n== top stereo_swap components vs explicit_gender ({m}) ==")
            print(p.to_string(float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/patching_summary.csv and per-family tensors. Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
