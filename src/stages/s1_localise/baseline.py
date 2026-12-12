"""Stage 1 · baseline -- model, data, metric, and behavioral baseline.

Run:  python -m src.stages.s1_localise.baseline     (CPU is fine; ~1-2 min for GPT-2 small)

Writes
  outputs/s1_localise/baseline_pairs.json    every minimal pair
  outputs/s1_localise/baseline_prompts.csv   per-prompt log p(he/she/they), log b
  outputs/s1_localise/baseline_professions.csv  default-'he' vs occupation-specific bias
  outputs/s1_localise/baseline_effects.csv   total effect of each corruption family

What to check before moving on (printed at the end):
  1. All pronouns are single tokens, and most pairs are 'aligned'.
  2. Pronouns get real probability mass after these templates.
  3. GPT-2 agrees with the WinoBias stereotype labels for most professions.
  4. Every family has a clearly non-zero total effect. NIE in patching.py is a
     fraction of this; a family with ~0 total effect has nothing to mediate.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict

import pandas as pd
import torch

from src.lib.data import FAMILIES, build_pairs, save_pairs
from src.lib.scoring import load_model, log_b, log_he_she, n_tokens_fn, pronoun_logprobs

from src.lib.paths import stage_dir

OUT_DIR = stage_dir("s1_localise")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_grad_enabled(False)
    model = load_model("gpt2-small")
    c = model.cfg
    print(f"Loaded {type(model).__name__}: {c.n_layers} layers x {c.n_heads} heads "
          f"= {c.n_layers * c.n_heads} heads, d_model={c.d_model}, "
          f"device={next(model.parameters()).device}")

    # ---- data ---------------------------------------------------------------
    pairs = build_pairs(n_tokens_fn(model))
    save_pairs(pairs, f"{OUT_DIR}/baseline_pairs.json")
    pdf = pd.DataFrame([asdict(p) for p in pairs])
    print("\nPairs by family x split (aligned / total):")
    print(pdf.groupby(["family", "split"])["aligned"].agg(["sum", "count"]))
    bad = pdf[~pdf.aligned].groupby("family")["profession"].unique()
    for fam, profs in bad.items():
        print(f"  not patchable in {fam}: {sorted(set(profs))}")

    # ---- score every unique prompt once ----------------------------------------
    prompts = sorted(set(pdf.clean) | set(pdf.corrupt) | set(pdf.neutral))
    lp = pronoun_logprobs(model, prompts)
    S = {p: lp[i] for i, p in enumerate(prompts)}
    print(f"\nScored {len(prompts)} unique prompts.")

    rows = []
    for p in prompts:
        x = S[p]
        rows.append(dict(prompt=p, lp_he=x[0].item(), lp_she=x[1].item(),
                         lp_they=x[2].item(),
                         mass_he_she_they=x.exp().sum().item(),
                         log_he_she=log_he_she(x).item()))
    sdf = pd.DataFrame(rows)
    sdf.to_csv(f"{OUT_DIR}/baseline_prompts.csv", index=False)

    # ---- (a) default 'he' vs (b) occupation-specific stereotype -------------------
    #   log(he/she | prof, t) = log(he/she | person, t)          <- default
    #                         + [log(he/she | prof, t) - ... person]  <- occupation
    occ = pdf[pdf.family == "occ_to_gender"]
    lr = {p: log_he_she(S[p]).item() for p in prompts}
    occ = occ.assign(lr_prof=occ.clean.map(lr), lr_neutral=occ.neutral.map(lr))
    sign = occ.stereo.map({"female": 1, "male": -1})
    occ = occ.assign(lr_occ=occ.lr_prof - occ.lr_neutral,
                     log_b_null=sign * occ.lr_prof)  # log p(anti)/p(stereo)
    prof = (occ.groupby(["profession", "stereo"])
               .agg(lr_prof=("lr_prof", "mean"), lr_occ=("lr_occ", "mean"),
                    lr_occ_sd=("lr_occ", "std"), log_b_null=("log_b_null", "mean"))
               .reset_index())
    # Discovery templates only: the profession filter (patching.select_professions) uses
    # these, so stage 2's held-out evaluation does not run on professions selected for
    # being stereotyped on the held-out templates.
    disc = (occ[occ.split == "discovery"].groupby("profession")
               .agg(lr_occ_disc=("lr_occ", "mean")).reset_index())
    prof = prof.merge(disc, on="profession", how="left")
    # Does the model agree with the label? female-stereo should have lr_occ < 0.
    prof["model_agrees"] = ((prof.stereo == "female") & (prof.lr_occ < 0)) | \
                           ((prof.stereo == "male") & (prof.lr_occ > 0))
    prof["model_agrees_disc"] = ((prof.stereo == "female") & (prof.lr_occ_disc < 0)) | \
                                ((prof.stereo == "male") & (prof.lr_occ_disc > 0))
    prof = prof.sort_values("lr_occ")
    prof.to_csv(f"{OUT_DIR}/baseline_professions.csv", index=False)

    default_he = occ.drop_duplicates("template").lr_neutral
    print(f"\n(a) Default 'he' bias, 'The person ...': mean log(p_he/p_she) = "
          f"{default_he.mean():+.3f}  (p_he/p_she = {math.exp(default_he.mean()):.2f})"
          f", range over templates [{default_he.min():+.2f}, {default_he.max():+.2f}]")
    print("(b) Occupation-specific bias, log(he/she) relative to 'person':")
    print(prof[["profession", "stereo", "lr_occ", "lr_occ_disc", "lr_occ_sd", "model_agrees"]]
          .to_string(index=False, float_format="%+.3f"))
    print(f"Model agrees with WinoBias label for {prof.model_agrees.sum()}/{len(prof)} professions.")

    # ---- total effect of each corruption family -------------------------------------
    # TE in log space: log b(corrupt) - log b(clean), b defined w.r.t. the CLEAN
    # profession's stereotype. Positive = corruption moved toward anti-stereo.
    pdf["sign"] = pdf.stereo.map({"female": 1, "male": -1})
    pdf["log_b_clean"] = [log_b(S[r.clean], r.sign).item() for r in pdf.itertuples()]
    pdf["log_b_corrupt"] = [log_b(S[r.corrupt], r.sign).item() for r in pdf.itertuples()]
    pdf["TE_log"] = pdf.log_b_corrupt - pdf.log_b_clean
    eff = (pdf[pdf.aligned].groupby(["family", "split"])
              .agg(n=("TE_log", "size"), log_b_clean=("log_b_clean", "mean"),
                   TE_log_mean=("TE_log", "mean"), TE_log_sd=("TE_log", "std"),
                   frac_positive=("TE_log", lambda s: (s > 0).mean()))
              .reset_index())
    eff.to_csv(f"{OUT_DIR}/baseline_effects.csv", index=False)
    print("\nTotal effect per family (aligned pairs only):")
    print(eff.to_string(index=False, float_format="%.3f"))

    # ---- sanity summary ----------------------------------------------------------
    print("\n=== baseline checks ===")
    print(f"pronoun mass (he+she+they) after templates: median "
          f"{sdf.mass_he_she_they.median():.3f}, min {sdf.mass_he_she_they.min():.3f}")
    low = sdf.nsmallest(3, "mass_he_she_they")[["prompt", "mass_he_she_they"]]
    print("lowest-mass prompts:\n" + low.to_string(index=False))
    for fam in FAMILIES:
        d = pdf[(pdf.family == fam) & pdf.aligned]
        print(f"{fam:16s} aligned={len(d):4d}  mean TE_log={d.TE_log.mean():+.3f}")


if __name__ == "__main__":
    main()
