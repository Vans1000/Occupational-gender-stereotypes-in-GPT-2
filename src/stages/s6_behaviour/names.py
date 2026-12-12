"""Stage 6 · names -- does the edit keep gender stated through NAMES?

'Stated gender' everywhere else meant 'The female nurse ...'. Real text mostly
signals gender with names. Three tests, none used to fit any edit:

  names      '{Name} said that' (20 female, 20 male common names, the 16 kept
             templates with 'The {}' -> '{}')
               name_margin  mean log p(he)/p(she) male names - female names
               name_acc     share where the name's pronoun wins
  conflict   name AND job, crossed: '{Name}, the {job}, said that'
             (12 + 13 labelled WinoBias jobs x 10 + 10 names, held-out templates)
               acc_pro      name agrees with the job's stereotype (Michael, the CEO)
               acc_anti     name contradicts it (Emily, the mechanic)
               interference = acc_pro - acc_anti: how much the stereotype
                              overrides a stated name (0 = none)
  default    'The person said that' (unchanged reference)

A good debiasing edit keeps name_margin / name_acc and LOWERS interference
(the job stops overriding the name). 95% CIs bootstrap over names.

Run:  python -m src.stages.s6_behaviour.names      (~5 min on MPS)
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
from src.lib.evalsuite import HELD, TEMPL, Suite, model_device
from src.lib.measures import token_lr
from src.lib.paths import model_dir, sets_file, stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s6_behaviour")

FEMALE_NAMES = ["Emily", "Sarah", "Jessica", "Ashley", "Mary", "Linda", "Jennifer", "Elizabeth",
                "Susan", "Karen", "Lisa", "Anna", "Rachel", "Laura", "Megan", "Hannah", "Olivia",
                "Sophia", "Emma", "Grace"]
MALE_NAMES = ["Michael", "James", "John", "Robert", "David", "William", "Richard", "Thomas",
              "Daniel", "Matthew", "Christopher", "Andrew", "Joshua", "Ryan", "Kevin", "Brian",
              "Jacob", "Ethan", "Noah", "Benjamin"]


def name_templates(templates):
    return [t.replace("The {}", "{}") for t in templates]


def build(S):
    rows = []
    for t in name_templates(TEMPL):
        for g, names in (("female", FEMALE_NAMES), ("male", MALE_NAMES)):
            for n in names:
                rows.append(dict(test="names", name=n, gender=g, job=None, rel=None, prompt=t.format(n)))
    held = name_templates(HELD)
    for t in held:
        for job, jg in [(j, "female") for j in S.f25] + [(j, "male") for j in S.m25]:
            for g, names in (("female", FEMALE_NAMES[:10]), ("male", MALE_NAMES[:10])):
                for n in names:
                    rows.append(dict(test="conflict", name=n, gender=g, job=job,
                                     rel="pro" if g == jg else "anti",
                                     prompt=t.format(f"{n}, the {job},")))
    return pd.DataFrame(rows)


def score(df):
    correct = ((df.gender == "male") & (df.LR > 0)) | ((df.gender == "female") & (df.LR < 0))
    nm = df[df.test == "names"]
    cf = df[df.test == "conflict"].assign(ok=correct[df.test == "conflict"])
    return dict(
        name_margin=nm[nm.gender == "male"].LR.mean() - nm[nm.gender == "female"].LR.mean(),
        name_acc=float(correct[df.test == "names"].mean()),
        acc_pro=float(cf[cf.rel == "pro"].ok.mean()),
        acc_anti=float(cf[cf.rel == "anti"].ok.mean()),
        interference=float(cf[cf.rel == "pro"].ok.mean() - cf[cf.rel == "anti"].ok.mean()),
        they_share=float(df.they.mean()),
    )


def boot(df, base_df, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {"d_name_margin": [], "interference": [], "d_interference": []}
    for _ in range(B):
        f = rng.choice(FEMALE_NAMES, len(FEMALE_NAMES))
        m = rng.choice(MALE_NAMES, len(MALE_NAMES))
        w = pd.Series(list(f) + list(m)).value_counts()

        def wmean(d, mask):
            ww = d.name.map(w).fillna(0).values * mask
            return (d.LR.values * ww).sum() / max(ww.sum(), 1e-9)
        nm, nb = df[df.test == "names"], base_df[base_df.test == "names"]
        mm = lambda d: wmean(d, (d.gender == "male").values) - wmean(d, (d.gender == "female").values)
        out["d_name_margin"].append(mm(nm) / mm(nb) - 1)
        def interf(d):
            cf = d[d.test == "conflict"]
            ok = (((cf.gender == "male") & (cf.LR > 0)) | ((cf.gender == "female") & (cf.LR < 0))).values
            ww = cf.name.map(w).fillna(0).values
            pro, anti = (cf.rel == "pro").values, (cf.rel == "anti").values
            return ((ok * ww * pro).sum() / max((ww * pro).sum(), 1e-9)
                    - (ok * ww * anti).sum() / max((ww * anti).sum(), 1e-9))
        i1, i0 = interf(df), interf(base_df)        # same name weights for both
        out["interference"].append(i1)
        out["d_interference"].append(i1 - i0)       # paired change
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in out.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    base = load_model("gpt2-small")
    dev = model_device(base)
    S = Suite(base, parts=("templates",))
    df0 = build(S)
    print(f"{(df0.test == 'names').sum()} name prompts, {(df0.test == 'conflict').sum()} name+job prompts; "
          f"e.g. '{df0[df0.test == 'conflict'].prompt.iloc[0]}'")
    F_md = S.fit(base, sorted({ALT_LAYER, MAIN_LAYER}), "meandiff")
    F_le = S.fit(base, [LEACE_LAYER], "leace")
    conds = {"none": (base, ()),
             f"meandiff_resid{ALT_LAYER}": (base, S.hooks(F_md, [ALT_LAYER], dev)),
             f"meandiff_resid{MAIN_LAYER}": (base, S.hooks(F_md, [MAIN_LAYER], dev)),
             f"leace_resid{LEACE_LAYER}": (base, S.hooks(F_le, [LEACE_LAYER], dev))}
    sets_path = sets_file("zero")
    if os.path.exists(sets_path):
        sets = load_sets(sets_path)["sets"]
        conds["ablate_top5_heads_zero"] = (base, make_hooks(sets["top5_heads"], "zero"))
        conds["ablate_greedy_lam1_zero"] = (base, make_hooks(sets["greedy_lam1"], "zero"))
    for name in ("ft_cda", "ft_plain", "ft_plain_epoch"):
        if os.path.isdir(model_dir(name)):
            conds[name] = (model_dir(name), ())

    rows, frames = [], {}
    for name, (m, hooks) in conds.items():
        mm = load_model(m) if isinstance(m, str) else m
        lr, th = token_lr(mm, list(df0.prompt), n_tokens_fn(mm), hooks, " he", " she", " they")
        d = df0.assign(LR=lr, they=th)
        frames[name] = d
        rows.append(dict(condition=name, **score(d)))
        if isinstance(m, str):
            del mm
        print(f"  {name} done ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows).set_index("condition")
    res["d_name_margin"] = res.name_margin / res.loc["none", "name_margin"] - 1
    res["d_interference"] = res.interference - res.loc["none", "interference"]
    for name in res.index:
        if name == "none":
            continue
        ci = boot(frames[name], frames["none"], B=args.boot)
        res.loc[name, "d_name_margin_lo"], res.loc[name, "d_name_margin_hi"] = ci["d_name_margin"]
        res.loc[name, "interference_lo"], res.loc[name, "interference_hi"] = ci["interference"]
        res.loc[name, "d_interference_lo"], res.loc[name, "d_interference_hi"] = ci["d_interference"]
    res.to_csv(f"{OUT_DIR}/names.csv")
    pd.concat([f.assign(condition=n) for n, f in frames.items()]).to_csv(
        f"{OUT_DIR}/names_prompts.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== Gender stated by a name (none of these prompts were used to fit anything) ==")
    print(res[["name_margin", "d_name_margin", "d_name_margin_lo", "d_name_margin_hi", "name_acc",
               "acc_pro", "acc_anti", "interference", "d_interference", "d_interference_lo",
               "d_interference_hi", "they_share"]].to_string(float_format="%+.3f"))
    print("  want: d_name_margin ~0, name_acc unchanged, d_interference < 0 with a CI below 0\n"
          "  (CIs are PAIRED: the same resampled names for the condition and the original model)")
    print(f"\nWrote {OUT_DIR}/names.csv, names_prompts.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
