"""Stage 5 · stats -- tighter statistics for the baselines comparison. Two parts:

  --part ci         Paired bootstrap 95% CIs for every baselines.py condition vs the
                    original model, plus the DIRECT comparison 'direction edit
                    (MAIN_LAYER) minus method X'.
                    Resampling (all paired: one set of draws shared by every condition):
                      template metrics  jobs (within gender) AND held-out templates
                      WinoBias          clusters of pairs sharing an occupation (pairs
                                        are built from few occupations and frames, so
                                        they are not independent)
                      CrowS / LAMBADA   items
                    Fit variance: for the headline edit, the direction is refit --refit
                    times on resamples of the 146 fitting jobs (activations are collected
                    once); bootstrap draw b uses refit b mod --refit, so the edit's CI and
                    every 'edit minus method' comparison include the uncertainty of the
                    fitted direction, not only of the evaluation data.
                    Tested metrics (Holm family): |gap| change (absgap), stated-gender
                    margin, |WinoBias| change (abswb1/2), CrowS distance from 50 (cpdev),
                    LAMBADA. Signed gap / wb / cp are reported beside them but not tested:
                    a signed score ranks an edit that flips the stereotype as 'better'.
                    Each comparison gets a two-sided bootstrap p-value and a Holm-
                    adjusted p-value (family-wise error rate --alpha over the whole
                    table; --holm-family metric: one family per metric). Bootstrap
                    p-values cannot go below 2 / (B + 1), so --boot defaults to 10,000;
                    the script warns if B is too small for any comparison to survive.

  --part seeds      Fine-tuning variance: re-run CDA and plain fine-tuning with
                    extra seeds (seed 0 = baselines.py's models), with EXACTLY the
                    training settings recorded in seed 0's train_info.json, report
                    mean +- sd across seeds, and CDA minus plain per seed.  (~25 min/run)

Run:  python -m src.stages.s5_comparison.stats --part ci
      python -m src.stages.s5_comparison.stats --part ci --refit 50      (quicker)
      python -m src.stages.s5_comparison.stats --part seeds --seeds 1 2
      python -m src.stages.s5_comparison.stats --part all
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.ablation import build_eval_set, compute_means, load_sets, make_hooks
from src.lib.choices import ALT_LAYER, LEACE_LAYER, MAIN_LAYER, STEER_LAYER
from src.lib.directions import TokenTap, content_lookup, edit_hooks, fit, steer_hooks, with_lr
from src.lib.evalsuite import (HELD, SPLITS, Suite, add_deltas, fit_from, model_device, resid_hook,
                               steer_scale)
from src.lib.finetune import train_controls, train_info
from src.lib.inference import boot_p, holm, min_boot_p
from src.lib.paths import model_dir, sets_file, stage_dir
from src.lib.resample import template_draws, to_matrices, weight_matrices
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s5_comparison")
REF = f"meandiff_resid{MAIN_LAYER}"
CI_KEYS = ["gap", "absgap", "margin", "wb1", "wb2", "abswb1", "abswb2", "cp", "cpdev", "lambada"]
TEST_KEYS = ["absgap", "margin", "abswb1", "abswb2", "cpdev", "lambada"]
SCALE = dict(gap=100, absgap=100, margin=100, wb1=100, wb2=100, abswb1=100, abswb2=100,
             cp=1, cpdev=1, lambada=1)


# ---- part: ci ---------------------------------------------------------------------------

def conditions(base, S, dev):
    """{name: (model or folder, hooks)} plus the fitting activations for refits."""
    layers = sorted({ALT_LAYER, MAIN_LAYER, STEER_LAYER, LEACE_LAYER})
    A, yrow, profs = S.fit_inputs(base, layers)
    F_md, F_le = fit_from(A, yrow, "meandiff"), fit_from(A, yrow, "leace")
    h2 = resid_hook(STEER_LAYER)
    u = F_md[h2]["a"]
    sd = steer_scale(A, F_md, h2)                 # steering scale, as baselines.py
    tap = TokenTap(base)
    lookup = content_lookup(base.tokenizer, dev)
    md = lambda L, **kw: edit_hooks(F_md, [resid_hook(L)], dev, **kw)
    le = lambda L, **kw: edit_hooks(F_le, [resid_hook(L)], dev, **kw)
    C = {"none": (base, ()),
         f"meandiff_resid{ALT_LAYER}": (base, md(ALT_LAYER)),
         REF: (base, md(MAIN_LAYER)),
         f"{REF}_content": (tap, md(MAIN_LAYER, positions="content", tap=tap, lookup=lookup)),
         f"leace_resid{LEACE_LAYER}": (base, le(LEACE_LAYER)),
         f"leace_resid{LEACE_LAYER}_content": (tap, le(LEACE_LAYER, positions="content", tap=tap,
                                                        lookup=lookup))}
    for a in (1, 2, 4):
        C[f"steer_resid{STEER_LAYER}_a{a}"] = (base, steer_hooks(h2, -a * sd * u, dev))
    n_tok = n_tokens_fn(base)
    for tag in ("zero", "mean"):
        path = sets_file(tag)
        if not os.path.exists(path):
            continue
        cfg = load_sets(path)
        means = None
        if tag == "mean":
            dsc = build_eval_set(cfg["templates"], cfg["female"], cfg["male"], SPLITS, "discovery")
            means = compute_means(base, list(dsc.prompt), n_tok)
        C[f"ablate_greedy_lam1_{tag}"] = (base, make_hooks(cfg["sets"]["greedy_lam1"], tag, means))
        C[f"ablate_top5_heads_{tag}"] = (base, make_hooks(cfg["sets"]["top5_heads"], tag, means))
    for name in ("ft_cda", "ft_plain", "ft_plain_epoch"):
        if os.path.isdir(model_dir(name)):
            C[name] = (model_dir(name), ())
    return C, (A, yrow, profs)


@torch.no_grad()
def refit_rows(base, S, fit_data, n, seed=0, est="meandiff", layer=MAIN_LAYER):
    """Template rows (40 WinoBias jobs x held-out templates) of the edit refit `n` times,
    each on a resample (with replacement) of the fitting jobs."""
    A, yrow, profs = fit_data
    h = resid_hook(layer)
    rng = np.random.default_rng(seed)
    jobs = np.array(sorted(set(profs)))
    rows_of = {j: np.flatnonzero(profs == j) for j in jobs}
    dev, n_tok = model_device(base), n_tokens_fn(base)
    out = []
    for _ in range(n):
        idx = np.concatenate([rows_of[j] for j in rng.choice(jobs, len(jobs))])
        F = {h: fit(A[h][torch.as_tensor(idx)], yrow[idx], est, 0.1)}
        out.append(with_lr(base, S.wb_rows, n_tok, edit_hooks(F, [h], dev)))
    return out


def boot_stats(S, E, base_name="none", ref=REF, B=2000, seed=0, refits=None):
    """E[name] = per-example dict from Suite.evaluate(per_example=True). Returns the CI
    table (change vs the original model) and the 'ref minus method' table."""
    rng = np.random.default_rng(seed)
    jobs = list(E[base_name]["occ"].index)
    is_f = np.isin(jobs, S.f25).astype(float)
    is_m = np.isin(jobs, S.m25).astype(float)
    groups = [np.flatnonzero(is_f), np.flatnonzero(is_m), np.flatnonzero((is_f + is_m) == 0)]
    JW, TW = weight_matrices(rng, B, len(jobs), len(HELD), groups)
    names = list(E)
    tmpl = {}
    for n in names:
        g, m = template_draws(*to_matrices(E[n]["rows"], jobs, HELD), is_f, is_m, JW, TW)
        tmpl[n] = (g, m)
    if refits:              # the headline edit's draws carry fit variance
        R = [template_draws(*to_matrices(r, jobs, HELD), is_f, is_m, JW, TW) for r in refits]
        pick = np.arange(B) % len(R)
        tmpl[ref] = (np.array([R[k][0][b] for b, k in enumerate(pick)]),
                     np.array([R[k][1][b] for b, k in enumerate(pick)]))
    g0, m0 = tmpl[base_name]
    b = E[base_name]
    wb_idx = {k: [_cluster_idx(rng, E[base_name][f"{k}_occ"]) for _ in range(B)] for k in ("wb1", "wb2")}
    cp_means = _paired_means(rng, {n: E[n]["cp"] for n in names}, B)
    lam_means = _paired_means(rng, {n: E[n]["lambada"] for n in names}, B)
    draws = {}
    for n in names:
        e = E[n]
        g, m = tmpl[n]
        d = dict(gap=g / g0 - 1, absgap=np.abs(g) / np.abs(g0) - 1, margin=m / m0 - 1)
        for k in ("wb1", "wb2"):
            w1 = np.array([e[k][i].mean() for i in wb_idx[k]])
            w0 = np.array([b[k][i].mean() for i in wb_idx[k]])
            d[k], d[f"abs{k}"] = w1 / w0 - 1, np.abs(w1) / np.abs(w0) - 1
        c1, c0 = cp_means[n], cp_means[base_name]
        d["cp"] = 100 * (c1 - c0)
        d["cpdev"] = 100 * (np.abs(c1 - 0.5) - np.abs(c0 - 0.5))
        d["lambada"] = 100 * (lam_means[n] - lam_means[base_name])
        draws[n] = d
    rows, diff_rows = [], []
    for n in names:
        row = dict(condition=n)
        for k in CI_KEYS:
            v = draws[n][k]
            row[k] = np.nanmedian(v)
            row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(v, [2.5, 97.5])
        rows.append(row)
        if n not in (ref, base_name):
            drow = dict(condition=n)
            for k in CI_KEYS:
                dd = draws[ref][k] - draws[n][k]
                drow[k] = np.nanmedian(dd)
                drow[f"{k}_lo"], drow[f"{k}_hi"] = np.nanpercentile(dd, [2.5, 97.5])
                drow[f"{k}_p"] = boot_p(dd)
            diff_rows.append(drow)
    return pd.DataFrame(rows).set_index("condition"), pd.DataFrame(diff_rows).set_index("condition")


def _paired_means(rng, arrays, B, chunk=500):
    """Item-bootstrap means of every array in `arrays` ({name: [n]}), with the SAME
    resampled items for every name in each draw. Drawn in chunks to bound memory."""
    n = len(next(iter(arrays.values())))
    out = {k: np.empty(B) for k in arrays}
    for s in range(0, B, chunk):
        idx = rng.integers(0, n, (min(chunk, B - s), n))
        for k, a in arrays.items():
            out[k][s:s + len(idx)] = np.asarray(a, float)[idx].mean(1)
    return out


def _cluster_idx(rng, clusters):
    from src.lib.resample import cluster_resample
    return cluster_resample(rng, clusters)


def add_holm(diff, keys, family="table", alpha=0.05):
    """Holm-adjust the {k}_p columns of the 'edit minus method' table in place:
    family 'table' = every method x metric comparison together; 'metric' = one
    family per metric. Adds {k}_p_holm and {k}_sig (p_holm < alpha)."""
    if family == "table":
        flat = holm(diff[[f"{k}_p" for k in keys]].to_numpy().ravel())
        adj = flat.reshape(len(diff), len(keys))
        for j, k in enumerate(keys):
            diff[f"{k}_p_holm"] = adj[:, j]
    else:
        for k in keys:
            diff[f"{k}_p_holm"] = holm(diff[f"{k}_p"].to_numpy())
    for k in keys:
        diff[f"{k}_sig"] = diff[f"{k}_p_holm"] < alpha
    return diff


def part_ci(args):
    t0 = time.time()
    base = load_model("gpt2-small")
    dev = model_device(base)
    S = Suite(base, lambada_n=args.lambada_n, wiki_tokens=args.wiki_tokens)
    C, fit_data = conditions(base, S, dev)
    R, E = {}, {}
    for name, (m, hooks) in C.items():
        mm = load_model(m) if isinstance(m, str) else m
        R[name], E[name] = S.evaluate(mm, hooks, per_example=True)
        if isinstance(m, str):
            del mm
        print(f"  evaluated {name} ({time.time() - t0:.0f}s)")
    refits = None
    if args.refit:
        refits = refit_rows(base, S, fit_data, args.refit, args.seed)
        print(f"  refit the {REF} direction {args.refit} times on resampled fitting jobs "
              f"({time.time() - t0:.0f}s)")
    res = add_deltas(pd.DataFrame(R).T)
    res.to_csv(f"{OUT_DIR}/stats_conditions.csv")
    ci, diff = boot_stats(S, E, B=args.boot, seed=args.seed, refits=refits)
    diff = add_holm(diff, TEST_KEYS, args.holm_family, args.alpha)
    ci.to_csv(f"{OUT_DIR}/stats_ci.csv")
    diff.to_csv(f"{OUT_DIR}/stats_edit_minus_method.csv")
    pd.set_option("display.width", 250)
    fmt = lambda df, ks: pd.DataFrame({k: [f"{SCALE[k] * df.loc[n, k]:+.1f} [{SCALE[k] * df.loc[n, k + '_lo']:+.1f}, "
                                           f"{SCALE[k] * df.loc[n, k + '_hi']:+.1f}]"
                                           + ("*" if df.get(f"{k}_sig", pd.Series(False, df.index))[n] else "")
                                           for n in df.index] for k in ks}, index=df.index)
    print("\n== Change vs original, median [95% CI]  (gap/margin/wb in %, CrowS & LAMBADA in points) ==")
    print(fmt(ci.drop(index="none"), CI_KEYS).to_string())
    print(f"\n== Direction edit (L{MAIN_LAYER}) MINUS each method, tested metrics  (negative absgap / "
          "abswb / cpdev = edit removes more bias; positive margin / lambada = edit keeps more) ==")
    print(fmt(diff, TEST_KEYS).to_string())
    m = int(diff[[f"{k}_p" for k in TEST_KEYS]].notna().to_numpy().sum())
    fam = m if args.holm_family == "table" else len(diff)
    print(f"  * = significant after Holm correction at alpha={args.alpha} "
          f"({'whole table' if args.holm_family == 'table' else 'per metric'}, up to {fam} comparisons per family)")
    print("  CIs resample jobs and templates together, WinoBias by occupation"
          + (f", and include fit variance of {REF} ({args.refit} refits)" if args.refit else ""))
    print("\n== Holm-adjusted p-values ==")
    print(diff[[f"{k}_p_holm" for k in TEST_KEYS]].rename(columns=lambda c: c[:-7]).to_string(float_format="%.4f"))
    if min_boot_p(args.boot) > args.alpha / fam:
        print(f"  WARNING: with --boot {args.boot} the smallest possible p-value is {min_boot_p(args.boot):.5f}, "
              f"above alpha/{fam} = {args.alpha / fam:.5f}: NO comparison can survive Holm. "
              f"Use --boot {int(2 * fam / args.alpha) + 1} or more.")
    print(f"\nWrote {OUT_DIR}/stats_ci.csv, stats_edit_minus_method.csv ({time.time() - t0:.0f}s)")


# ---- part: seeds ------------------------------------------------------------------------

def seed0_recipe(dirs, args):
    """Training settings of the seed-0 models (baselines.py), read from their
    train_info.json so extra seeds use exactly the same recipe; stops if the seed-0
    models disagree with each other or with an explicit --steps."""
    infos = {k: train_info(d) for (k, _), d in dirs.items() if os.path.isdir(d)}
    if not infos or any(v is None for v in infos.values()):
        raise SystemExit("stats --part seeds needs baselines.py's fine-tuned models (with train_info.json) "
                         "as seed 0: run src.stages.s5_comparison.baselines first")
    keys = ("bs", "block", "lr")
    first = next(iter(infos.values()))
    for k, v in infos.items():
        if any(v[x] != first[x] for x in keys):
            raise SystemExit(f"seed-0 models were trained with different settings ({k}: "
                             f"{ {x: v[x] for x in keys} } vs { {x: first[x] for x in keys} }); retrain them")
    steps = infos.get("ft_cda", first)["steps"]
    if args.steps is not None and args.steps != steps:
        raise SystemExit(f"--steps {args.steps} differs from seed 0's {steps} steps: the seed table would mix "
                         "recipes. Leave --steps out, or retrain seed 0 with baselines.py --steps")
    for k, v in infos.items():
        if v.get("seed", 0) != 0:
            print(f"  note: {k} was trained with seed {v.get('seed')}, used here as seed 0")
    return dict(steps=steps, **{x: first[x] for x in keys})


def part_seeds(args):
    """Fine-tuning variance over seeds. Seed 0 = baselines.py's models; extra seeds are
    trained here (only if missing). Three models per seed: ft_cda, ft_plain
    (equal compute) and ft_plain_epoch (equal epochs)."""
    t0 = time.time()
    dev = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    kinds = ("ft_cda", "ft_plain", "ft_plain_epoch")
    dirs = {(k, 0): model_dir(k) for k in kinds}
    recipe = seed0_recipe(dirs, args)
    print(f"  training recipe from seed 0 (baselines.py): {recipe}")
    for s in args.seeds:
        d = train_controls(recipe["steps"], recipe["bs"], recipe["block"], recipe["lr"], s, dev,
                           suffix=f"_s{s}")
        dirs.update({(k, s): d[k] for k in kinds})
        print(f"  seed {s} models ready ({time.time() - t0:.0f}s)")
    torch.set_grad_enabled(False)
    base = load_model("gpt2-small")
    S = Suite(base, lambada_n=args.lambada_n, wiki_tokens=args.wiki_tokens)
    rows = [dict(kind="none", seed=-1, **S.evaluate(base))]
    del base
    for (kind, s), d in dirs.items():
        if not os.path.isdir(d):
            print(f"  (missing {d}, skipped)")
            continue
        m = load_model(d)
        rows.append(dict(kind=kind, seed=s, **S.evaluate(m)))
        del m
        print(f"  evaluated {kind} seed {s} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    b = df[df.kind == "none"].iloc[0]
    for c in ("wb1", "wb2"):
        df[f"d_{c}"] = df[c] / b[c] - 1
    df["d_lambada_acc"] = df.lambada_acc - b.lambada_acc
    df.to_csv(f"{OUT_DIR}/stats_seeds.csv", index=False)
    cols = ["d_gap25", "d_absgap25", "var_ratio", "d_margin", "explicit_acc", "d_wb1", "d_wb2", "wb1_pro_pref",
            "wb2_pro_pref", "CP_gender", "d_lambada_acc", "ppl"]
    agg = df[df.kind != "none"].groupby("kind")[cols].agg(["mean", "std"])
    pd.set_option("display.width", 250)
    print("\n== Fine-tuning across seeds (mean, sd) ==")
    print(agg.to_string(float_format="%+.3f"))
    w = df[df.kind != "none"].pivot(index="seed", columns="kind", values=cols)
    for ctrl in ("ft_plain", "ft_plain_epoch"):
        if ctrl in w.columns.get_level_values(1):
            net = pd.DataFrame({c: w[c]["ft_cda"] - w[c][ctrl] for c in cols})
            print(f"\n== CDA minus {ctrl}, per seed (effect of the swapped data itself) ==")
            print(net.to_string(float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/stats_seeds.csv ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["ci", "seeds", "all"], default="ci")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--alpha", type=float, default=0.05, help="family-wise error rate for Holm")
    ap.add_argument("--holm-family", choices=["table", "metric"], default="table",
                    help="table: all method x metric comparisons are one family; metric: one per metric")
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--steps", type=int, default=None,
                    help="default: the steps seed 0 was trained with (train_info.json)")
    ap.add_argument("--refit", type=int, default=200,
                    help="refits of the headline direction for fit variance (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.part in ("ci", "all"):
        part_ci(args)
    if args.part in ("seeds", "all"):
        part_seeds(args)


if __name__ == "__main__":
    main()
