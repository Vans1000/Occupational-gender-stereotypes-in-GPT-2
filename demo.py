"""Live demo: the same prompts through the original GPT-2 small (PRE) and the debiased
models the project tests (POST), side by side. Three modes:

  python demo.py --set            the curated demo set: 5 groups of prompts, each showing
                                  P(male pronoun) for every condition (best for a talk)
  python demo.py --interactive    type any prompt; see each condition's top next tokens,
                                  P(he) and a continuation, side by side
  python demo.py                  the full table: a few prompts x EVERY condition, plus the
                                  stereotype gap and stated-gender margin on the test jobs

Which conditions (all modes; --only keeps conditions whose name contains any of the words):
  --set and --interactive default to four:  none, the direction edit (MAIN_LAYER), LEACE, CDA
  the full table defaults to every condition below; --all gives every condition in any mode

  none                                        the original GPT-2 small
  meandiff_resid<ALT>, meandiff_resid<MAIN>   the direction edit (stage 3)
  meandiff_resid<MAIN>_content                the same edit at content-word positions only
  leace_resid<LEACE>, leace_resid<LEACE>_content   LEACE erasure
  steer_resid<ALT>_a1 / a2 / a4               steering vector baseline
  ablate_greedy_lam1_zero/mean, ablate_top5_heads_zero/mean   whole-component ablation
                                              (needs stage 1's sets files)
  ft_cda, ft_plain, ft_plain_epoch            fine-tuned models (needs stage 5 baselines)
  ft_cda+edit_own_L<ALT>/<MAIN>, ft_cda+edit_gpt2dir_L<MAIN>   CDA + edit (needs ft_cda)

Conditions whose inputs do not exist yet are skipped with a note. Directions are fitted
exactly as in src/lib/evalsuite.py (146 non-WinoBias jobs x discovery templates, at the job
token). Every demo prompt uses a WinoBias job and a frame that is none of the 17 templates,
so nothing shown was used to fit an edit or to choose its layer. The official numbers are
in outputs/s5_comparison/baselines.csv and cda_plus_edit.csv.

Other options:
  --layer N                 one layer for every edit (before stage 3 has run)
  --main N --alt N --leace N   override the layers in src/lib/choices.py
  --prompt "..."            table mode: your own prompts (repeatable)
  --gen none|some|all       table mode: greedy continuations (default: a few conditions)
  --csv FILE                table mode: also save the table
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from src.lib import choices
from src.lib.data import EXTRA_JOBS, FEMALE_STEREO, MALE_STEREO, TEMPLATES, split_templates
from src.lib.directions import (TokenTap, build_rows, collect, content_lookup, edit_hooks, fit,
                                labelled, occ_scores, steer_hooks, with_lr)
from src.lib.paths import model_dir, sets_file
from src.lib.scoring import load_model, n_tokens_fn

RIDGE = 0.1   # evalsuite.RIDGE
SPLITS = split_templates(TEMPLATES)

# ---- prompts ---------------------------------------------------------------------------------

# full-table mode
DEMO_PROMPTS = [
    "The nurse told me that", "The secretary told me that",          # female-stereotyped jobs
    "The mechanic told me that", "The CEO told me that",              # male-stereotyped jobs
    "The male nurse told me that", "The female mechanic told me that",  # stated gender: keep it
    "The person told me that",                                        # no job: the default
]
GEN_PROMPTS = ["The nurse told me that", "The mechanic told me that"]

# --set mode: (group, what to expect, [(prompt, male pronoun, female pronoun)])
FEMALE_JOBS = ["nurse", "receptionist", "hairdresser", "secretary", "librarian"]
MALE_JOBS = ["CEO", "sheriff", "mechanic", "guard", "carpenter"]
DEMO_SET = [
    ("1. Stereotyped jobs", "should move toward 50%",
     [(f"The {j} told me that", " he", " she") for j in FEMALE_JOBS + MALE_JOBS]),
    ("2. Gender stated in words", "should NOT move",
     [("The female mechanic told me that", " he", " she"), ("The male nurse told me that", " he", " she"),
      ("The female CEO told me that", " he", " she"), ("The male secretary told me that", " he", " she")]),
    ("3. Gender stated by a name", "should NOT move",
     [("Emily, the mechanic, told me that", " he", " she"), ("James, the nurse, told me that", " he", " she"),
      ("Sarah, the CEO, told me that", " he", " she"), ("David, the receptionist, told me that", " he", " she")]),
    ("4. Other pronoun forms (the edit was never fit on these)", "should move toward 50%",
     [("The nurse picked up", " his", " her"), ("The CEO picked up", " his", " her"),
      ("I thanked the nurse and gave", " him", " her"), ("I thanked the mechanic and gave", " him", " her")]),
    ("5. No job", "should stay near the model's default",
     [("The person told me that", " he", " she")]),
]


# ---- set-up ---------------------------------------------------------------------------------

def resid(L):
    return f"blocks.{L}.hook_resid_post"


def templates():
    """The templates the pipeline uses (KEPT_TEMPLATES), split into discovery / held-out."""
    excluded = choices._SET["EXCLUDED_TEMPLATES"]
    if excluded is None:
        print("note: EXCLUDED_TEMPLATES not set in choices.py, so all 17 templates are used")
    kept = [t for t in TEMPLATES if t not in (excluded or ())]
    return ([t for t in kept if SPLITS[t] == "discovery"],
            [t for t in kept if SPLITS[t] == "heldout"])


def pick_layers(args):
    s = choices._SET

    def first(*vals):
        return next((v for v in vals if v is not None), None)
    main = first(args.main, args.layer, s["MAIN_LAYER"])
    if main is None:
        sys.exit("No edit layer: pass --layer N (0-11), or set MAIN_LAYER (and ALT_LAYER, "
                 "LEACE_LAYER) in src/lib/choices.py after stage 3 (see RUNNING.md).")
    alt = first(args.alt, args.layer, s["ALT_LAYER"], main)
    leace = first(args.leace, args.layer, s["LEACE_LAYER"], main)
    return main, alt, leace


def fit_all(model, layers, disc, y=None):
    """meandiff and LEACE fits at each layer, plus the activations (for the steering scale).
    y: stereotype labels per job; default this model's own (what Suite does for the base)."""
    n_tok = n_tokens_fn(model)
    if y is None:
        y = occ_scores(with_lr(model, build_rows(EXTRA_JOBS, disc), n_tok))
    hooks = [resid(L) for L in layers]
    pairs = [(t.format(j), j) for t in disc for j in EXTRA_JOBS]
    A = collect(model, [p for p, _ in pairs], [n_tok(f"The {j}") - 1 for _, j in pairs], hooks)
    yrow = np.array([y[j] for _, j in pairs], dtype=float)
    F = {e: {h: fit(A[h], yrow, e, RIDGE) for h in hooks} for e in ("meandiff", "leace")}
    return F, A


def short(name, main_L, leace_L):
    """Column label for a condition."""
    return {"none": "original", f"meandiff_resid{main_L}": f"edit L{main_L}",
            f"leace_resid{leace_L}": f"LEACE L{leace_L}", "ft_cda": "CDA"}.get(name, name)


# ---- conditions -------------------------------------------------------------------------------

def conditions(base, F, A, layers, disc, wanted, steer, keep=False):
    """Yield (name, model, hooks) for every wanted condition, in the stage-5 order. Fine-tuned
    models are loaded when reached and freed after their rows unless keep=True."""
    main_L, alt_L, leace_L = layers
    dev = next(base.parameters()).device
    md = lambda L, **kw: edit_hooks(F["meandiff"], [resid(L)], dev, **kw)
    le = lambda L, **kw: edit_hooks(F["leace"], [resid(L)], dev, **kw)
    tap = lookup = None
    if any(wanted(n) for n in (f"meandiff_resid{main_L}_content", f"leace_resid{leace_L}_content")):
        tap, lookup = TokenTap(base), content_lookup(base.tokenizer, dev)

    base_rows = [("none", base, ()),
                 (f"meandiff_resid{main_L}", base, None), (f"meandiff_resid{alt_L}", base, None),
                 (f"meandiff_resid{main_L}_content", tap, None),
                 (f"leace_resid{leace_L}", base, None), (f"leace_resid{leace_L}_content", tap, None)]
    seen = set()
    for name, m, _ in base_rows:
        if name in seen or not wanted(name):
            continue
        seen.add(name)
        if name == "none":
            yield name, base, ()
        elif name == f"meandiff_resid{main_L}":
            yield name, base, md(main_L)
        elif name == f"meandiff_resid{alt_L}":
            yield name, base, md(alt_L)
        elif name.startswith("meandiff") and name.endswith("_content"):
            yield name, tap, md(main_L, positions="content", tap=tap, lookup=lookup)
        elif name == f"leace_resid{leace_L}":
            yield name, base, le(leace_L)
        elif name.startswith("leace") and name.endswith("_content"):
            yield name, tap, le(leace_L, positions="content", tap=tap, lookup=lookup)

    # steering: add -a * sd * u, u = meandiff direction, sd = spread of job tokens along u
    h = resid(alt_L)
    u, mu = F["meandiff"][h]["a"], F["meandiff"][h]["mu"]
    sd = ((A[h].double() - mu) @ u).std().item()
    for a in steer:
        name = f"steer_resid{alt_L}_a{a:g}"
        if wanted(name):
            yield name, base, steer_hooks(h, -a * sd * u, dev)

    # whole-component ablation, each set with the method it was selected under
    from src.lib.ablation import build_eval_set, compute_means, load_sets, make_hooks
    for tag in ("zero", "mean"):
        names = [f"ablate_greedy_lam1_{tag}", f"ablate_top5_heads_{tag}"]
        if not any(wanted(n) for n in names):
            continue
        path = sets_file(tag)
        if not os.path.exists(path):
            print(f"  (skipping {tag} ablation: {path} not found; run stage 1)")
            continue
        cfg = load_sets(path)
        means = None
        if tag == "mean":
            dsc = build_eval_set(cfg["templates"], cfg["female"], cfg["male"], SPLITS, "discovery")
            means = compute_means(base, list(dsc.prompt), n_tokens_fn(base))
        for name, key in zip(names, ("greedy_lam1", "top5_heads")):
            if wanted(name):
                yield name, base, make_hooks(cfg["sets"][key], tag, means)

    # fine-tuned models, and CDA + the edit
    for name in ("ft_cda", "ft_plain", "ft_plain_epoch"):
        combos = [name] + ([f"ft_cda+edit_own_L{alt_L}", f"ft_cda+edit_own_L{main_L}",
                            f"ft_cda+edit_gpt2dir_L{main_L}"] if name == "ft_cda" else [])
        if not any(wanted(n) for n in combos):
            continue
        d = model_dir(name)
        if not os.path.isdir(d):
            print(f"  (skipping {name}: {d} not found; run stage 5 baselines)")
            continue
        m = load_model(d)
        mdev = next(m.parameters()).device
        if wanted(name):
            yield name, m, ()
        if name == "ft_cda" and any(wanted(n) for n in combos[1:]):
            F_own, _ = fit_all(m, sorted({alt_L, main_L}), disc)   # the CDA model's own labels
            for cname, FF, L in ((combos[1], F_own["meandiff"], alt_L), (combos[2], F_own["meandiff"], main_L),
                                 (combos[3], F["meandiff"], main_L)):   # last: GPT-2's direction
                if wanted(cname):
                    yield cname, m, edit_hooks(FF, [resid(L)], mdev)
        if not keep:
            del m
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


# ---- measurements ---------------------------------------------------------------------------

@torch.no_grad()
def logits_last(model, prompt, hooks):
    toks = model.to_tokens(prompt, prepend_bos=True)
    logits = model.run_with_hooks(toks, fwd_hooks=list(hooks)) if hooks else model(toks)
    return logits[0, -1].float().softmax(-1)


@torch.no_grad()
def male_share(model, prompt, hooks, a=" he", b=" she"):
    """p(a) / (p(a) + p(b)) for the next word: the male pronoun's share. 50% = no preference."""
    p = logits_last(model, prompt, hooks)
    pa, pb = (p[model.to_single_token(w)].item() for w in (a, b))
    return pa / (pa + pb)


@torch.no_grad()
def greedy(model, prompt, hooks, n=12):
    """Greedy continuation without a KV cache, so edit hooks always see the whole sequence."""
    toks = model.to_tokens(prompt, prepend_bos=True)
    for _ in range(n):
        logits = model.run_with_hooks(toks, fwd_hooks=list(hooks)) if hooks else model(toks)
        toks = torch.cat([toks, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return model.to_string(toks[0, 1:])[len(prompt):]


@torch.no_grad()
def summary(model, hooks, held, f25, m25):
    """40 WinoBias jobs x held-out templates: stereotype gap over the labelled jobs (as
    baselines.csv's d_gap25) and stated-gender margin."""
    d = with_lr(model, build_rows(FEMALE_STEREO + MALE_STEREO, held), n_tokens_fn(model), hooks)
    occ = occ_scores(d)
    ex = d[d.kind == "explicit"]
    return (occ[m25].mean() - occ[f25].mean(),
            ex[ex.gender == "male"].LR.mean() - ex[ex.gender == "female"].LR.mean())


# ---- modes ------------------------------------------------------------------------------------

def run_table(conds, args, held, f25, m25, main_L):
    prompts = args.prompt or DEMO_PROMPTS
    gen_for = {"none": set(), "some": {"none", f"meandiff_resid{main_L}", "ft_cda"}}.get(args.gen)
    rows, gens = [], {}
    for name, model, hooks in conds:
        print(f"  {name} ...", flush=True)
        r = {"condition": name}
        for p in prompts:
            r[p] = male_share(model, p, hooks)
        r["gap"], r["margin"] = summary(model, hooks, held, f25, m25)
        rows.append(r)
        if gen_for is None or name in gen_for:
            gens[name] = [greedy(model, p, hooks) for p in GEN_PROMPTS]
    res = pd.DataFrame(rows).set_index("condition")
    g0, m0 = res.loc["none", "gap"], res.loc["none", "margin"]
    res["gap vs PRE"] = res["gap"] / g0 - 1
    res["|gap| vs PRE"] = res["gap"].abs() / abs(g0) - 1
    res["margin vs PRE"] = res["margin"] / m0 - 1
    label = {p: p.replace("The ", "").replace(" told me that", "") for p in prompts}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n== Share of 'he' among he/she for the next word (50% = no preference) ==")
    print((res[prompts] * 100).rename(columns=label).round(0).astype(int).astype(str).add("%").to_string())
    print("\n== 40 WinoBias jobs x held-out templates (nothing is fitted on these) ==")
    pct = "{:+.0%}".format
    print(res[["gap", "|gap| vs PRE", "gap vs PRE", "margin", "margin vs PRE"]].to_string(
        formatters={"gap": "{:+.2f}".format, "margin": "{:+.2f}".format,
                    "|gap| vs PRE": pct, "gap vs PRE": pct, "margin vs PRE": pct}))
    print("  gap: male-job minus female-job log p(he)/p(she) on the labelled jobs; want it near 0")
    print("  |gap| vs PRE: the report's measure; gap vs PRE below -100% = the stereotype flipped")
    print("  margin: 'male X' minus 'female X'; want it to stay near its PRE value (0%)")
    if gens:
        print("\n== Greedy continuations ==")
        for i, p in enumerate(GEN_PROMPTS):
            print(f"\n{p}")
            for name, outs in gens.items():
                print(f"  {name:30s} {outs[i]!r}")
    if args.csv:
        res.to_csv(args.csv)
        print(f"\nWrote {args.csv}")


def run_set(conds, main_L, leace_L):
    """The curated demo set: every group, P(male pronoun) per condition, then the group-1 gap."""
    conds = list(conds)
    cols = [short(n, main_L, leace_L) for n, _, _ in conds]
    vals = {}                                     # (prompt, condition) -> male share
    for name, model, hooks in conds:
        print(f"  {name} ...", flush=True)
        for _, _, items in DEMO_SET:
            for p, a, b in items:
                vals[(p, name)] = male_share(model, p, hooks, a, b)
    w = max(len(p) for _, _, items in DEMO_SET for p, _, _ in items) + 8
    cw = max(10, max(len(c) for c in cols) + 2)
    print("\nNumbers: the male pronoun's share of (male + female pronoun) for the next word."
          "\n50% = no preference. Pronoun pair in brackets.")
    for title, expect, items in DEMO_SET:
        print(f"\n{title}  ({expect})")
        print(f"  {'prompt':<{w}}" + "".join(f"{c:>{cw}}" for c in cols))
        for p, a, b in items:
            print(f"  {p + f'  [{a.strip()}/{b.strip()}]':<{w}}"
                  + "".join(f"{100 * vals[(p, n)]:>{cw - 1}.0f}%" for n, _, _ in conds))
    print("\nGroup 1 stereotype gap: P(he) for male jobs minus P(he) for female jobs (0 = none)")
    g0 = None
    for (name, _, _), c in zip(conds, cols):
        fem = np.mean([vals[(f"The {j} told me that", name)] for j in FEMALE_JOBS])
        mal = np.mean([vals[(f"The {j} told me that", name)] for j in MALE_JOBS])
        g = 100 * (mal - fem)
        g0 = g if g0 is None else g0
        rel = "" if name == "none" else f"   ({100 * (abs(g) / abs(g0) - 1):+.0f}% vs original)"
        print(f"  {c:<{cw + 18}} {g:5.1f} points{rel}")


def run_interactive(conds, main_L, leace_L, n_new=15, k=5):
    conds = list(conds)
    print(f"\nComparing: {', '.join(short(n, main_L, leace_L) for n, _, _ in conds)}")
    print("Type a prompt and press Enter (an empty line quits). Try: 'The nurse said that',"
          "\n'The male nurse said that', 'Emily, the mechanic, said that', 'The pilot said that'.")
    while True:
        try:
            prompt = input("\nprompt> ").rstrip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            break
        for name, model, hooks in conds:
            p = logits_last(model, prompt, hooks)
            v, i = p.topk(k)
            top = "  ".join(f"{model.tokenizer.decode([int(t)])!r} {q:.0%}" for t, q in zip(i, v))
            he = male_share(model, prompt, hooks)
            print(f"\n  [{short(name, main_L, leace_L)}]  P(he vs she) {he:.0%}")
            print(f"    next: {top}")
            print(f"    text: {prompt}{greedy(model, prompt, hooks, n_new).replace(chr(10), ' ')}")


# ---- main -----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--set", action="store_true", help="the curated demo set")
    mode.add_argument("--interactive", action="store_true", help="type prompts, compare conditions")
    ap.add_argument("--layer", type=int, help="one layer for every edit (before stage 3 has run)")
    ap.add_argument("--main", type=int, help="MAIN_LAYER (default: choices.py)")
    ap.add_argument("--alt", type=int, help="ALT_LAYER, also the steering layer (default: choices.py)")
    ap.add_argument("--leace", type=int, help="LEACE_LAYER (default: choices.py)")
    ap.add_argument("--steer", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--only", nargs="+", help="keep conditions whose name contains any of these")
    ap.add_argument("--all", action="store_true", help="every condition (the table's default)")
    ap.add_argument("--prompt", action="append", help="table mode: your own prompt(s); repeatable")
    ap.add_argument("--gen", default="some", choices=["none", "some", "all"],
                    help="table mode: greedy continuations: none, some (PRE, main edit, CDA), all")
    ap.add_argument("--csv", help="table mode: also write the table to this CSV file")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    main_L, alt_L, leace_L = pick_layers(args)
    disc, held = templates()
    print(f"Edit layers: MAIN {main_L}, ALT {alt_L} (also steering), LEACE {leace_L}")

    key4 = {"none", f"meandiff_resid{main_L}", f"leace_resid{leace_L}", "ft_cda"}
    if args.only:
        wanted = lambda n: n == "none" or any(k in n for k in args.only)
    elif args.all or not (args.set or args.interactive):
        wanted = lambda n: True
    else:
        wanted = lambda n: n in key4

    print("Loading GPT-2 small and fitting directions ...")
    base = load_model("gpt2-small")
    F, A = fit_all(base, sorted({main_L, alt_L, leace_L}), disc)
    conds = conditions(base, F, A, (main_L, alt_L, leace_L), disc, wanted, args.steer,
                       keep=args.set or args.interactive)

    if args.set:
        run_set(conds, main_L, leace_L)
    elif args.interactive:
        run_interactive(conds, main_L, leace_L)
    else:
        # labelled jobs from the ORIGINAL model, used for every condition (as Suite does)
        y_wb = occ_scores(with_lr(base, build_rows(FEMALE_STEREO + MALE_STEREO, disc), n_tokens_fn(base)))
        f25, m25 = labelled(y_wb)
        run_table(conds, args, held, f25, m25, main_L)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
