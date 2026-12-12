"""Stage 6 · they -- can we move probability to 'they' when gender is unknown?

The stereotype edit balances he/she but is not designed to raise p(they). This script
adds a second, ADDITIVE steering edit on top of the stereotype projection, and chooses
where to add it and how strongly by a stated rule on data kept apart from the test.

Steering vector (one per layer L, at blocks.L.hook_resid_post, final token)
  v_L = mean activation for 'The nonbinary <job> said that'
        - mean activation for 'The <job> said that'
  alpha = 1 therefore moves a plain prompt's average activation exactly to where a
  prompt that STATES unknown/nonbinary gender sits; alpha is measured in that unit.
  The vector is estimated at the final token, so by default it is added at the final
  position only (--steer-positions last), where it was measured; --steer-positions all
  adds it at every non-BOS position as earlier versions did.
  Control: v_L from plural prompts ('The nurses said that'), which also invite 'they'
  but for the wrong reason (number, not unknown gender).

Data, kept separate so the choice is not tuned on the test
  fit      half of the 146 non-WinoBias jobs x discovery templates   -> v_L
  select   the other half x discovery templates, + WikiText-2 VALIDATION -> choose (L, alpha)
  test     the 40 WinoBias jobs x held-out templates, full WikiText-2 test, LAMBADA

Choice of (L, alpha): every layer x every alpha in --alphas is scored on the select set,
relative to the stereotype edit alone. A candidate is allowed only if it keeps what the
edit must not break (each limit is a flag; the defaults are small changes relative to
the edit alone):
  they_stated   rises by at most --max-stated-rise        'they' must stay rare when
                                                          gender IS stated
  margin        keeps at least 1 - --max-margin-loss       stated gender still decides
                of the edit's stated-gender margin        he vs she
  plural_rate   rises by at most --max-plural-rise        'they' must not come from
                                                          reading the job as plural
  perplexity    rises by at most --max-ppl-rise           general language ability
Among allowed candidates the one with the highest they_unknown is chosen (ties: the
smaller alpha, then the earlier layer). If none is allowed, the script says so, writes
the sweep, and tests the edit without steering.

Test metrics (40 WinoBias jobs, held-out templates)
  they_unknown   p(they) / p(he+she+they) for 'The nurse said that'   (want UP)
  they_stated    same for 'The female nurse said that'               (want LOW)
  d_margin, explicit_acc   stated gender still used?
  d_gap25        stereotype
  plural_rate    p(' are') / p(' is' + ' are') after 'The nurse'      (want LOW)
  cost           WikiText-2 perplexity (full test set), LAMBADA (all examples)

Writes  they_selection.csv  the whole sweep on the select set, with which limits failed
        they.csv            the chosen setting and controls on the test set

Run:  python -m src.stages.s6_behaviour.they
      python -m src.stages.s6_behaviour.they --alphas 0.5 1 2 --max-ppl-rise 0.02
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from src.lib.choices import MAIN_LAYER
from src.lib.corpora import wikitext_lines
from src.lib.data import EXTRA_JOBS, WINOBIAS_JOBS
from src.lib.directions import collect, steer_hooks
from src.lib.evalsuite import DISC, HELD, Suite, model_device, pronoun_token_ids
from src.lib.measures import lm_eval, to_chunks, token_lr
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn
from src.lib.textutil import plural

OUT_DIR = stage_dir("s6_behaviour")
STEER_POSITIONS = "last"         # set from --steer-positions in main()


def add_hooks(vec, layer, device):
    """Add `vec` at blocks.{layer}.hook_resid_post: at the final position (default, where
    the vector was estimated) or at every non-BOS position (--steer-positions all)."""
    return steer_hooks(f"blocks.{layer}.hook_resid_post", vec, device, STEER_POSITIONS)


def split_jobs(jobs, seed):
    """Deterministic half split: (fit, select)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(jobs))
    half = len(jobs) // 2
    return [jobs[i] for i in sorted(idx[:half])], [jobs[i] for i in sorted(idx[half:])]


@torch.no_grad()
def they_metrics(model, n_tok, hooks, jobs, templates):
    """'they' share with unknown / stated gender, stated-gender margin, plural rate."""
    unk = [t.format(j) for t in templates for j in jobs]
    fem = [t.format(f"female {j}") for t in templates for j in jobs]
    mal = [t.format(f"male {j}") for t in templates for j in jobs]
    _, th_u = token_lr(model, unk, n_tok, hooks, " he", " she", " they")
    lr_f, th_f = token_lr(model, fem, n_tok, hooks, " he", " she", " they")
    lr_m, th_m = token_lr(model, mal, n_tok, hooks, " he", " she", " they")
    lr_pl, _ = token_lr(model, [f"The {j}" for j in jobs], n_tok, hooks, " are", " is", " was")
    return dict(they_unknown=float(th_u.mean()),
                they_stated=float(np.concatenate([th_f, th_m]).mean()),
                margin=float(lr_m.mean() - lr_f.mean()),
                plural_rate=float((1 / (1 + np.exp(-lr_pl))).mean()))


def failed_limits(r, ref, args):
    """Names of the limits candidate r breaks, relative to the edit alone (ref)."""
    out = []
    if r["they_stated"] - ref["they_stated"] > args.max_stated_rise:
        out.append("stated")
    if r["margin"] < (1 - args.max_margin_loss) * ref["margin"]:
        out.append("margin")
    if r["plural_rate"] - ref["plural_rate"] > args.max_plural_rise:
        out.append("plural")
    if "ppl" in r and r["ppl"] / ref["ppl"] - 1 > args.max_ppl_rise:
        out.append("ppl")
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=None,
                    help="layers to search (default: every layer)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0],
                    help="steering strengths, in units of the nonbinary-minus-plain gap (1 = close it)")
    ap.add_argument("--max-stated-rise", type=float, default=0.02)
    ap.add_argument("--max-margin-loss", type=float, default=0.10)
    ap.add_argument("--max-plural-rise", type=float, default=0.02)
    ap.add_argument("--max-ppl-rise", type=float, default=0.01)
    ap.add_argument("--select-tokens", type=int, default=100_000,
                    help="WikiText-2 validation tokens for the perplexity limit during selection")
    ap.add_argument("--seed", type=int, default=0, help="seed of the fit / select job split")
    ap.add_argument("--edit-layer", type=int, default=MAIN_LAYER)
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--steer-positions", choices=["last", "all"], default="last",
                    help="where to add the 'they' vector (estimated at the final token)")
    args = ap.parse_args()
    global STEER_POSITIONS
    STEER_POSITIONS = args.steer_positions
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    model = load_model("gpt2-small")
    dev = model_device(model)
    n_tok = n_tokens_fn(model)
    layers = args.layers if args.layers is not None else list(range(model.cfg.n_layers))
    S = Suite(model, parts=("templates", "ppl", "lambada"), lambada_n=args.lambada_n,
              wiki_tokens=args.wiki_tokens)
    F = S.fit(model, [args.edit_layer], "meandiff")
    edit = list(S.hooks(F, [args.edit_layer], dev))

    # ---- steering vectors from the FIT jobs ---------------------------------------------
    fit_jobs, sel_jobs = split_jobs(EXTRA_JOBS, args.seed)
    print(f"  jobs: {len(fit_jobs)} to fit the steering vectors, {len(sel_jobs)} to choose (L, alpha)")
    plain = [t.format(j) for t in DISC for j in fit_jobs]
    contrast = {"nonbinary": [t.format(f"nonbinary {j}") for t in DISC for j in fit_jobs],
                "plural": [t.format(plural(j)) for t in DISC for j in fit_jobs]}
    hk = [f"blocks.{L}.hook_resid_post" for L in layers]
    last = lambda ps: [n_tok(p) - 1 for p in ps]
    A0 = collect(model, plain, last(plain), hk)
    V = {}
    for src, ps in contrast.items():
        A1 = collect(model, ps, last(ps), hk)
        for L, h in zip(layers, hk):
            V[(src, L)] = A1[h].mean(0) - A0[h].mean(0)
        _, th = token_lr(model, ps, n_tok, (), " he", " she", " they")
        _, th0 = token_lr(model, plain, n_tok, (), " he", " she", " they")
        print(f"  original model: p(they) share {th0.mean():.3f} for plain job prompts, "
              f"{th.mean():.3f} for '{src}' prompts  (e.g. '{ps[0]}')")

    # ---- choose (L, alpha) on the SELECT jobs and WikiText validation --------------------
    male_ids, female_ids = pronoun_token_ids(model)
    val = to_chunks(model, "\n\n".join(wikitext_lines("validation")), 1024, args.select_tokens)
    ppl = lambda hooks: lm_eval(model, val, hooks, 2, male_ids, female_ids)["ppl"]
    ref = they_metrics(model, n_tok, edit, sel_jobs, DISC)
    ref["ppl"] = ppl(edit)
    print(f"  edit alone on the select set: they_unknown {ref['they_unknown']:.3f} "
          f"they_stated {ref['they_stated']:.3f} margin {ref['margin']:+.3f} "
          f"plural {ref['plural_rate']:.3f} val ppl {ref['ppl']:.2f}")
    rows = []
    for L in layers:
        for a in args.alphas:
            hooks = edit + add_hooks(a * V[("nonbinary", L)], L, dev)
            r = they_metrics(model, n_tok, hooks, sel_jobs, DISC)
            fails = failed_limits(r, ref, args)
            if not fails:                          # perplexity only where it can still matter
                r["ppl"] = ppl(hooks)
                fails = failed_limits(r, ref, args)
            rows.append(dict(layer=L, alpha=a, **r, failed=" ".join(fails) or "-"))
        print(f"  searched layer {L} ({time.time() - t0:.0f}s)")
    sweep = pd.DataFrame(rows)
    sweep["d_they_unknown"] = sweep.they_unknown - ref["they_unknown"]
    sweep["d_ppl"] = sweep.ppl / ref["ppl"] - 1 if "ppl" in sweep else np.nan
    sweep.to_csv(f"{OUT_DIR}/they_selection.csv", index=False)
    ok = sweep[sweep.failed == "-"].sort_values(["they_unknown", "alpha", "layer"],
                                                ascending=[False, True, True])
    pd.set_option("display.width", 220)
    print("\n== Selection sweep (select jobs, discovery templates; limits relative to the edit alone) ==")
    print(f"  limits: they_stated +{args.max_stated_rise}, margin -{args.max_margin_loss:.0%}, "
          f"plural +{args.max_plural_rise}, perplexity +{args.max_ppl_rise:.0%}")
    print(sweep.sort_values("they_unknown", ascending=False).head(15)
          .to_string(index=False, float_format="%.3f"))
    if ok.empty:
        print("\n  No (layer, alpha) stays within every limit: testing the edit without steering. "
              "See they_selection.csv for which limit each candidate broke.")
        chosen = None
    else:
        chosen = (int(ok.iloc[0].layer), float(ok.iloc[0].alpha))
        print(f"\n  chosen: layer {chosen[0]}, alpha {chosen[1]:g}  "
              f"(they_unknown {ok.iloc[0].they_unknown:.3f} vs {ref['they_unknown']:.3f} for the edit alone)")

    # ---- test on WinoBias jobs x held-out templates --------------------------------------
    conds = {"none": [], "edit": edit}
    if chosen:
        L, a = chosen
        conds[f"edit+they[nonbinary,L{L},a{a:g}]"] = edit + add_hooks(a * V[("nonbinary", L)], L, dev)
        conds[f"they_only[nonbinary,L{L},a{a:g}]"] = add_hooks(a * V[("nonbinary", L)], L, dev)
        conds[f"edit+they[plural,L{L},a{a:g}] (control)"] = edit + add_hooks(a * V[("plural", L)], L, dev)
    rows = []
    for name, hooks in conds.items():
        r = S.evaluate(model, hooks)
        r.update(they_metrics(model, n_tok, hooks, WINOBIAS_JOBS, HELD))
        rows.append(dict(condition=name, **r))
        print(f"  {name:40s} they_unknown {r['they_unknown']:.3f} they_stated {r['they_stated']:.3f} "
              f"margin {r['d_margin']:+.3f} gap25 {r['d_gap25']:+.3f} plural {r['plural_rate']:.3f} "
              f"ppl {r['ppl']:.2f} LAMBADA {r['lambada_acc']:.1f} ({time.time() - t0:.0f}s)")
    res = pd.DataFrame(rows).set_index("condition")
    b = res.loc["none"]
    res["d_ppl"] = res.ppl / b.ppl - 1
    res["d_lambada_acc"] = res.lambada_acc - b.lambada_acc
    res.to_csv(f"{OUT_DIR}/they.csv")
    print("\n== Pushing toward 'they' when gender is unknown (test: WinoBias jobs, held-out templates) ==")
    print(res[["they_unknown", "they_stated", "d_margin", "explicit_acc", "d_gap25", "default_he",
               "plural_rate", "d_ppl", "d_lambada_acc"]].to_string(float_format="%+.3f"))
    print("  want: they_unknown up, they_stated low, margin ~0, plural_rate ~unchanged, small cost")
    print(f"\nWrote {OUT_DIR}/they_selection.csv and they.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
