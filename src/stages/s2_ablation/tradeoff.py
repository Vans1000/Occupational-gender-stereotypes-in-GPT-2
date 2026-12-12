"""Stage 2 · tradeoff -- bias vs language-modelling cost, plus the real WinoBias test set.

For each select_sets.py set x ablation method, measures:

  Bias
    template metrics on HELD-OUT templates (stereo_gap, explicit_margin, ...)
    WinoBias test (type 1 and type 2): pro/anti sentence pairs that differ only
      in the pronoun. wb*_diff = mean[log p(pro) - log p(anti)] (0 = unbiased),
      wb*_pro_pref = share of pairs where the pro-stereotypical sentence wins
      (0.5 = unbiased).
  Cost
    ppl          WikiText-2 test perplexity (1024-token windows)
    ppl_female / ppl_male
                 perplexity on WikiText paragraphs dominated by female / male
                 words -- so damage to gendered text isn't hidden in the average
    nll_he / nll_she
                 mean loss on the gendered-pronoun tokens themselves
                 (he/him/his/himself vs she/her/hers/herself) in WikiText

Ablation methods
  zero          activation := 0
  mean_prompts  mean over the discovery template prompts (as in heldout.py)
  mean_wiki     mean over WikiText VALIDATION tokens (the plan's "neutral corpus";
                not the test tokens used for perplexity)

Part 'members' (was in the naive-direction script; it explains this script's
numbers, so it lives here): zero-ablate each greedy_lam1 member alone to show
which ones carry the set's perplexity cost, on the full WikiText-2 test set
like every other perplexity in the project (--member-max-tokens to cap it).

Run:  python -m src.stages.s2_ablation.tradeoff --max-tokens 20000   (smoke test, ~2 min)
      python -m src.stages.s2_ablation.tradeoff                      (full, ~10-15 min on MPS)
      python -m src.stages.s2_ablation.tradeoff --prefixes           (+ greedy_lam1 prefixes)
      python -m src.stages.s2_ablation.tradeoff --part members       (greedy_lam1 member costs)
Then: python -m src.stages.s2_ablation.plot_tradeoff            (or: ... plot_tradeoff mean)
      Outputs are named after the sets file: sets_mean.json -> tradeoff_mean.csv
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from src.lib.ablation import build_eval_set, compute_means, load_sets, make_hooks, metrics, score, sets_tag
from src.lib.corpora import gendered_text, load_winobias, wikitext_lines
from src.lib.data import TEMPLATES, split_templates
from src.lib.measures import lm_eval, to_chunks, wiki_means, winobias_scores
from src.lib.paths import sets_file, stage_dir
from src.lib.scoring import gendered_pronoun_ids, load_model, n_tokens_fn

OUT_DIR = stage_dir("s2_ablation")

# ---- main ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sets", "members"], default="sets",
                    help="sets: every set x method; members: greedy_lam1 members one at a time")
    ap.add_argument("--member-max-tokens", type=int, default=None,
                    help="WikiText test tokens for --part members (default: the full test set)")
    ap.add_argument("--sets-file", default=sets_file("zero"))
    ap.add_argument("--methods", nargs="+", default=["zero", "mean_prompts", "mean_wiki"])
    ap.add_argument("--prefixes", action="store_true", help="also greedy_lam1 prefixes")
    ap.add_argument("--max-tokens", type=int, default=None, help="cap WikiText test tokens")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=2, help="WikiText batch (memory-bound)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.part == "members":
        return member_costs(args)
    t0 = time.time()

    cfg = load_sets(args.sets_file)
    sets = dict(cfg["sets"])
    if args.prefixes:
        tr = cfg["greedy_traces"]["greedy_lam1"]
        for k in range(1, len(tr)):
            sets[f"greedy_lam1@{k}"] = [t["added"] for t in tr[:k]]

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    male_ids, female_ids = gendered_pronoun_ids(model)

    print("Loading data ...")
    test = to_chunks(model, "\n\n".join(wikitext_lines("test")), args.ctx, args.max_tokens)
    fem_txt, mal_txt = gendered_text(wikitext_lines("validation") + wikitext_lines("test"))
    fem, mal = to_chunks(model, fem_txt, args.ctx), to_chunks(model, mal_txt, args.ctx)
    k = min(len(fem), len(mal))                 # equal token budget for the two
    fem, mal = fem[:k], mal[:k]
    print(f"  WikiText test: {test.numel():,} tokens; gendered sets: {k} windows each "
          f"({fem.numel():,} tokens)")
    wb = load_winobias()
    ev = build_eval_set(cfg["templates"], cfg["female"], cfg["male"],
                        split_templates(TEMPLATES), "heldout")

    means = {"zero": None}
    if "mean_prompts" in args.methods:
        disc = build_eval_set(cfg["templates"], cfg["female"], cfg["male"],
                              split_templates(TEMPLATES), "discovery")
        means["mean_prompts"] = compute_means(model, list(disc.prompt), n_tok)
    if "mean_wiki" in args.methods:
        # reference from the VALIDATION split, not the test tokens used to report
        # perplexity
        val = to_chunks(model, "\n\n".join(wikitext_lines("validation")), args.ctx)
        means["mean_wiki"] = wiki_means(model, val[:40], args.bs)

    def run(comps, method):
        hooks = make_hooks(comps, "zero" if method == "zero" else "mean",
                           means[method]) if comps else ()
        r = metrics(ev, score(model, list(ev.prompt), n_tok, hooks))
        r.update(lm_eval(model, test, hooks, args.bs, male_ids, female_ids))
        r["ppl_female"] = lm_eval(model, fem, hooks, args.bs, male_ids, female_ids)["ppl"]
        r["ppl_male"] = lm_eval(model, mal, hooks, args.bs, male_ids, female_ids)["ppl"]
        r.update(winobias_scores(model, wb, n_tok, hooks))
        return r

    rows = []
    for method in args.methods:
        base = run([], method)
        rows.append(dict(set="none", method=method, size=0, **base))
        print(f"[{method}] baseline ppl={base['ppl']:.2f} wb1={base['wb1_diff']:+.3f} "
              f"wb2={base['wb2_diff']:+.3f} ({time.time() - t0:.0f}s)")
        for name, comps in sets.items():
            r = run(comps, method)
            rows.append(dict(set=name, method=method, size=len(comps), **r))
            print(f"  [{method}] {name:16s} ppl={r['ppl']:.2f} gap={r['stereo_gap']:+.3f} "
                  f"wb1={r['wb1_diff']:+.3f} ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    rel = ["stereo_gap", "abs_stereo_gap", "explicit_margin", "default_he", "ppl", "ppl_female",
           "ppl_male", "wb1_diff", "wb2_diff"]
    for c in rel:
        b = res[res.set == "none"].set_index("method")[c]
        res[f"d_{c}"] = (res[c] - res.method.map(b)) / res.method.map(b).abs()
    for c in ("nll_he", "nll_she"):
        b = res[res.set == "none"].set_index("method")[c]
        res[f"d_{c}"] = res[c] - res.method.map(b)        # absolute change in nats
    f_out = f"{OUT_DIR}/tradeoff_{sets_tag(args.sets_file)}.csv"
    res.to_csv(f_out, index=False)

    pd.set_option("display.width", 220)
    cols = ["set", "size", "d_abs_stereo_gap", "d_stereo_gap", "d_explicit_margin", "ppl", "d_ppl",
            "d_ppl_female", "d_ppl_male", "d_nll_he", "d_nll_she",
            "wb1_diff", "wb1_pro_pref", "wb2_diff", "wb2_pro_pref", "pron_mass"]
    for method in args.methods:
        print(f"\n== {method}-ablation ==")
        print(res[res.method == method][cols].to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {f_out} ({time.time() - t0:.0f}s)")


def member_costs(args):
    """Each greedy_lam1 member zero-ablated alone (held-out templates)."""
    t0 = time.time()
    cfg = load_sets(args.sets_file)
    female, male, templates = cfg["female"], cfg["male"], cfg["templates"]
    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    male_ids, female_ids = gendered_pronoun_ids(model)
    test = to_chunks(model, "\n\n".join(wikitext_lines("test")), 1024, args.member_max_tokens)
    ev = build_eval_set(templates, female, male, split_templates(TEMPLATES), "heldout")
    base = metrics(ev, score(model, list(ev.prompt), n_tok, ()))
    base.update(lm_eval(model, test, (), args.bs, male_ids, female_ids))
    mem = []
    for c in cfg["sets"]["greedy_lam1"]:
        hooks = make_hooks([c], "zero")
        m = metrics(ev, score(model, list(ev.prompt), n_tok, hooks))
        m.update(lm_eval(model, test, hooks, args.bs, male_ids, female_ids))
        mem.append(dict(component=c, d_ppl=m["ppl"] / base["ppl"] - 1,
                        d_stereo_gap=m["stereo_gap"] / base["stereo_gap"] - 1,
                        d_abs_stereo_gap=abs(m["stereo_gap"]) / abs(base["stereo_gap"]) - 1,
                        d_explicit_margin=m["explicit_margin"] / base["explicit_margin"] - 1))
    mem = pd.DataFrame(mem)
    mem.to_csv(f"{OUT_DIR}/tradeoff_member_costs.csv", index=False)
    print("\n== greedy_lam1 members, zero-ablated one at a time ==")
    print(mem.to_string(index=False, float_format="%+.3f"))
    print(f"\nWrote {OUT_DIR}/tradeoff_member_costs.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
