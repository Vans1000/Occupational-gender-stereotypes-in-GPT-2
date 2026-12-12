"""Stage 3 · positions -- apply the edit only at content-word positions.

An eraser fit on job tokens but applied at every token may shift unrelated
tokens too (e.g. push everything toward 'he' and raise she/her loss; compare
benchmarks.py). Here both edits are applied only at CONTENT-WORD positions
(alphabetic tokens that are not function words) -- a rule that needs no knowledge
of where the job is. The content-word edit is also a reported condition in stage 5
(baselines.py, stats.py); the hooks and the content mask are in src/lib/directions.py.

Run:  python -m src.stages.s3_direction.positions        (~6 min on MPS)
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from src.lib.choices import LEACE_LAYER, MAIN_LAYER
from src.lib.directions import TokenTap, content_lookup
from src.lib.evalsuite import Suite, add_deltas, model_device
from src.lib.paths import stage_dir
from src.lib.scoring import load_model

OUT_DIR = stage_dir("s3_direction")


@torch.no_grad()
def run(args):
    t0 = time.time()
    model = load_model("gpt2-small")
    dev = model_device(model)
    tap = TokenTap(model)
    S = Suite(model, parts=("templates", "wb", "ppl", "lambada"), lambada_n=args.lambada_n,
              wiki_tokens=args.wiki_tokens)
    lookup = content_lookup(model.tokenizer, dev)
    print(f"content-word tokens: {int(lookup.sum())} of {len(lookup)}")
    ex = model.to_tokens("The nurse said that she would be late because of the traffic.")[0]
    print("  example (content positions in [ ]): " + " ".join(
        f"[{model.tokenizer.decode([t])}]" if lookup[t] else model.tokenizer.decode([t]) for t in ex[1:].tolist()))
    rows = [dict(condition="none", **S.evaluate(tap))]
    for est, L in (("meandiff", MAIN_LAYER), ("leace", LEACE_LAYER)):
        F = S.fit(model, [L], est)
        for where, hooks in (("all", S.hooks(F, [L], dev)),
                             ("content", S.hooks(F, [L], dev, "content", tap, lookup))):
            r = S.evaluate(tap, hooks)
            rows.append(dict(condition=f"{est}_resid{L}_{where}", **r))
            print(f"  {est} L{L} @{where:8s} gap25 {r['d_gap25']:+.3f} margin {r['d_margin']:+.3f} "
                  f"default_he {r['default_he']:+.2f} nll_she {r['nll_she']:.3f} ({time.time() - t0:.0f}s)")
    res = add_deltas(pd.DataFrame(rows).set_index("condition"))
    res.to_csv(f"{OUT_DIR}/positions.csv")
    pd.set_option("display.width", 220)
    print("\n== Edit at all positions vs content-word positions only ==")
    print(res[["d_gap25", "d_absgap25", "d_margin", "explicit_acc", "default_he", "d_wb1", "d_wb2", "d_ppl",
               "d_nll_he", "d_nll_she", "d_lambada_acc"]].to_string(float_format="%+.3f"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambada-n", type=int, default=None,
                    help="LAMBADA examples (default: all 5,153)")
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
