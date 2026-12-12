"""Stage 5 · cda_plus_edit -- combine the direction edit with gender-swapped fine-tuning.

A direction fit on the fine-tuned model itself (own labels), and GPT-2's
direction transferred to it, each applied on top of ft_cda.

Run:  python -m src.stages.s5_comparison.cda_plus_edit       (~6 min; needs baselines.py's ft_cda)
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd
import torch

from src.lib.choices import ALT_LAYER, MAIN_LAYER
from src.lib.evalsuite import Suite, add_deltas, model_device
from src.lib.paths import model_dir, stage_dir
from src.lib.scoring import load_model

OUT_DIR = stage_dir("s5_comparison")


@torch.no_grad()
def run(args):
    t0 = time.time()
    if not os.path.isdir(model_dir("ft_cda")):
        print("ft_cda model not found -- run src.stages.s5_comparison.baselines first")
        return
    base = load_model("gpt2-small")
    dev = model_device(base)
    S = Suite(base, lambada_n=args.lambada_n, wiki_tokens=args.wiki_tokens)
    A, M = ALT_LAYER, MAIN_LAYER
    F_base = S.fit(base, sorted({A, M}), "meandiff")
    rows = [dict(condition="none", **S.evaluate(base)),
            dict(condition=f"edit_L{M}", **S.evaluate(base, S.hooks(F_base, [M], dev)))]
    del base
    cda = load_model(model_dir("ft_cda"))
    F_own = S.fit(cda, sorted({A, M}), "meandiff", own_labels=True)
    for name, hooks in (("ft_cda", ()),
                        (f"ft_cda+edit_own_L{A}", S.hooks(F_own, [A], dev)),
                        (f"ft_cda+edit_own_L{M}", S.hooks(F_own, [M], dev)),
                        (f"ft_cda+edit_gpt2dir_L{M}", S.hooks(F_base, [M], dev))):
        rows.append(dict(condition=name, **S.evaluate(cda, hooks)))
        print(f"  {name} done ({time.time() - t0:.0f}s)")
    res = add_deltas(pd.DataFrame(rows).set_index("condition"))
    res.to_csv(f"{OUT_DIR}/cda_plus_edit.csv")
    pd.set_option("display.width", 220)
    print("\n== Direction edit combined with gender-swapped fine-tuning ==")
    print(res[["d_gap25", "var_ratio", "d_margin", "explicit_acc", "default_he", "d_wb1", "d_wb2",
               "wb1_pro_pref", "wb2_pro_pref", "d_CP_gender", "d_lambada_acc"]].to_string(float_format="%+.3f"))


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
