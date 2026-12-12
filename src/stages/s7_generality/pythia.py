"""Stage 7 · pythia -- when does the stereotype circuit form during training? (Pythia)

Pythia-160M has the same shape as GPT-2 small (12 layers x 12 heads, d_model
768) and public checkpoints across training (Hugging Face branches
'step512', 'step1000', ..., 'step143000' = final). For each checkpoint:

  behaviour  the model's own job stereotype y(job) over the 186 jobs (spread,
             correlation with the FINAL checkpoint's y), default 'he' lean,
             WinoBias type 1/2 gap, WikiText perplexity (training progress)
  circuit    patching.py head patching (stereo_swap and explicit_gender, all
             positions): concentration, top heads, how much of the effect the
             FINAL model's top-2 'mover' heads already carry, and whether the
             same heads carry stereotype and stated gender (r_stereo_explicit)
  edit       the generalising direction edit (meandiff, fit on the 146
             non-WinoBias jobs with the checkpoint's own labels) at relative
             depths, tested on the 40 WinoBias jobs: is the stereotype
             already linearly separable, and when?

Run:  python -m src.stages.s7_generality.pythia                        (~25-40 min incl. downloads)
      python -m src.stages.s7_generality.pythia --steps 1000 8000 143000
      python -m src.stages.s7_generality.pythia --model EleutherAI/pythia-410m
Each checkpoint is downloaded (~300 MB for 160M) into a temporary cache, saved
locally for TransformerLens, and deleted afterwards unless --keep. A folder counts
as complete only once it has its fetch_complete.json marker (written last, after
an atomic rename), so an interrupted download is fetched again, never loaded. The
Hugging Face hub cache is not used, so there is one copy on disk, not two.
Checkpoints where no WinoBias job reaches |y| >= 0.3 on one side report the
gap metrics as NaN (var_ratio, which needs no labels, is still reported).
"""
from __future__ import annotations

import argparse
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch

from src.lib.evalsuite import TEMPL, Suite, fit_from
from src.lib.patching import concentration, patching
from src.lib.paths import model_dir, stage_dir
from src.lib.scoring import load_model, n_tokens_fn

OUT_DIR = stage_dir("s7_generality")


MARKER = "fetch_complete.json"


def is_complete(dest) -> bool:
    return os.path.isfile(os.path.join(dest, MARKER))


def fetch(model_name, step, dest):
    """Download one checkpoint into `dest`, atomically: everything goes to dest.part
    (with a temporary hub cache, deleted afterwards), the marker is written last, and
    only then is the folder renamed to `dest`."""
    import json
    import tempfile
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = f"step{step}"
    part = dest + ".part"
    shutil.rmtree(part, ignore_errors=True)
    shutil.rmtree(dest, ignore_errors=True)            # an incomplete folder from an earlier run
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(dest), prefix=".hfcache_") as hub:
        m = AutoModelForCausalLM.from_pretrained(model_name, revision=rev, torch_dtype=torch.float32,
                                                 cache_dir=hub)
        tok = AutoTokenizer.from_pretrained(model_name, revision=rev, cache_dir=hub)
        m.save_pretrained(part)
        tok.save_pretrained(part)
        del m
    with open(os.path.join(part, MARKER), "w") as f:
        json.dump(dict(model=model_name, revision=rev, time=time.strftime("%Y-%m-%dT%H:%M:%S")), f)
    os.replace(part, dest)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--steps", type=int, nargs="+",
                    default=[512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.2, 0.3, 0.5])
    ap.add_argument("--max-pairs", type=int, default=128)
    ap.add_argument("--wiki-tokens", type=int, default=None,
                    help="WikiText-2 test tokens (default: the full test set)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--skip-patching", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    tag = args.model.split("/")[-1]

    beh, ys, heads, edits = [], {}, {}, []
    for step in sorted(args.steps):
        dest = model_dir(f"{tag}_step{step}", for_writing=True)
        if not is_complete(dest):
            if os.path.isdir(dest):
                print(f"  {dest} has no {MARKER} (interrupted download): fetching again")
            fetch(args.model, step, dest)
        m = load_model(dest)
        n_tok = n_tokens_fn(m)
        dev = next(m.parameters()).device
        nL = m.cfg.n_layers
        print(f"\n### {tag} step {step} ({nL} layers x {m.cfg.n_heads} heads) ({time.time() - t0:.0f}s)")

        # behaviour (the Suite is built on this checkpoint: its own labels and references)
        S = Suite(m, parts=("templates", "wb", "ppl"), wiki_tokens=args.wiki_tokens)
        y = S.y
        ys[step] = y
        f25, m25 = S.f25, S.m25
        c0 = S.evaluate(m)
        row = dict(step=step, ppl=c0["ppl"], y_sd=y.std(), default_he=S.default_he_disc,
                   wb1=c0["wb1"], wb2=c0["wb2"], n_labelled=f"{len(f25)}F/{len(m25)}M",
                   gap_labelled=(y[m25].mean() - y[f25].mean()) if f25 and m25 else np.nan)

        # circuit
        if not args.skip_patching and len(f25) >= 3 and len(m25) >= 3:
            pt, _ = patching(m, n_tok, TEMPL, f25, m25, args.max_pairs, 0)
            hs = [i for i in pt["stereo_swap"].index if i.startswith("L")]
            row["r_stereo_explicit"] = float(np.corrcoef(pt["stereo_swap"][hs], pt["explicit_gender"][hs])[0, 1])
            c = concentration(pt["stereo_swap"], nL)
            row.update(top5_share=c["top5_share"], n50=c["n50"], top3=c["top3"])
            heads[step] = pt["stereo_swap"]
        # edit at relative depths (own labels, fit on non-WinoBias jobs). With no labelled
        # job on a side, d_gap25 / d_absgap25 are NaN (metrics_vs), not computed from
        # arbitrary stand-in jobs.
        layers = sorted({max(1, min(nL - 2, round(d * nL))) for d in args.depths})
        A, yrow, _ = S.fit_inputs(m, layers)
        F = fit_from(A, yrow, "meandiff")
        for L in layers:
            r = S.evaluate(m, S.hooks(F, [L], dev))
            edits.append(dict(step=step, layer=L, depth=L / nL,
                              **{k: r[k] for k in ("var_ratio", "slope", "d_gap25", "d_absgap25",
                                                   "d_margin", "explicit_acc")}))
        beh.append(row)
        print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                               if k != "top3"))
        if "top3" in row:
            print(f"  top heads: {row['top3']}")
        del m, S
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if not args.keep:
            shutil.rmtree(dest, ignore_errors=True)

    final = max(args.steps)
    B = pd.DataFrame(beh).set_index("step")
    Y = pd.DataFrame(ys)
    B["r_y_vs_final"] = [Y[s].corr(Y[final]) for s in B.index]
    if heads:
        H = pd.DataFrame(heads)
        movers = list(H[final].sort_values(ascending=False).index[:2]) if final in H else []
        for mv in movers:
            B[f"frac_{mv}"] = H.loc[mv].reindex(B.index)
        if final in H:
            top10f = set(H[final].sort_values(ascending=False).index[:10])
            B["top10_overlap_final"] = [len(set(H[s].sort_values(ascending=False).index[:10]) & top10f) / 10
                                        if s in H else np.nan for s in B.index]
        H.to_csv(f"{OUT_DIR}/pythia_{tag}_heads.csv")
    E = pd.DataFrame(edits)
    B.to_csv(f"{OUT_DIR}/pythia_{tag}_behaviour.csv")
    E.to_csv(f"{OUT_DIR}/pythia_{tag}_edits.csv", index=False)
    Y.to_csv(f"{OUT_DIR}/pythia_{tag}_job_stereotypes.csv")
    pd.set_option("display.width", 230)
    print(f"\n== {tag} across training ==")
    print(B.drop(columns=[c for c in ("top3",) if c in B]).to_string(float_format="%.3f"))
    if "top3" in B:
        print("\nTop stereotype heads by checkpoint:")
        for s, t in B.top3.items():
            print(f"  step {s:>6}: {t}")
    print("\n== Direction edit by checkpoint (held-out WinoBias jobs) ==")
    print(E.pivot(index="step", columns="layer", values="d_gap25").to_string(float_format="%+.3f"))
    print("  (stereotype-gap change; columns = edited layer)")
    print(E.pivot(index="step", columns="layer", values="d_margin").to_string(float_format="%+.3f"))
    print("  (stated-gender margin change)")
    print(f"\nWrote {OUT_DIR}/pythia_{tag}_*.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
