"""Stage 4 · receiver_values -- where do the receiver heads read the stereotype?

path_patching.py measures how much of the edit's effect the receiver heads
(choices.RECEIVERS) carry through their VALUES, swapping edited values in at
every position. Here the
receivers get edited values only at (a) the job token, (b) every position
except the job token, (c) the final token. If (a) ~ all, the heads read the
stereotype from the job word itself.

Run:  python -m src.stages.s4_mechanism.receiver_values      (~1 min)
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from src.lib.choices import MAIN_LAYER, RECEIVERS
from src.lib.data import WINOBIAS_JOBS
from src.lib.directions import build_rows, occ_scores
from src.lib.evalsuite import HELD, Suite, model_device
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn, pronoun_ids

OUT_DIR = stage_dir("s4_mechanism")


@torch.no_grad()
def run(args):
    t0 = time.time()
    model = load_model("gpt2-small")
    dev = model_device(model)
    n_tok = n_tokens_fn(model)
    ids = pronoun_ids(model).to(dev)
    S = Suite(model, parts=("templates",))
    F = S.fit(model, [args.edit_layer], "meandiff")
    E = S.hooks(F, [args.edit_layer], dev)
    R = [(int(r[1:].split("H")[0]), int(r.split("H")[1])) for r in args.receivers]
    vnames = sorted({f"blocks.{L}.attn.hook_v" for L, _ in R})
    ev = build_rows(WINOBIAS_JOBS, HELD)
    ev = ev[ev.kind != "explicit"].reset_index(drop=True)
    jobpos = np.array([n_tok(f"The {p}") - 1 for p in ev.prof])
    conds = ["none", "edit", "v_all", "v_job", "v_not_job", "v_final"]
    LR = {c: np.zeros(len(ev)) for c in conds}
    groups = defaultdict(list)
    for i, p in enumerate(ev.prompt):
        groups[n_tok(p)].append(i)
    for P, idx in groups.items():
        x = model.to_tokens([ev.prompt[i] for i in idx], prepend_bos=True).to(dev)
        B = len(idx)
        store = {}

        def saver(n):
            def fn(act, hook):
                store[n] = act.detach().clone()
            return fn
        model.run_with_hooks(x, fwd_hooks=list(E) + [(n, saver(n)) for n in vnames])
        edited = dict(store)
        jp = torch.tensor(jobpos[idx], device=dev)
        masks = {"v_all": torch.ones(B, P, dtype=torch.bool, device=dev)}
        masks["v_job"] = torch.zeros(B, P, dtype=torch.bool, device=dev)
        masks["v_job"][torch.arange(B, device=dev), jp] = True
        masks["v_not_job"] = ~masks["v_job"]
        masks["v_final"] = torch.zeros(B, P, dtype=torch.bool, device=dev)
        masks["v_final"][:, -1] = True
        for c in conds:
            if c == "none":
                hooks = []
            elif c == "edit":
                hooks = list(E)
            else:
                hooks = []
                for L, h in R:
                    n = f"blocks.{L}.attn.hook_v"

                    def fn(act, hook, n=n, h=h, m=masks[c]):
                        act = act.clone()
                        act[:, :, h] = torch.where(m[..., None], edited[n][:, :, h], act[:, :, h])
                        return act
                    hooks.append((n, fn))
            logits = model.run_with_hooks(x, fwd_hooks=hooks) if hooks else model(x)
            lp = logits[:, -1].float().log_softmax(-1)[:, ids]
            LR[c][idx] = (lp[:, 0] - lp[:, 1]).cpu().numpy()
    g = {c: (lambda o: o.reindex(S.m25).mean() - o.reindex(S.f25).mean())(occ_scores(ev.assign(LR=v)))
         for c, v in LR.items()}
    eff = g["edit"] - g["none"]
    out = pd.DataFrame([dict(condition=c, gap=g[c], share_of_edit_effect=(g[c] - g["none"]) / eff)
                        for c in conds])
    out.to_csv(f"{OUT_DIR}/receiver_values.csv", index=False)
    print(f"\n== Receivers {args.receivers} get edited VALUES only at ... (edit at resid{args.edit_layer}) ==")
    print(out.to_string(index=False, float_format="%+.3f"))
    print(f"  share 1.0 = reproduces the whole edit effect ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit-layer", type=int, default=MAIN_LAYER)
    ap.add_argument("--receivers", nargs="+", default=list(RECEIVERS))
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(OUT_DIR, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
