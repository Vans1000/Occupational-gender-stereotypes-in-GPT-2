"""Stage 4 · path_patching -- which route does the stereotype take to the pronoun?

Hypothesis (from stages 1-3): the job's stereotype is written at the edit layers
(choices.EDIT_LAYERS, its own direction) and read out by the "receiver" heads
(choices.RECEIVERS) that carry gender from the job token to the prediction position.

Tool: the generalising edit from stage 3 (meandiff direction removed at
resid L, fit on the 146 non-WinoBias jobs). Its effect on the stereotype gap
is E = gap(edit) - gap(none). We then ask which downstream components carry E.

1. Mediation by freezing (necessity). Apply the edit, but hold one component's
   output at its UNEDITED value (from a cached clean run). Then
       mediated(c) = 1 - [gap(edit, c frozen) - gap(none)] / E
   = share of the edit's effect that has to pass through c.
   Swept over every head and MLP in layers > L; plus the receiver set R, all
   heads, all MLPs, and 20 random head sets of R's size (control) drawn from heads
   strictly downstream of L in the receivers' own layers (widened to every
   downstream layer if those layers have too few heads), so the control can mediate
   exactly as much as R could. Receivers at or below L cannot mediate an edit at L:
   they are skipped for that edit, with a message.

2. Receiver inputs (sufficiency). No edit anywhere, except that R's
       values / keys / queries / attention pattern / output (hook_z)
   are taken from the edited run.  suffices(x) = [gap(x) - gap(none)] / E.
   Values carry WHAT is read from the job token; keys/queries/pattern WHERE
   the head looks.

3. Attention: how much the R heads attend from the final token to the job
   token, with and without the edit.

Evaluation: the 40 WinoBias jobs x held-out templates (never used for fitting);
gap over the 25 labelled jobs; bootstrap CIs over jobs.

Follow-up: receiver_values.py narrows part 2 down to WHICH POSITION the
receivers' edited values come from.

Run:  python -m src.stages.s4_mechanism.path_patching                 (~5 min on MPS)
      python -m src.stages.s4_mechanism.path_patching --edit-layers <L> <L> --receivers L<l>H<h> ...
"""
from __future__ import annotations

import argparse
import os
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from src.lib.choices import EDIT_LAYERS, RECEIVERS
from src.lib.data import WINOBIAS_JOBS
from src.lib.directions import build_rows, occ_scores
from src.lib.evalsuite import HELD, Suite
from src.lib.paths import stage_dir
from src.lib.scoring import load_model, n_tokens_fn, pronoun_ids

OUT_DIR = stage_dir("s4_mechanism")


def head(name):
    L, h = name[1:].split("H")
    return int(L), int(h)


# ---- hook builders (each returns a list of (hook_name, fn)) -----------------------------

def replace_heads(kind, heads, src):
    """kind in {z, v, k, q}: act[B, P, H, d]; pattern: act[B, H, Q, K]."""
    by = defaultdict(list)
    for nm in heads:
        L, h = head(nm)
        by[L].append(h)
    hooks = []
    for L, hs in by.items():
        hn = f"blocks.{L}.attn.hook_{kind}"
        s = src[hn]

        def fn(act, hook, hs=hs, s=s):
            act = act.clone()
            for h in hs:
                if kind == "pattern":
                    act[:, h] = s[:, h]
                else:
                    act[:, :, h] = s[:, :, h]
            return act
        hooks.append((hn, fn))
    return hooks


def replace_mlps(layers, src):
    hooks = []
    for L in layers:
        hn = f"blocks.{L}.hook_mlp_out"
        hooks.append((hn, lambda act, hook, s=src[hn]: s.clone()))
    return hooks


# ---- runner -------------------------------------------------------------------------

@torch.no_grad()
def run_all(model, df, n_tok, E, conds, cache_names, bs=64):
    """For each equal-length batch: cache a clean and an edited run, then run
    every condition (built from those caches). Returns {cond: LR array} and
    attention summaries."""
    dev = next(model.parameters()).device
    ids = pronoun_ids(model).to(dev)
    prompts = list(df.prompt)
    LR = {c: np.zeros(len(prompts)) for c in conds}
    att = defaultdict(list)
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[n_tok(p)].append(i)
    for idx in groups.values():
        for j in range(0, len(idx), bs):
            ch = idx[j:j + bs]
            x = model.to_tokens([prompts[i] for i in ch], prepend_bos=True).to(dev)
            caches = {}
            for tag, base in (("clean", []), ("edit", list(E))):
                store = {}

                def saver(n, store=store):
                    def fn(act, hook):
                        store[n] = act.detach().clone()
                    return fn
                model.run_with_hooks(x, fwd_hooks=base + [(n, saver(n)) for n in cache_names])
                missing = set(cache_names) - set(store)
                if missing:
                    raise RuntimeError(f"hooks never fired: {sorted(missing)[:3]}")
                caches[tag] = store
            # attention from final token to job token (stereo prompts only)
            sub = df.iloc[ch]
            for tag in ("clean", "edit"):
                for L in sorted({int(n.split(".")[1]) for n in cache_names if n.endswith("hook_pattern")}):
                    pat = caches[tag][f"blocks.{L}.attn.hook_pattern"]      # [B, H, Q, K]
                    for r, (_, row) in enumerate(sub.iterrows()):
                        if row.kind != "stereo":
                            continue
                        jp = n_tok(f"The {row.prof}") - 1
                        att[(tag, L)].append(pat[r, :, -1, jp].float().cpu().numpy())
            for c, build in conds.items():
                hooks = build(caches["clean"], caches["edit"])
                logits = model.run_with_hooks(x, fwd_hooks=hooks) if hooks else model(x)
                lp = logits[:, -1].float().log_softmax(-1)[:, ids]
                LR[c][ch] = (lp[:, 0] - lp[:, 1]).cpu().numpy()
    return LR, {k: np.stack(v).mean(0) for k, v in att.items()}


def gap(occ, f25, m25):
    return occ[m25].mean() - occ[f25].mean()


def control_pool(Le, receivers, n_layers, n_heads, need):
    """Heads strictly downstream of the edit layer Le, in the receivers' own layers,
    excluding the receivers; widened to every layer > Le if that pool has fewer than
    `need` heads. Returns (pool, description)."""
    r_layers = sorted({head(r)[0] for r in receivers if head(r)[0] > Le})
    pool = [f"L{L}H{h}" for L in r_layers for h in range(n_heads) if f"L{L}H{h}" not in receivers]
    if len(pool) >= need:
        return pool, f"layers {r_layers}"
    pool = [f"L{L}H{h}" for L in range(Le + 1, n_layers) for h in range(n_heads)
            if f"L{L}H{h}" not in receivers]
    return pool, f"layers {Le + 1}-{n_layers - 1} (receivers' own layers have too few heads)"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit-layers", type=int, nargs="+", default=list(EDIT_LAYERS))
    ap.add_argument("--receivers", nargs="+", default=list(RECEIVERS))
    ap.add_argument("--n-ctrl", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()
    R_all = list(args.receivers)

    model = load_model("gpt2-small")
    n_tok = n_tokens_fn(model)
    dev = next(model.parameters()).device
    nL, nH = model.cfg.n_layers, model.cfg.n_heads
    held = HELD

    # ---- fit the meandiff directions on the non-WinoBias jobs (src/lib/evalsuite.py) ---------
    S = Suite(model, parts=("templates",))
    f25, m25 = S.f25, S.m25
    F = S.fit(model, args.edit_layers, "meandiff")

    ev = build_rows(WINOBIAS_JOBS, held)
    ev = ev[ev.kind != "explicit"].reset_index(drop=True)
    print(f"eval: {len(ev)} prompts (40 WinoBias jobs x {len(held)} held-out templates + neutral); "
          f"labelled: {len(f25)} female, {len(m25)} male ({time.time() - t0:.0f}s)")

    all_res, all_att, med_rows = [], {}, []
    skipped_by = {}
    for Le in args.edit_layers:
        E = S.hooks(F, [Le], dev)
        down_heads = [f"L{L}H{h}" for L in range(Le + 1, nL) for h in range(nH)]
        down_mlps = list(range(Le + 1, nL))
        R = [r for r in R_all if head(r)[0] > Le]
        skipped_by[Le] = [r for r in R_all if head(r)[0] <= Le]
        if skipped_by[Le]:
            print(f"  edit at resid{Le}: receiver(s) {skipped_by[Le]} sit at or below the edit layer and "
                  "cannot mediate it -- skipped for this edit")
        R_layers = sorted({head(r)[0] for r in R})
        rng = random.Random(args.seed)
        ctrls = []
        if R:
            pool, where = control_pool(Le, R, nL, nH, len(R))
            if len(pool) >= len(R):
                ctrls = [rng.sample(pool, len(R)) for _ in range(args.n_ctrl)]
                print(f"  edit at resid{Le}: {args.n_ctrl} control sets of {len(R)} heads from {where}")
            else:
                print(f"  edit at resid{Le}: only {len(pool)} downstream heads, fewer than the {len(R)} "
                      "receivers -- no control sets")
        else:
            print(f"  edit at resid{Le}: no receiver is downstream; receiver conditions skipped")

        conds = {"none": lambda cc, ec: [], "edit": lambda cc, ec: list(E)}
        for hd in down_heads:
            conds[f"freeze:{hd}"] = lambda cc, ec, hd=hd: list(E) + replace_heads("z", [hd], cc)
        for L in down_mlps:
            conds[f"freeze:MLP{L}"] = lambda cc, ec, L=L: list(E) + replace_mlps([L], cc)
        conds["freeze:all_heads"] = lambda cc, ec: list(E) + replace_heads("z", down_heads, cc)
        conds["freeze:all_mlps"] = lambda cc, ec: list(E) + replace_mlps(down_mlps, cc)
        if R:
            conds["freeze:R"] = lambda cc, ec, R=R: list(E) + replace_heads("z", R, cc)
            for i, cs in enumerate(ctrls):
                conds[f"freeze:ctrl{i}"] = lambda cc, ec, cs=cs: list(E) + replace_heads("z", cs, cc)
            for kind in ("z", "v", "k", "q", "pattern"):
                conds[f"R_{kind}<-edit"] = lambda cc, ec, kind=kind, R=R: replace_heads(kind, R, ec)

        cache_names = sorted(
            {f"blocks.{L}.attn.hook_z" for L in range(Le + 1, nL)}
            | {f"blocks.{L}.hook_mlp_out" for L in down_mlps}
            | {f"blocks.{L}.attn.hook_{k}" for L in R_layers for k in ("v", "k", "q", "pattern")})
        LR, att = run_all(model, ev, n_tok, E, conds, cache_names)
        all_att.update({(Le,) + k: v for k, v in att.items()})
        print(f"edit at resid{Le}: {len(conds)} conditions done ({time.time() - t0:.0f}s)")

        occ = {c: occ_scores(ev.assign(LR=v)) for c, v in LR.items()}
        g = {c: gap(o, f25, m25) for c, o in occ.items()}
        Eff = g["edit"] - g["none"]
        for c in conds:
            if c in ("none", "edit"):
                continue
            if c.startswith("freeze:"):
                val, kind = 1 - (g[c] - g["none"]) / Eff, "mediated"
            else:
                val, kind = (g[c] - g["none"]) / Eff, "suffices"
            all_res.append(dict(edit_layer=Le, cond=c, kind=kind, value=val, gap=g[c]))

        # bootstrap over jobs for the key conditions
        key = ["freeze:all_heads", "freeze:all_mlps"]
        if R:
            key += ["freeze:R"] + [f"R_{k}<-edit" for k in ("z", "v", "k", "q", "pattern")]
        brng = np.random.default_rng(args.seed)
        ctrl_names = [f"freeze:ctrl{i}" for i in range(len(ctrls))]
        boot = defaultdict(list)
        for _ in range(args.boot):
            fb = list(brng.choice(f25, len(f25)))
            mb = list(brng.choice(m25, len(m25)))
            gb = {c: gap(occ[c], fb, mb) for c in key + ctrl_names + ["none", "edit"]}
            Eb = gb["edit"] - gb["none"]
            for c in key:
                boot[c].append(1 - (gb[c] - gb["none"]) / Eb if c.startswith("freeze")
                               else (gb[c] - gb["none"]) / Eb)
            if ctrl_names:
                boot["freeze:ctrl(mean)"].append(np.mean([1 - (gb[c] - gb["none"]) / Eb for c in ctrl_names]))
        for c, v in boot.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            pt = (np.mean([1 - (g[x] - g["none"]) / Eff for x in ctrl_names]) if c == "freeze:ctrl(mean)"
                  else [r["value"] for r in all_res if r["edit_layer"] == Le and r["cond"] == c][0])
            med_rows.append(dict(edit_layer=Le, cond=c, value=pt, lo=lo, hi=hi))
        print(f"  gap: none={g['none']:.3f} edit={g['edit']:.3f} (edit effect {Eff:+.3f})")

    res = pd.DataFrame(all_res)
    res.to_csv(f"{OUT_DIR}/path_patching.csv", index=False)
    med = pd.DataFrame(med_rows)
    med.to_csv(f"{OUT_DIR}/path_patching_key.csv", index=False)

    pd.set_option("display.width", 200)
    for Le in args.edit_layers:
        r = res[res.edit_layer == Le]
        single = r[r.cond.str.match(r"freeze:(L\d+H\d+|MLP\d+)$")].sort_values("value", ascending=False)
        print(f"\n== edit at resid{Le}: single components that mediate the edit "
              f"(share of edit effect lost when frozen) ==")
        print(single.head(12)[["cond", "value"]].to_string(index=False, float_format="%+.3f"))
        conds_ranked = list(single.cond)
        for rr in R_all:
            if f"freeze:{rr}" in conds_ranked:
                print(f"  {rr}: rank {conds_ranked.index(f'freeze:{rr}') + 1} of {len(single)}")
            else:
                print(f"  {rr}: not downstream of resid{Le}, not ranked")
        print(f"\n== edit at resid{Le}: key conditions (95% CI over jobs) ==")
        print(med[med.edit_layer == Le][["cond", "value", "lo", "hi"]].to_string(index=False, float_format="%+.3f"))
        print("  mediated: 1 = the whole edit effect needs this path; "
              "suffices: 1 = editing only this input reproduces the whole effect")

    print("\n== attention from final token to job token (mean over stereo prompts) ==")
    for (Le, tag, L), v in sorted(all_att.items()):
        hs = [head(r)[1] for r in R_all if head(r)[0] == L]
        print(f"  edit@resid{Le} {tag:5s} L{L}: " + ", ".join(f"H{h}={v[h]:.3f}" for h in hs)
              + f"  (layer mean {v.mean():.3f})")
    print(f"\nWrote {OUT_DIR}/path_patching.csv, {OUT_DIR}/path_patching_key.csv ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
