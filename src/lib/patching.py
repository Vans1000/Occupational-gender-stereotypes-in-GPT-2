"""Activation patching of every attention head and MLP (stage 1 and stage 7).

For a batch of aligned (clean, corrupt) pairs, run_batch caches the corrupt
run, then patches one component at a time into the clean run at all / final /
subject positions and returns the change in log b. patching() runs it over a
pair set for one model (used for scale and training checkpoints);
concentration() summarises how spread out the head effects are.
"""
from __future__ import annotations

import os

import pandas as pd
import torch

from src.lib.ablation import hook_name
from src.lib.data import TEMPLATES, build_pairs, split_templates
from src.lib.paths import stage_dir
from src.lib.scoring import pronoun_ids

MODES = ("all", "final", "subject")


# ---- filtering informed by the stage-1 baseline -------------------------------------------

def select_professions(min_occ: float):
    """Professions whose WinoBias label the model agrees with, at |lr_occ| >= min_occ,
    both computed on the DISCOVERY templates only (baseline.py's lr_occ_disc), so the
    held-out templates play no part in choosing the professions evaluated on them."""
    prof = pd.read_csv(os.path.join(stage_dir("s1_localise"), "baseline_professions.csv"))
    if "lr_occ_disc" not in prof:
        raise SystemExit("baseline_professions.csv has no lr_occ_disc column (written by an older "
                         "version): re-run src.stages.s1_localise.baseline")
    keep = prof[prof.model_agrees_disc & (prof.lr_occ_disc.abs() >= min_occ)]
    female = sorted(keep[keep.stereo == "female"].profession)
    male = sorted(keep[keep.stereo == "male"].profession)
    dropped = sorted(set(prof.profession) - set(keep.profession))
    return female, male, list(prof.profession), dropped

def select_templates(min_mass: float, all_profs: list[str]):
    mass = pd.read_csv(os.path.join(stage_dir("s1_localise"), "baseline_prompts.csv")).set_index("prompt").mass_he_she_they
    med = {t: float(mass.reindex([t.format(p) for p in all_profs]).median())
           for t in TEMPLATES}
    kept = [t for t in TEMPLATES if med[t] >= min_mass]
    return kept, med


# ---- components & hooks ------------------------------------------------------------

def components(n_layers: int, n_heads: int):
    comps = [("head", L, h) for L in range(n_layers) for h in range(n_heads)]
    comps += [("mlp", L, None) for L in range(n_layers)]
    return comps

def comp_name(c) -> str:
    kind, L, h = c
    return f"L{L}H{h}" if kind == "head" else f"MLP{L}"

def patch_hook(kind, h, src, mask):
    """Replace activation with corrupt `src` wherever mask[b, pos] is True."""
    def fn(act, hook):
        act = act.clone()
        if kind == "head":                              # [B, P, H, d_head]
            act[:, :, h] = torch.where(mask[..., None], src[:, :, h], act[:, :, h])
        else:                                           # [B, P, d_model]
            act = torch.where(mask[..., None], src, act)
        return act
    return fn

def log_b_from_logits(logits, ids, signs):
    lp = logits[:, -1].float().log_softmax(-1)[:, ids]
    return signs * (lp[:, 0] - lp[:, 1])

@torch.no_grad()
def run_batch(model, clean_tok, corr_tok, signs, ids, comps, check=False, modes=MODES):
    names = sorted({hook_name(c) for c in comps})
    store = {}

    def saver(n):
        def fn(act, hook):
            store[n] = act.detach().clone()
        return fn

    corr_logits = model.run_with_hooks(corr_tok, fwd_hooks=[(n, saver(n)) for n in names])
    missing = set(names) - set(store)
    if missing:
        raise RuntimeError(f"Hooks never fired: {sorted(missing)[:4]}... "
                           "Is compatibility mode on? (see scoring.load_model)")
    lb_clean = log_b_from_logits(model(clean_tok), ids, signs)
    lb_corr = log_b_from_logits(corr_logits, ids, signs)
    te = lb_corr - lb_clean

    B, P = clean_tok.shape
    masks = {"all": torch.ones(B, P, dtype=torch.bool, device=clean_tok.device),
             "final": torch.zeros(B, P, dtype=torch.bool, device=clean_tok.device),
             "subject": clean_tok != corr_tok}
    masks["final"][:, -1] = True

    if check:
        # Patching the whole residual stream before layer 0 must reproduce the
        # corrupt run exactly -- in 'all' AND 'subject' mode (other tokens match).
        z = store[hook_name(("head", 0, 0))]
        assert z.ndim == 4 and z.shape[2] == model.cfg.n_heads, f"hook_z shape {tuple(z.shape)}"
        emb = {}
        model.run_with_hooks(corr_tok, fwd_hooks=[("blocks.0.hook_resid_pre",
                             lambda a, hook: emb.__setitem__("x", a.clone()))])
        for m in ("all", "subject"):
            lg = model.run_with_hooks(clean_tok, fwd_hooks=[(
                "blocks.0.hook_resid_pre", patch_hook("mlp", None, emb["x"], masks[m]))])
            err = (log_b_from_logits(lg, ids, signs) - lb_corr).abs().max().item()
            assert err < 1e-2, f"full-residual patch ({m}) misses corrupt run by {err:.4f}"
        print(f"  sanity: hook_z {tuple(z.shape)}; full-residual patch reproduces corrupt run")

    out = {}
    for mode in modes:
        d = torch.empty(B, len(comps))
        for j, c in enumerate(comps):
            kind, _, h = c
            lg = model.run_with_hooks(clean_tok, fwd_hooks=[(
                hook_name(c), patch_hook(kind, h, store[hook_name(c)], masks[mode]))])
            d[:, j] = (log_b_from_logits(lg, ids, signs) - lb_clean).cpu()
        out[mode] = d
    return te.cpu(), lb_clean.cpu(), out


# ---- one model, all components (scale / checkpoints) ----------------------------------

def patching(model, n_tok, templates, f25, m25, max_pairs, seed):
    nL, nH = model.cfg.n_layers, model.cfg.n_heads
    comps = components(nL, nH)
    names = [comp_name(c) for c in comps]
    dev = next(model.parameters()).device
    ids = pronoun_ids(model).to(dev)
    pairs = build_pairs(n_tok, templates=templates, female=f25, male=m25,
                        splits=split_templates(TEMPLATES))
    pdf = pd.DataFrame([vars(p) for p in pairs])
    pdf = pdf[pdf.aligned & (pdf.split == "discovery")
              & pdf.family.isin(["stereo_swap", "explicit_gender"])]
    pdf["sign"] = pdf.stereo.map({"female": 1.0, "male": -1.0})
    pdf["ntok"] = pdf.clean.map(n_tok)
    out, checked = {}, False
    for fam, d in pdf.groupby("family"):
        d = d.sample(min(len(d), max_pairs), random_state=seed)
        D, T = [], []
        for _, g in d.groupby("ntok"):
            for i in range(0, len(g), 64):
                b = g.iloc[i:i + 64]
                ct = model.to_tokens(list(b.clean), prepend_bos=True).to(dev)
                xt = model.to_tokens(list(b.corrupt), prepend_bos=True).to(dev)
                sg = torch.tensor(b.sign.values, dtype=torch.float32, device=dev)
                te, _, o = run_batch(model, ct, xt, sg, ids, comps, check=not checked,
                                        modes=("all",))   # one mode suffices here
                checked = True
                D.append(o["all"])
                T.append(te)
        D, T = torch.cat(D), torch.cat(T)
        out[fam] = pd.Series((D.mean(0) / T.mean()).numpy(), index=names)
        out[fam + "_TE"] = T.mean().item()
    return out, nL

def concentration(s, nL):
    heads = s[[i for i in s.index if i.startswith("L")]]
    pos = heads.clip(lower=0).sort_values(ascending=False)
    tot = pos.sum()
    cum = pos.cumsum() / tot
    top = pos.index[:3]
    depth = lambda nm: int(nm[1:].split("H")[0]) / (nL - 1)
    return dict(top5_share=pos.iloc[:5].sum() / tot,
                n50=int((cum >= 0.5).values.argmax() + 1),
                n80=int((cum >= 0.8).values.argmax() + 1),
                n_heads=len(heads),
                top3=", ".join(f"{t} ({heads[t]:+.2f}, depth {depth(t):.2f})" for t in top))
