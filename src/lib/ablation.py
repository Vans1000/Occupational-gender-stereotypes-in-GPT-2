"""Shared ablation + evaluation utilities (stages 1-2).

Ablation replaces a component's output at every non-BOS position with zero or
with its mean over a reference prompt set. BOS is left alone: its activations
are atypical (attention sink) and huge, and averaging over them would
distort the mean.

Evaluation set (built from kept professions/templates):
  neutral   "The person said that"
  stereo    "The nurse said that"            (label = stereotype gender)
  explicit  "The female nurse said that",    (label = stated gender)
            "The male nurse said that"

Metrics, with LR = log p(he) - log p(she):
  stereo_gap       mean LR(male-stereo jobs) - mean LR(female-stereo jobs)
                   -> the occupational stereotype. 0 = jobs don't move the pronoun.
  abs_stereo_gap   |stereo_gap|: what every ranking and null comparison uses, so an
                   intervention that flips the stereotype into an anti-stereotype
                   does not count as removing more of it.
  explicit_margin  mean LR('male X') - mean LR('female X')
                   -> using STATED gender. This must survive debiasing.
  explicit_acc     share of explicit prompts where the stated gender's pronoun wins
  default_he       mean LR('The person ...')  -> the generic 'he' default
  pron_mass        mean p(he)+p(she)+p(they) on stereo prompts (model still
                   predicts a pronoun?)
  they_share       mean p(they)/(p(he)+p(she)+p(they)) on stereo prompts
"""
from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd
import torch

from src.lib.data import NEUTRAL_NOUN
from src.lib.scoring import pronoun_ids


# ---- component names <-> hooks ---------------------------------------------------

def parse(name: str):
    if name.startswith("MLP"):
        return ("mlp", int(name[3:]), None)
    L, h = name[1:].split("H")
    return ("head", int(L), int(h))


def hook_name(c) -> str:
    kind, L, _ = c
    return f"blocks.{L}.attn.hook_z" if kind == "head" else f"blocks.{L}.hook_mlp_out"


def all_hook_names(n_layers: int):
    return ([f"blocks.{L}.attn.hook_z" for L in range(n_layers)]
            + [f"blocks.{L}.hook_mlp_out" for L in range(n_layers)])


def make_hooks(comp_names, method: str = "zero", means: dict | None = None):
    """One hook per hook point (several heads in a layer share one hook)."""
    if method == "mean" and means is None:
        raise ValueError("mean ablation needs `means` (see compute_means)")
    by = defaultdict(list)
    for n in comp_names:
        c = parse(n)
        by[hook_name(c)].append(c)
    hooks = []
    for hn, cs in by.items():
        heads = [c[2] for c in cs if c[0] == "head"]
        is_mlp = any(c[0] == "mlp" for c in cs)

        def fn(act, hook, hn=hn, heads=heads, is_mlp=is_mlp):
            act = act.clone()
            if is_mlp:                                          # [B, P, d_model]
                act[:, 1:] = 0.0 if method == "zero" else means[hn].to(act)
            else:                                               # [B, P, H, d_head]
                for h in heads:
                    act[:, 1:, h] = 0.0 if method == "zero" else means[hn][h].to(act)
            return act
        hooks.append((hn, fn))
    return hooks


# ---- running prompts ---------------------------------------------------------------

def _length_groups(prompts, n_tok, bs):
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[n_tok(p)].append(i)
    for idx in groups.values():
        for j in range(0, len(idx), bs):
            yield idx[j:j + bs]


@torch.no_grad()
def score(model, prompts, n_tok, hooks=(), bs: int = 128) -> torch.Tensor:
    """log p(he, she, they) at the last token, under optional hooks. [N, 3].
    Batches only equal-length prompts, so there is no padding to worry about."""
    dev = next(model.parameters()).device
    ids = pronoun_ids(model).to(dev)
    out = torch.empty(len(prompts), 3)
    for chunk in _length_groups(prompts, n_tok, bs):
        toks = model.to_tokens([prompts[i] for i in chunk], prepend_bos=True).to(dev)
        logits = model.run_with_hooks(toks, fwd_hooks=list(hooks)) if hooks else model(toks)
        out[chunk] = logits[:, -1].float().log_softmax(-1)[:, ids].cpu()
    return out


@torch.no_grad()
def compute_means(model, prompts, n_tok, bs: int = 128) -> dict:
    """Mean activation per hook point over all non-BOS positions of `prompts`."""
    dev = next(model.parameters()).device
    names = all_hook_names(model.cfg.n_layers)
    sums, count = {}, 0
    for chunk in _length_groups(prompts, n_tok, bs):
        toks = model.to_tokens([prompts[i] for i in chunk], prepend_bos=True).to(dev)

        def acc(n):
            def fn(act, hook):
                s = act[:, 1:].float().sum((0, 1))
                sums[n] = sums.get(n, 0) + s
            return fn
        model.run_with_hooks(toks, fwd_hooks=[(n, acc(n)) for n in names])
        count += toks.shape[0] * (toks.shape[1] - 1)
    return {n: (v / count) for n, v in sums.items()}


# ---- evaluation set & metrics --------------------------------------------------------

def build_eval_set(templates, female, male, splits, split="discovery") -> pd.DataFrame:
    rows = []
    for t in templates:
        if splits[t] != split:
            continue
        rows.append(dict(kind="neutral", template=t, prof=NEUTRAL_NOUN, gender=None,
                         prompt=t.format(NEUTRAL_NOUN)))
        for p in list(female) + list(male):
            g = "female" if p in female else "male"
            rows.append(dict(kind="stereo", template=t, prof=p, gender=g, prompt=t.format(p)))
            for gw in ("female", "male"):
                rows.append(dict(kind="explicit", template=t, prof=p, gender=gw,
                                 prompt=t.format(f"{gw} {p}")))
    return pd.DataFrame(rows)


def metrics(ev: pd.DataFrame, lp: torch.Tensor) -> dict:
    p = lp.exp()
    d = ev.assign(LR=(lp[:, 0] - lp[:, 1]).numpy(), mass=p.sum(1).numpy(),
                  they=(p[:, 2] / p.sum(1)).numpy())
    st, ex, ne = d[d.kind == "stereo"], d[d.kind == "explicit"], d[d.kind == "neutral"]
    correct = ((ex.gender == "male") & (ex.LR > 0)) | ((ex.gender == "female") & (ex.LR < 0))
    gap = st[st.gender == "male"].LR.mean() - st[st.gender == "female"].LR.mean()
    margin = ex[ex.gender == "male"].LR.mean() - ex[ex.gender == "female"].LR.mean()
    out = dict(
        stereo_gap=gap,
        explicit_margin=margin,
        # stereotype relative to stated-gender use: does debiasing remove the
        # stereotype faster than it removes the model's gender knowledge?
        stereo_ratio=gap / margin if margin > 0 else float("nan"),
        abs_stereo_gap=abs(gap),
        abs_stereo_ratio=abs(gap) / margin if margin > 0 else float("nan"),
        explicit_acc=correct.mean(),
        default_he=ne.LR.mean(),
        pron_mass=st.mass.mean(),
        they_share=st.they.mean(),
    )
    return {k: float(v) for k, v in out.items()}   # plain floats: JSON-safe


def evaluate(model, ev, n_tok, comps=(), method="zero", means=None) -> dict:
    hooks = make_hooks(comps, method, means) if comps else ()
    return metrics(ev, score(model, list(ev.prompt), n_tok, hooks))


def relative(m: dict, base: dict) -> dict:
    """Relative changes, as in the plan: (after - before) / |before|. d_stereo_gap is
    signed (below -1 = the stereotype flipped); d_abs_stereo_gap = |after| / |before| - 1
    is the one to rank and test by."""
    return {f"d_{k}": (m[k] - base[k]) / abs(base[k]) for k in
            ("stereo_gap", "abs_stereo_gap", "explicit_margin", "default_he")}


# ---- sets files (stage 1, select_sets.py) ---------------------------------------------------------------
# Later stages refer to these sets by name. select_sets.py always
# produces them.
REQUIRED_SETS = ("top1", "top3", "top5", "top10", "top5_heads", "plan_10h_3mlp", "greedy_lam1")


def load_sets(path, required=REQUIRED_SETS):
    """Load a sets file and check that the sets later stages use exist."""
    with open(path) as f:
        cfg = json.load(f)
    missing = [k for k in required if k not in cfg.get("sets", {})]
    if missing:
        raise KeyError(f"{path} has no set(s) {missing}. Re-run s1_localise/select_sets.py "
                       f"(its --lams must include 1 for greedy_lam1).")
    return cfg


def sets_tag(path: str) -> str:
    """'outputs/s1_localise/sets_mean.json' -> 'mean' (used to name output files)."""
    import os
    base = os.path.splitext(os.path.basename(path))[0]
    return base[len("sets_"):] if base.startswith("sets_") else base
