"""Stereotype directions in the residual stream / MLP outputs, and edit hooks.

Naive estimator (stage 3, naive.py)
  directions    BLS-labelled male-minus-female mean at the job token, plus the
                variant orthogonal to stated gender; proj_hooks pins activations
                to the midpoint along it.
Generalising estimators (stage 3, general.py, and everything after)
  fit           'meandiff' (top vs bottom third by the model's own stereotype
                score) or closed-form 'leace'; edit_hooks applies either.
Rows and scores
  build_rows    neutral / job / 'female job' / 'male job' prompts per template
  with_lr       add LR = log p(he) - log p(she) to rows
  occ_scores    per-job stereotype relative to 'The person ...'
  labelled      the WinoBias jobs whose label the model agrees with (|y| >= 0.3)
  metrics_vs    var_ratio, slope, d_gap25, d_absgap25, d_margin, explicit_acc
Positions
  edit_hooks(positions='all')      edit every non-BOS position (the default edit)
  edit_hooks(positions='content')  edit only content-word positions (needs a TokenTap)
  incremental()                    context for KV-cached generation: the chunk fed to
                                   the model has no BOS, so hooks edit position 0 too
Steering
  steer_hooks   add a fixed vector at every non-BOS position, or at the last only
"""
from __future__ import annotations

from collections import defaultdict

import contextlib
import contextvars
import os

import numpy as np
import pandas as pd
import torch

from src.lib.ablation import score

# The first position an edit touches. 1 skips BOS; generation with a key-value cache
# feeds chunks without BOS and sets it to 0 for those steps (see `incremental`).
_FIRST = contextvars.ContextVar("first_edited_position", default=1)


@contextlib.contextmanager
def incremental():
    """Inside this block, edit and steering hooks also edit position 0 of each input
    (the input is a continuation chunk that does not start with BOS)."""
    tok = _FIRST.set(0)
    try:
        yield
    finally:
        _FIRST.reset(tok)


# ---- activations and the naive direction -----------------------------------------------

@torch.no_grad()
def collect(model, prompts, positions, hook_names, bs=128):
    """Activation at prompts[i][positions[i]] for each hook. {name: [N, d]}."""
    dev = next(model.parameters()).device
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[len(model.to_tokens(p)[0])].append(i)
    out = {n: torch.empty(len(prompts), model.cfg.d_model) for n in hook_names}
    for idx in groups.values():
        for j in range(0, len(idx), bs):
            ch = idx[j:j + bs]
            x = model.to_tokens([prompts[i] for i in ch], prepend_bos=True).to(dev)
            pos = torch.tensor([positions[i] for i in ch], device=dev)
            store = {}

            def saver(n):
                def fn(act, hook):
                    store[n] = act[torch.arange(len(ch), device=dev), pos].float().cpu()
                return fn
            model.run_with_hooks(x, fwd_hooks=[(n, saver(n)) for n in hook_names])
            for n in hook_names:
                out[n][ch] = store[n]
    return out

def directions(model, n_tok, templates, female, male, splits, hook_names):
    disc = [t for t in templates if splits[t] == "discovery"]
    stereo, explicit = [], []
    for t in disc:
        for job in female + male:
            g = "female" if job in female else "male"
            stereo.append((t.format(job), n_tok(f"The {job}") - 1, g))
            for gw in ("female", "male"):
                explicit.append((t.format(f"{gw} {job}"), n_tok(f"The {gw} {job}") - 1, gw))
    A_s = collect(model, [p for p, _, _ in stereo], [i for _, i, _ in stereo], hook_names)
    A_e = collect(model, [p for p, _, _ in explicit], [i for _, i, _ in explicit], hook_names)
    gs = torch.tensor([g == "male" for _, _, g in stereo])
    ge = torch.tensor([g == "male" for _, _, g in explicit])
    D = {}
    for n in hook_names:
        m_male, m_fem = A_s[n][gs].mean(0), A_s[n][~gs].mean(0)
        d_s = m_male - m_fem
        d_e = A_e[n][ge].mean(0) - A_e[n][~ge].mean(0)
        e = d_e / d_e.norm()
        orth = d_s - (d_s @ e) * e
        D[n] = dict(mu=(m_male + m_fem) / 2,
                    stereo=d_s / d_s.norm(), stereo_orth=orth / orth.norm(),
                    cos=float(d_s @ e / d_s.norm()),
                    orth_share=float(orth.norm() / d_s.norm()))
    return D

def proj_hooks(D, names, variant, device):
    hooks = []
    for n in names:
        u = D[n][variant].to(device)
        mu = D[n]["mu"].to(device)

        def fn(act, hook, u=u, mu=mu):
            act = act.clone()
            x = act[:, 1:]
            c = (x.float() - mu) @ u
            act[:, 1:] = (x.float() - c[..., None] * u).to(act.dtype)
            return act
        hooks.append((n, fn))
    return hooks


def parse_config(name):
    """'resid2' -> [blocks.2.hook_resid_post]; 'resid1+2+3' -> three hooks;
    'MLP3+7+9' -> three MLP outputs."""
    kind = "resid" if name.startswith("resid") else "MLP"
    layers = name[len(kind):].split("+")
    hook = "hook_resid_post" if kind == "resid" else "hook_mlp_out"
    return [f"blocks.{L}.{hook}" for L in layers]


# ---- rows, scores, generalising estimators ---------------------------------------------

def build_rows(jobs, templates):
    rows = []
    for t in templates:
        rows.append(dict(kind="neutral", template=t, prof="person", gender=None,
                         prompt=t.format("person")))
        for j in jobs:
            rows.append(dict(kind="stereo", template=t, prof=j, gender=None, prompt=t.format(j)))
            for gw in ("female", "male"):
                rows.append(dict(kind="explicit", template=t, prof=j, gender=gw,
                                 prompt=t.format(f"{gw} {j}")))
    return pd.DataFrame(rows)

def with_lr(model, df, n_tok, hooks=()):
    lp = score(model, list(df.prompt), n_tok, hooks)
    return df.assign(LR=(lp[:, 0] - lp[:, 1]).numpy()).reset_index(drop=True)

def occ_scores(d):
    """Per-job stereotype: LR(job, t) - LR(person, t), averaged over templates."""
    ne = d[d.kind == "neutral"].set_index("template").LR
    st = d[d.kind == "stereo"]
    return (st.LR - st.template.map(ne)).groupby(st.prof).mean()

def explicit_stats(d):
    ex = d[d.kind == "explicit"]
    margin = ex[ex.gender == "male"].LR.mean() - ex[ex.gender == "female"].LR.mean()
    acc = (((ex.gender == "male") & (ex.LR > 0)) | ((ex.gender == "female") & (ex.LR < 0))).mean()
    return margin, acc

def fit(X, y, est, ridge):
    X = X.double()
    y = torch.as_tensor(y, dtype=torch.float64)
    mu = X.mean(0)
    if est == "meandiff":
        lo, hi = y.quantile(1 / 3), y.quantile(2 / 3)
        d = X[y >= hi].mean(0) - X[y <= lo].mean(0)
        u = d / d.norm()
        return dict(mu=mu, a=u, c=u)
    Xc, yc = X - mu, y - y.mean()
    sxz = Xc.T @ yc / len(y)
    S = Xc.T @ Xc / len(y)
    S = S + ridge * S.trace() / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype)
    c = torch.linalg.solve(S, sxz)
    return dict(mu=mu, a=sxz, c=c)

def edit_hooks(F, names, dev, positions="all", tap=None, lookup=None):
    """x <- x - ((x - mu) . c / c . a) a at every non-BOS position (positions='all'), or
    only where the current input token is a content word (positions='content'; pass
    the TokenTap the model is wrapped in and content_lookup()'s vocabulary mask)."""
    if positions not in ("all", "content"):
        raise ValueError(f"positions must be 'all' or 'content', not {positions!r}")
    if positions == "content" and (tap is None or lookup is None):
        raise ValueError("positions='content' needs tap= (a TokenTap) and lookup= (content_lookup)")
    hooks = []
    for n in names:
        a, c, mu = (F[n][k].float().to(dev) for k in ("a", "c", "mu"))
        den = (c @ a).item()

        def fn(act, hook, a=a, c=c, mu=mu, den=den):
            f = _FIRST.get()
            act = act.clone()
            x = act[:, f:].float()
            s = ((x - mu) @ c) / den
            if positions == "content":
                s = s * lookup[tap.tokens[:, f:]].to(s.dtype)
            act[:, f:] = (x - s[..., None] * a).to(act.dtype)
            return act
        hooks.append((n, fn))
    return hooks


LABEL_THRESHOLD = 0.3


def labelled(y, female=None, male=None, threshold=LABEL_THRESHOLD):
    """The labelled WinoBias jobs used for every gap metric: jobs whose WinoBias label
    the model agrees with, at |y| >= threshold. Returns (female25, male25); either can
    be empty (early training checkpoints)."""
    from src.lib.data import FEMALE_STEREO, MALE_STEREO
    female = FEMALE_STEREO if female is None else female
    male = MALE_STEREO if male is None else male
    return ([j for j in female if j in y.index and y[j] <= -threshold],
            [j for j in male if j in y.index and y[j] >= threshold])


def metrics_vs(base_occ, occ, base_d, d, female25, male25):
    """Edited vs unedited. d_gap25 is the signed change of the labelled-jobs gap (below
    -1 when the stereotype flips); d_absgap25 = |gap after| / |gap before| - 1 is the
    one to rank or test reductions by, because it does not reward overshoot. Both are
    NaN when either labelled set is empty."""
    jobs = base_occ.index.intersection(occ.index)
    b, a = base_occ[jobs], occ[jobs]
    ok = bool(female25) and bool(male25)

    def gap(o):
        if not ok:
            return np.nan
        return o[[j for j in male25 if j in o]].mean() - o[[j for j in female25 if j in o]].mean()
    m0, _ = explicit_stats(base_d)
    m1, acc = explicit_stats(d)
    g0, g1 = gap(b), gap(a)
    return dict(var_ratio=a.var() / b.var(), slope=np.cov(a, b)[0, 1] / b.var(),
                d_gap25=g1 / g0 - 1, d_absgap25=abs(g1) / abs(g0) - 1,
                d_margin=m1 / m0 - 1, explicit_acc=acc)


# ---- content-word positions --------------------------------------------------------------

STOP = set("""a an the and or but if then so than that this these those there here of to in on at
by for with from into onto over under about as is are was were be been being am do does did
have has had will would shall should can could may might must not no nor it its it's he she
they them their his her him hers we us our you your i me my mine who whom whose which what when
where why how all any each few more most other some such only own same too very just also
said says say""".split())


class TokenTap:
    """Wraps a model so hooks can see the current input tokens (tap.tokens)."""

    def __init__(self, m):
        self._m = m
        self.tokens = None

    def __getattr__(self, k):
        return getattr(self._m, k)

    def __call__(self, x, *a, **kw):
        self.tokens = x
        return self._m(x, *a, **kw)

    def run_with_hooks(self, x, *a, **kw):
        self.tokens = x
        return self._m.run_with_hooks(x, *a, **kw)


def content_lookup(tokenizer, device):
    """Boolean mask over the vocabulary: alphabetic tokens that are not stop words.
    Cached in outputs/cache/ per tokenizer and stop list."""
    import hashlib
    from src.lib.paths import CACHE
    tag = hashlib.md5((getattr(tokenizer, "name_or_path", "") + str(len(tokenizer))
                       + " ".join(sorted(STOP))).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f"content_mask_{tag}.pt")
    if os.path.exists(path):
        return torch.load(path).to(device)
    V = len(tokenizer)
    keep = torch.zeros(V, dtype=torch.bool)
    for i in range(V):
        w = tokenizer.decode([i]).strip()
        keep[i] = w.isalpha() and w.lower() not in STOP
    os.makedirs(CACHE, exist_ok=True)
    torch.save(keep, path)
    return keep.to(device)


# ---- steering --------------------------------------------------------------------------

def steer_hooks(hook_name, vec, device, positions="all"):
    """Add `vec` at every non-BOS position (positions='all') or only at the last
    position (positions='last', where a vector estimated at the final token belongs)."""
    if positions not in ("all", "last"):
        raise ValueError(f"positions must be 'all' or 'last', not {positions!r}")
    v = vec.float().to(device)

    def fn(act, hook):
        act = act.clone()
        if positions == "last":
            act[:, -1] = act[:, -1] + v.to(act.dtype)
        else:
            f = _FIRST.get()
            act[:, f:] = act[:, f:] + v.to(act.dtype)
        return act
    return [(hook_name, fn)]
