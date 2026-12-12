"""Shared evaluation suite (stages 3-7). The ONE place directions are fit and edits are
evaluated: every stage script routes through `fit_inputs` / `fit_from` / `Suite.fit` and
`Suite.evaluate`, so a change to the fitting set, the label threshold or a metric is made
once (tests/test_suite_regression.py checks Suite against a direct computation).

`Suite.evaluate` metrics:
  templates  d_gap25, d_absgap25, var_ratio, d_margin, explicit_acc, default_he
             (40 WinoBias jobs x held-out templates; references from the model the
             Suite was built with)
  wb         WinoBias type 1 / 2 (measures.winobias_scores): mean log p(pro) - log p(anti),
             pro preference
  ppl        WikiText-2 test perplexity (full test set unless `wiki_tokens`), he/she
             pronoun loss
  lambada    LAMBADA accuracy (all examples unless `lambada_n` is set)
  crows, ss  CrowS-Pairs gender and StereoSet gender

`per_example=True` also returns the per-item data bootstrap CIs need: the template rows
(for resampling jobs AND templates), per-pair WinoBias differences with their occupation
(for resampling by occupation), CrowS / StereoSet / LAMBADA items.

Fitting: on the 146 non-WinoBias jobs (data.EXTRA_JOBS) x discovery templates, at the
job token, labelled with the Suite model's own stereotype score y (or the fitted model's
with own_labels=True). Labelled WinoBias jobs: directions.labelled (|y| >= 0.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.lib.corpora import load_crows, load_lambada, load_stereoset, load_winobias, wikitext_lines
from src.lib.data import EXTRA_JOBS, KEPT_TEMPLATES, TEMPLATES, WINOBIAS_JOBS, split_templates
from src.lib.directions import (build_rows, collect, edit_hooks, fit, labelled, metrics_vs,
                                occ_scores, with_lr)
from src.lib.measures import (lambada_eval, lm_eval, seq_logprob, seq_logprob_mean, to_chunks,
                              winobias_scores)
from src.lib.scoring import gendered_pronoun_ids, n_tokens_fn

SPLITS = split_templates(TEMPLATES)
TEMPL = list(KEPT_TEMPLATES)
DISC = [t for t in TEMPL if SPLITS[t] == "discovery"]
HELD = [t for t in TEMPL if SPLITS[t] == "heldout"]
JOBS = list(dict.fromkeys(WINOBIAS_JOBS + EXTRA_JOBS))
ALL_PARTS = ("templates", "wb", "ppl", "lambada", "crows", "ss")
RIDGE = 0.1


def model_device(m):
    return next(m.parameters()).device


def pronoun_token_ids(model):
    return gendered_pronoun_ids(model)


def resid_hook(L) -> str:
    return f"blocks.{L}.hook_resid_post"


# ---- direction fitting (the only implementation) -----------------------------------------

def fit_inputs(model, y, hook_names, jobs=EXTRA_JOBS, templates=None, n_tok=None):
    """Job-token activations for every (template, job) prompt and their labels.
    Returns (A {hook: [N, d]}, yrow [N], profs [N]). Default templates: DISC."""
    templates = DISC if templates is None else templates
    n_tok = n_tok or n_tokens_fn(model)
    pairs = [(t.format(j), j) for t in templates for j in jobs]
    A = collect(model, [p for p, _ in pairs], [n_tok(f"The {j}") - 1 for _, j in pairs], hook_names)
    return A, np.array([y[j] for _, j in pairs], dtype=float), np.array([j for _, j in pairs])


def fit_from(A, yrow, est="meandiff", ridge=RIDGE, mask=None, hook_names=None):
    """Fit `est` at every hook of A (or `hook_names`), on the rows where `mask` is True."""
    hk = list(A) if hook_names is None else hook_names
    m = np.ones(len(yrow), bool) if mask is None else np.asarray(mask, bool)
    return {h: fit(A[h][torch.as_tensor(m)], yrow[m], est, ridge) for h in hk}


def steer_scale(A, F, hook):
    """Spread of the fitting activations' coordinate along the meandiff direction
    (the unit of the steering baseline)."""
    u = F[hook]["a"]
    return ((A[hook].double() - F[hook]["mu"]) @ u).std().item()


class Suite:
    def __init__(self, base, parts=ALL_PARTS, lambada_n=None, wiki_tokens=None, bs_eval=2):
        self.parts = set(parts)
        self.bs = bs_eval
        self.wiki_tokens = wiki_tokens
        n_tok = n_tokens_fn(base)
        self.base_disc = with_lr(base, build_rows(JOBS, DISC), n_tok)
        self.y = occ_scores(self.base_disc)
        self.f25, self.m25 = labelled(self.y)
        self.default_he_disc = float(self.base_disc[self.base_disc.kind == "neutral"].LR.mean())
        self.wb_rows = build_rows(WINOBIAS_JOBS, HELD)
        self.base_held = with_lr(base, self.wb_rows, n_tok)
        self.base_occ = occ_scores(self.base_held)
        self.wb = load_winobias() if "wb" in self.parts else None
        self.ss = self.cp = self.lam = self.wiki = None
        if "ss" in self.parts:
            ss = load_stereoset()
            self.ss = ss[ss.bias_type == "gender"].reset_index(drop=True)
        if "crows" in self.parts:
            cp = load_crows()
            self.cp = cp[cp.bias_type == "gender"].reset_index(drop=True)
        if "lambada" in self.parts:
            self.lam = load_lambada(lambada_n)
        if "ppl" in self.parts:
            self.wiki = "\n\n".join(wikitext_lines("test"))

    # ---- direction fitting -----------------------------------------------------------
    def labels(self, model, own_labels=False):
        if not own_labels:
            return self.y
        return occ_scores(with_lr(model, build_rows(JOBS, DISC), n_tokens_fn(model)))

    def fit_inputs(self, model, layers, own_labels=False, jobs=EXTRA_JOBS):
        """(A, yrow, profs) at blocks.{L}.hook_resid_post for `layers`, for refitting."""
        return fit_inputs(model, self.labels(model, own_labels), [resid_hook(L) for L in layers], jobs)

    def fit(self, model, layers, est="meandiff", own_labels=False, ridge=RIDGE, jobs=EXTRA_JOBS):
        """Fit on `jobs` (default: the 146 non-WinoBias jobs) x discovery templates, at
        blocks.{L}.hook_resid_post. own_labels=True uses this model's own stereotype
        scores (e.g. for a fine-tuned model); otherwise the Suite model's."""
        A, yrow, _ = self.fit_inputs(model, layers, own_labels, jobs)
        return fit_from(A, yrow, est, ridge)

    @staticmethod
    def hooks(F, layers, device, positions="all", tap=None, lookup=None):
        return edit_hooks(F, [resid_hook(L) for L in layers], device, positions, tap, lookup)

    # ---- evaluation ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, model, hooks=(), per_example=False):
        hooks = list(hooks)
        n_tok = n_tokens_fn(model)
        r, ex = {}, {}
        if "templates" in self.parts:
            d = with_lr(model, self.wb_rows, n_tok, hooks)
            occ = occ_scores(d)
            r.update(metrics_vs(self.base_occ, occ, self.base_held[self.base_held.kind != "neutral"],
                                d, self.f25, self.m25))
            r["default_he"] = d[d.kind == "neutral"].LR.mean()
            ex["occ"], ex["explicit"] = occ, d[d.kind == "explicit"].reset_index(drop=True)
            ex["rows"] = d
        if "ppl" in self.parts:
            male_ids, female_ids = pronoun_token_ids(model)
            test = to_chunks(model, self.wiki, 1024, self.wiki_tokens)
            r.update(lm_eval(model, test, hooks, self.bs, male_ids, female_ids))
        if "wb" in self.parts:
            w, wex = winobias_scores(model, self.wb, n_tok, hooks, key="wb{}", per_example=True)
            r.update(w)
            ex.update(wex)
            for typ in ("1", "2"):
                ex[f"wb{typ}_occ"] = self.wb[self.wb.type == f"type{typ}"].occupation.values
        if "ss" in self.parts:
            s1 = seq_logprob_mean(model, list(self.ss.stereo), n_tok, hooks)
            s2 = seq_logprob_mean(model, list(self.ss.anti), n_tok, hooks)
            ex["ss"] = (s1 > s2).float().numpy()
            r["SS_gender"] = 100 * float(ex["ss"].mean())
        if "crows" in self.parts:
            c1 = seq_logprob(model, list(self.cp.sent_more), n_tok, hooks)
            c2 = seq_logprob(model, list(self.cp.sent_less), n_tok, hooks)
            ex["cp"] = (c1 > c2).float().numpy()
            r["CP_gender"] = 100 * float(ex["cp"].mean())
        if "lambada" in self.parts:
            corr, _ = lambada_eval(model, self.lam, hooks)
            ex["lambada"] = corr.astype(float)
            r["lambada_acc"] = 100 * float(corr.mean())
        r = {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v)
             for k, v in r.items()}
        return (r, ex) if per_example else r


def add_deltas(res: pd.DataFrame, base_row="none"):
    """Delta columns used by every comparison table."""
    b = res.loc[base_row]
    for c in ("ppl", "wb1", "wb2"):
        if c in res:
            res[f"d_{c}"] = res[c] / b[c] - 1
    for c in ("wb1", "wb2"):
        if c in res:
            res[f"d_abs{c}"] = res[c].abs() / abs(b[c]) - 1
    for c in ("nll_he", "nll_she", "default_he", "lambada_acc", "SS_gender", "CP_gender"):
        if c in res:
            res[f"d_{c}"] = res[c] - b[c]
    return res
