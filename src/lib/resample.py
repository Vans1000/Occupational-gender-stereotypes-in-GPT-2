"""Bootstrap helpers that resample jobs AND templates together (pure numpy / pandas).

Template variance is usually larger than job variance (data.py), so a CI that fixes the
templates is conditional on one set of five held-out templates. These helpers draw job
and template weights and compute weighted versions of the template metrics, so every
bootstrap in the project can resample both (naive_validate.py introduced the trick).

Rows are the evaluation frames used everywhere (directions.build_rows): columns kind
('neutral' | 'stereo' | 'explicit'), template, prof, gender, LR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def occ_table(d: pd.DataFrame) -> pd.DataFrame:
    """Per-job, per-template stereotype: LR(job, t) - LR('person', t). [jobs x templates].
    If `d` has a 'fold' column, each fold's jobs are scored against that fold's own
    neutral row (as general.py's cross-validation needs)."""
    if "fold" in d.columns:
        return pd.concat([occ_table(g.drop(columns="fold")) for _, g in d.groupby("fold")])
    ne = d[d.kind == "neutral"].set_index("template").LR
    st = d[d.kind == "stereo"]
    occ = st.LR.values - st.template.map(ne).values
    return pd.DataFrame({"prof": st.prof.values, "template": st.template.values, "occ": occ}) \
        .pivot_table(index="prof", columns="template", values="occ", aggfunc="mean")


def explicit_table(d: pd.DataFrame) -> pd.DataFrame:
    """LR of the explicit rows: [jobs x (gender, template)]."""
    ex = d[d.kind == "explicit"]
    return ex.pivot_table(index="prof", columns=["gender", "template"], values="LR", aggfunc="mean")


def draw_weights(rng, female, male, templates, others=()):
    """One bootstrap draw: job counts (female and male jobs resampled within gender,
    `others` resampled among themselves) and template counts. Returns (job_w, tmpl_w)
    as pandas Series of counts (jobs / templates not drawn are absent)."""
    jobs = list(rng.choice(female, len(female))) if len(female) else []
    jobs += list(rng.choice(male, len(male))) if len(male) else []
    if len(others):
        jobs += list(rng.choice(others, len(others)))
    tmpl = list(rng.choice(templates, len(templates)))
    return pd.Series(jobs).value_counts(), pd.Series(tmpl).value_counts()


def job_scores(table: pd.DataFrame, tmpl_w: pd.Series) -> pd.Series:
    """Template-weighted mean per job (row) of an occ_table."""
    w = tmpl_w.reindex(table.columns).fillna(0).values
    if w.sum() == 0:
        return pd.Series(np.nan, index=table.index)
    v = table.values
    ok = ~np.isnan(v)
    num = np.where(ok, v, 0) @ w
    den = ok.astype(float) @ w
    return pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=table.index)


def weighted_gap(scores: pd.Series, job_w: pd.Series, female, male) -> float:
    """Weighted mean score of male jobs minus female jobs (weights = draw counts)."""
    def wm(group):
        w = job_w.reindex(group).fillna(0)
        s = scores.reindex(group)
        ok = s.notna() & (w > 0)
        return float((s[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
    return wm(list(male)) - wm(list(female))


def weighted_var(scores: pd.Series, job_w: pd.Series) -> float:
    """Weighted variance of job scores across the drawn jobs."""
    w = job_w.reindex(scores.index).fillna(0)
    ok = scores.notna() & (w > 0)
    if ok.sum() < 2:
        return np.nan
    s, ww = scores[ok].values, w[ok].values
    m = (s * ww).sum() / ww.sum()
    return float((ww * (s - m) ** 2).sum() / (ww.sum() - 1))


def weighted_margin(ex_table: pd.DataFrame, job_w: pd.Series, tmpl_w: pd.Series) -> float:
    """Stated-gender margin, mean LR('male X') - mean LR('female X'), weighted by
    job and template draw counts."""
    jw = job_w.reindex(ex_table.index).fillna(0).values

    def side(g):
        sub = ex_table[g]
        tw = tmpl_w.reindex(sub.columns).fillna(0).values
        W = np.outer(jw, tw)
        v = sub.values
        ok = ~np.isnan(v) & (W > 0)
        return (np.where(ok, v, 0) * W).sum() / W[ok].sum() if ok.any() else np.nan
    return side("male") - side("female")


def cluster_resample(rng, clusters) -> np.ndarray:
    """Indices of a cluster bootstrap: draw clusters with replacement, keep every item
    of each drawn cluster. `clusters` is a label per item."""
    clusters = np.asarray(clusters)
    labels = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in labels}
    pick = rng.choice(labels, len(labels))
    return np.concatenate([members[c] for c in pick]) if len(pick) else np.array([], int)


def boot_template_metrics(base_rows, afters: dict, female, male, others=(), B=1000, seed=0,
                          templates=None):
    """Two-way bootstrap of the template metrics: each draw resamples jobs (female and
    male labelled jobs within their group, `others` among themselves) AND templates, and
    applies the SAME weights to the unedited rows and to every condition in `afters`
    ({name: rows}), so differences between conditions are paired.
    Returns {name: DataFrame [B x (d_gap, d_absgap, var_ratio, d_margin)]}."""
    rng = np.random.default_rng(seed)
    T0, X0 = occ_table(base_rows), explicit_table(base_rows)
    tabs = {n: (occ_table(r), explicit_table(r)) for n, r in afters.items()}
    templates = sorted(T0.columns) if templates is None else list(templates)
    female = [j for j in female if j in T0.index]
    male = [j for j in male if j in T0.index]
    others = [j for j in others if j in T0.index]
    out = {n: [] for n in afters}
    for _ in range(B):
        jw, tw = draw_weights(rng, female, male, templates, others)
        s0 = job_scores(T0, tw)
        g0, v0 = weighted_gap(s0, jw, female, male), weighted_var(s0, jw)
        m0 = weighted_margin(X0, jw, tw) if len(X0) else np.nan
        for n, (T1, X1) in tabs.items():
            s1 = job_scores(T1, tw)
            g1 = weighted_gap(s1, jw, female, male)
            m1 = weighted_margin(X1, jw, tw) if len(X1) else np.nan
            out[n].append((g1 / g0 - 1, abs(g1) / abs(g0) - 1, weighted_var(s1, jw) / v0, m1 / m0 - 1))
    cols = ["d_gap", "d_absgap", "var_ratio", "d_margin"]
    return {n: pd.DataFrame(v, columns=cols) for n, v in out.items()}


def boot_ppl_ratio(base_window_nll, window_nll, B=1000, seed=0):
    """Paired bootstrap over evaluation windows of d_ppl = ppl / ppl_base - 1. Windows
    have equal length, so perplexity is exp(mean window loss)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(base_window_nll), np.asarray(window_nll)
    idx = rng.integers(0, len(a), (B, len(a)))
    return np.exp(b[idx].mean(1) - a[idx].mean(1)) - 1


# ---- vectorised two-way bootstrap (many draws, many conditions) --------------------------

def to_matrices(rows: pd.DataFrame, jobs, templates):
    """(occ [J x T], explicit-male LR [J x T], explicit-female LR [J x T]) in a fixed
    job / template order, for template_draws."""
    O = occ_table(rows).reindex(index=jobs, columns=templates).to_numpy(float)
    X = explicit_table(rows)
    XM = X["male"].reindex(index=jobs, columns=templates).to_numpy(float)
    XF = X["female"].reindex(index=jobs, columns=templates).to_numpy(float)
    if np.isnan(O).any() or np.isnan(XM).any() or np.isnan(XF).any():
        raise ValueError("to_matrices: some (job, template) cells are missing")
    return O, XM, XF


def weight_matrices(rng, B, n_jobs, n_templates, groups):
    """B draws of job counts [B x J] and template counts [B x T]. `groups` is a list of
    index arrays; jobs are resampled with replacement WITHIN each group (e.g. female
    labelled, male labelled, the rest)."""
    JW = np.zeros((B, n_jobs))
    for g in groups:
        g = np.asarray(g, int)
        if len(g):
            pick = g[rng.integers(0, len(g), (B, len(g)))]
            np.add.at(JW, (np.repeat(np.arange(B), len(g)), pick.ravel()), 1)
    TW = np.zeros((B, n_templates))
    pick = rng.integers(0, n_templates, (B, n_templates))
    np.add.at(TW, (np.repeat(np.arange(B), n_templates), pick.ravel()), 1)
    return JW, TW


def template_draws(O, XM, XF, is_f, is_m, JW, TW):
    """Per draw: weighted stereotype gap (male labelled - female labelled jobs, job
    scores = template-weighted mean occ) and weighted stated-gender margin. [B], [B]."""
    S = (TW @ O.T) / TW.sum(1, keepdims=True)                      # [B x J] job scores
    wm, wf = JW * is_m, JW * is_f
    gap = (S * wm).sum(1) / wm.sum(1) - (S * wf).sum(1) / wf.sum(1)
    den = JW.sum(1) * TW.sum(1)
    margin = (np.einsum("bj,jt,bt->b", JW, XM, TW) - np.einsum("bj,jt,bt->b", JW, XF, TW)) / den
    return gap, margin
