"""Two-way (jobs x templates) bootstrap helpers (src/lib/resample.py)."""
import numpy as np
import pandas as pd
import pytest

from src.lib.resample import (boot_ppl_ratio, boot_template_metrics, cluster_resample, explicit_table,
                              job_scores, occ_table, template_draws, to_matrices, weight_matrices,
                              weighted_gap, weighted_margin)

T = [f"t{i}" for i in range(5)]
F = [f"f{i}" for i in range(6)]
M = [f"m{i}" for i in range(7)]
O = [f"o{i}" for i in range(4)]


def rows(seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for t in T:
        out.append(dict(kind="neutral", template=t, prof="person", gender=None, LR=0.3))
        for j in F + M + O:
            lean = {"f": -1.0, "m": 1.0, "o": 0.0}[j[0]]
            out.append(dict(kind="stereo", template=t, prof=j, gender=None,
                            LR=0.3 + scale * lean + rng.normal(0, 0.1)))
            for g in ("female", "male"):
                out.append(dict(kind="explicit", template=t, prof=j, gender=g,
                                LR=(2.0 if g == "male" else -2.0) + rng.normal(0, 0.1)))
    return pd.DataFrame(out)


def test_occ_table_uses_each_folds_neutral():
    d = rows()
    keep0 = d.kind.eq("neutral") | d.prof.isin(F)            # fold 0: female jobs
    keep1 = d.kind.eq("neutral") | d.prof.isin(M + O)        # fold 1: the rest, its own neutral
    d1 = d[keep1].copy()
    d1.loc[d1.kind.isin(["neutral", "stereo"]), "LR"] += 5   # shifted, as a different edit would
    b = occ_table(pd.concat([d[keep0].assign(fold=0), d1.assign(fold=1)]))
    a = occ_table(d).reindex(index=b.index, columns=b.columns)
    assert np.allclose(a.values, b.values)


def test_vectorised_matches_pandas():
    d = rows()
    jobs = F + M + O
    O_, XM, XF = to_matrices(d, jobs, T)
    is_f, is_m = np.isin(jobs, F).astype(float), np.isin(jobs, M).astype(float)
    groups = [np.flatnonzero(is_f), np.flatnonzero(is_m), np.flatnonzero(np.isin(jobs, O))]
    JW, TW = weight_matrices(np.random.default_rng(1), 4, len(jobs), len(T), groups)
    g, m = template_draws(O_, XM, XF, is_f, is_m, JW, TW)
    for b in range(4):
        jw = pd.Series(JW[b], index=jobs)
        tw = pd.Series(TW[b], index=T)
        jw, tw = jw[jw > 0], tw[tw > 0]
        assert g[b] == pytest.approx(weighted_gap(job_scores(occ_table(d), tw), jw, F, M))
        assert m[b] == pytest.approx(weighted_margin(explicit_table(d), jw, tw))


def test_weights_resample_within_groups():
    groups = [np.arange(0, 6), np.arange(6, 13)]
    JW, TW = weight_matrices(np.random.default_rng(0), 50, 13, 5, groups)
    assert (JW[:, :6].sum(1) == 6).all() and (JW[:, 6:].sum(1) == 7).all() and (TW.sum(1) == 5).all()


def test_absolute_gap_does_not_reward_overshoot():
    base = rows(scale=1.0)
    half, flip = rows(scale=0.5), rows(scale=-1.4)      # same noise draws, different lean
    r = boot_template_metrics(base, {"half": half, "flip": flip}, F, M, O, B=200)
    assert r["flip"].d_gap.median() < r["half"].d_gap.median()        # signed: flip looks 'better'
    assert r["flip"].d_absgap.median() > r["half"].d_absgap.median()  # absolute: it is not
    assert r["half"].d_margin.abs().max() < 1e-9


def test_cluster_resample_keeps_clusters_whole():
    labels = np.array(["a", "a", "b", "c", "c", "c"])
    idx = cluster_resample(np.random.default_rng(0), labels)
    for c in set(labels[idx]):
        assert (labels[idx] == c).sum() % (labels == c).sum() == 0


def test_boot_ppl_ratio():
    a = np.full(30, 3.0)
    d = boot_ppl_ratio(a, a + np.log(1.1), B=100)
    assert np.allclose(d, 0.1)
