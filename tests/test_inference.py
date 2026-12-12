"""Bootstrap p-values, Holm correction, null p-values, dominance (src/lib/inference.py)."""
import numpy as np

from src.lib.inference import boot_p, dominated, holm, min_boot_p, null_p


def test_holm_known_values():
    p = [0.01, 0.04, 0.03, np.nan]
    adj = holm(p)
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_holm_monotone_and_capped():
    rng = np.random.default_rng(0)
    p = rng.random(50)
    adj = holm(p)
    order = np.argsort(p)
    assert (np.diff(adj[order]) >= -1e-12).all() and (adj <= 1).all() and (adj >= p).all()


def test_boot_p():
    assert boot_p(np.ones(999)) == min_boot_p(999)
    assert boot_p(np.r_[-np.ones(500), np.ones(500)]) == 1.0
    assert np.isnan(boot_p([np.nan, np.nan]))


def test_null_p_has_plus_one():
    assert null_p(np.ones(20), 0.0) == 1 / 21                   # no null beats it: not 0
    assert null_p(np.zeros(20), 0.0) == 1.0
    assert null_p([0.5, -1.0, 2.0], 0.0, better="lower") == 2 / 4
    assert null_p([0.5, -1.0, 2.0], 0.0, better="higher") == 3 / 4


def test_dominated_with_tolerance():
    good = np.array([[1.0, 1.0], [1.05, 1.0], [0.0, 0.0]])
    assert dominated(good) == [[1], [], [0, 1]]
    tol = np.full_like(good, 0.1)                 # 0.05 is inside the noise
    assert dominated(good, tol) == [[], [], [0, 1]]
