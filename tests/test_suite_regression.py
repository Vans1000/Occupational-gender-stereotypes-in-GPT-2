"""Regression test with the real model: Suite reproduces a direct computation.

Skipped unless torch and transformer_lens are installed, GPT-2 small can be loaded and
EXCLUDED_TEMPLATES is set in src/lib/choices.py. Slow (~1 min on CPU)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")
choices = pytest.importorskip("src.lib.choices")
if choices._SET["EXCLUDED_TEMPLATES"] is None:
    pytest.skip("EXCLUDED_TEMPLATES not set", allow_module_level=True)


@pytest.fixture(scope="module")
def setup():
    from src.lib.evalsuite import Suite
    from src.lib.scoring import load_model
    model = load_model("gpt2-small", device="cpu")
    return model, Suite(model, parts=("templates",))


def test_unedited_row_is_identity(setup):
    model, S = setup
    r = S.evaluate(model)
    assert r["d_gap25"] == pytest.approx(0, abs=1e-6) and r["d_absgap25"] == pytest.approx(0, abs=1e-6)
    assert r["var_ratio"] == pytest.approx(1) and r["d_margin"] == pytest.approx(0, abs=1e-6)


def test_suite_matches_direct_computation(setup):
    """Suite.fit / Suite.evaluate == the stand-alone code earlier stage scripts used."""
    from src.lib.data import EXTRA_JOBS, WINOBIAS_JOBS
    from src.lib.directions import (build_rows, collect, edit_hooks, fit, metrics_vs, occ_scores,
                                    with_lr)
    from src.lib.evalsuite import DISC, HELD, JOBS
    from src.lib.scoring import n_tokens_fn
    model, S = setup
    n_tok, L = n_tokens_fn(model), 3
    base_disc = with_lr(model, build_rows(JOBS, DISC), n_tok)
    y = occ_scores(base_disc)
    st = base_disc[(base_disc.kind == "stereo") & base_disc.prof.isin(EXTRA_JOBS)]
    hk = f"blocks.{L}.hook_resid_post"
    A = collect(model, list(st.prompt), [n_tok(f"The {j}") - 1 for j in st.prof], [hk])
    F_old = {hk: fit(A[hk], st.prof.map(y).values, "meandiff", 0.1)}
    F_new = S.fit(model, [L], "meandiff")
    assert torch.allclose(F_old[hk]["a"], F_new[hk]["a"], atol=1e-6)
    f25 = [j for j in WINOBIAS_JOBS[:20] if y[j] <= -0.3]
    m25 = [j for j in WINOBIAS_JOBS[20:] if y[j] >= 0.3]
    rows = build_rows(WINOBIAS_JOBS, HELD)
    b = with_lr(model, rows, n_tok)
    d = with_lr(model, rows, n_tok, edit_hooks(F_old, [hk], next(model.parameters()).device))
    old = metrics_vs(occ_scores(b), occ_scores(d), b[b.kind != "neutral"], d, f25, m25)
    new = S.evaluate(model, S.hooks(F_new, [L], next(model.parameters()).device))
    for k in old:
        assert np.isclose(old[k], new[k], atol=1e-5), k
