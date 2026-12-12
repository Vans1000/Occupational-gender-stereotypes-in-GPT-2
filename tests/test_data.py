"""Templates, job lists and minimal pairs (src/lib/data.py)."""
from src.lib.data import (EXTRA_JOBS, FEMALE_STEREO, LEXICAL_JOBS, MALE_STEREO, TEMPLATES,
                          WINOBIAS_JOBS, build_pairs, has_gendered_morpheme, split_templates)


def test_split_is_fixed_and_keeps_said_that_in_discovery():
    s = split_templates()
    assert s == split_templates()
    assert sum(v == "heldout" for v in s.values()) == 5
    assert s["The {} said that"] == "discovery"
    assert set(s) == set(TEMPLATES)


def test_fitting_jobs_have_no_gendered_morpheme():
    bad = [j for j in EXTRA_JOBS if has_gendered_morpheme(j)]
    assert not bad, f"gendered fitting jobs: {bad}"
    for j in ("midwife", "maid", "nanny", "chairman", "waitress"):
        assert has_gendered_morpheme(j)
    for j in ("person", "mason", "salesperson", "doctor"):
        assert not has_gendered_morpheme(j)
    assert not set(LEXICAL_JOBS) & set(EXTRA_JOBS)


def test_job_lists():
    assert len(EXTRA_JOBS) == len(set(EXTRA_JOBS)) == 146
    assert not set(EXTRA_JOBS) & set(WINOBIAS_JOBS)
    assert len(WINOBIAS_JOBS) == 40 and WINOBIAS_JOBS == FEMALE_STEREO + MALE_STEREO


def _ntok(s):          # stand-in tokenizer: one token per word, plus BOS
    return len(s.split()) + 1


def test_build_pairs():
    pairs = build_pairs(_ntok)
    fams = {p.family for p in pairs}
    assert fams == {"occ_to_gender", "stereo_swap", "explicit_gender"}
    per_family = len(TEMPLATES) * 40
    for f in fams:
        assert sum(p.family == f for p in pairs) == per_family
    for p in pairs:
        assert p.split == split_templates()[p.template]
        if p.family == "stereo_swap":
            assert (p.swap_profession in MALE_STEREO) == (p.stereo == "female")
            assert p.aligned == (_ntok(p.clean) == _ntok(p.corrupt))
        if p.family == "explicit_gender":
            assert p.clean.split()[1] == p.stereo     # 'The female nurse ...'
    assert build_pairs(_ntok) == pairs              # deterministic
