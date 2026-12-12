"""The pre-flight check finds every value a stage script needs (src/lib/choices.py)."""
import textwrap

import pytest

import src.lib.choices as choices

EXPECTED = {
    "s1_localise.baseline": set(),
    "s1_localise.head_stability": {"EXCLUDED_TEMPLATES"},
    "s1_localise.patching": set(),
    "s1_localise.select_sets": set(),
    "s2_ablation.heldout": set(),
    "s2_ablation.plot_tradeoff": set(),
    "s2_ablation.tradeoff": set(),
    "s3_direction.benchmarks": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s3_direction.general": {"EXCLUDED_TEMPLATES", "NAIVE_MLPS"},
    "s3_direction.naive": {"NAIVE_MLPS"},
    "s3_direction.naive_validate": {"NAIVE_MLPS"},
    "s3_direction.positions": {"EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s4_mechanism.path_patching": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "MAIN_LAYER", "RECEIVERS"},
    "s4_mechanism.receiver_values": {"EXCLUDED_TEMPLATES", "MAIN_LAYER", "RECEIVERS"},
    "s4_mechanism.sae": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "MAIN_LAYER"},
    "s5_comparison.baselines": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s5_comparison.cda_plus_edit": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "MAIN_LAYER"},
    "s5_comparison.plot_baselines": {"ALT_LAYER", "LEACE_LAYER", "MAIN_LAYER"},
    "s5_comparison.stats": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s6_behaviour.generation": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s6_behaviour.names": {"ALT_LAYER", "EXCLUDED_TEMPLATES", "LEACE_LAYER", "MAIN_LAYER"},
    "s6_behaviour.they": {"EXCLUDED_TEMPLATES", "MAIN_LAYER"},
    "s7_generality.plot_scale": set(),
    "s7_generality.pythia": {"EXCLUDED_TEMPLATES"},
    "s7_generality.scale": {"EXCLUDED_TEMPLATES"},
}


@pytest.mark.parametrize("script", sorted(EXPECTED))
def test_stage_needs(script):
    assert choices.needs(f"src.stages.{script}") == EXPECTED[script]


def test_every_stage_script_is_listed():
    found = {f"{p.parent.name}.{p.stem}" for p in (choices.ROOT / "src" / "stages").glob("*/*.py")
             if p.stem != "__init__"}
    assert found == set(EXPECTED), "add new stage scripts to EXPECTED"


@pytest.mark.parametrize("body,want", [
    ("from src.lib import choices\nx = choices.MAIN_LAYER\n", {"MAIN_LAYER"}),
    ("from src.lib import choices as c\nx = c.EDIT_LAYERS\n", {"ALT_LAYER", "MAIN_LAYER"}),
    ("import src.lib.choices as cc\nx = cc.RECEIVERS\n", {"RECEIVERS"}),
    ("from src.lib.choices import require\ndef main():\n    require('LEACE_LAYER')\n", {"LEACE_LAYER"}),
    ("NEEDS = ('NAIVE_MLPS',)\n", {"NAIVE_MLPS"}),
    ("from src.lib.data import KEPT_TEMPLATES\n", {"EXCLUDED_TEMPLATES"}),
])
def test_access_patterns(tmp_path, monkeypatch, body, want):
    (tmp_path / "src" / "fake").mkdir(parents=True)
    (tmp_path / "src" / "fake" / "script.py").write_text(textwrap.dedent(body))
    real = choices.ROOT
    # library modules are read from the real tree, the script from tmp_path
    monkeypatch.setattr(choices, "ROOT", tmp_path)
    for lib in ("choices", "data", "paths"):
        (tmp_path / "src" / "lib").mkdir(parents=True, exist_ok=True)
        (tmp_path / "src" / "lib" / f"{lib}.py").write_text((real / "src" / "lib" / f"{lib}.py").read_text())
    assert choices.needs("src.fake.script") == want
