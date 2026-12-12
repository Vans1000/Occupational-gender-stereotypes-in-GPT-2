"""Where every stage writes. One place, so output names stay consistent.

outputs/
  s1_localise/ ... s7_generality/        results of each stage: <script>_<what>[_<tag>].csv|json|png|pt
                                         (tag = sets file or model, e.g. _zero, _mean)
  models/<name>/                         fine-tuned models and downloaded checkpoints
  logs/<run-id>/stageN.log               console output of each stage (written by run_all.sh)
  cache/                                 downloaded datasets, token masks (safe to delete)
  run_manifest.jsonl                     one line per script run: args, versions, load path
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]         # the project folder (src/lib/paths.py -> ../..)
# Anchored to the project folder, so running a script from another directory
# cannot create a second, partial outputs tree. GBIAS_OUT moves the whole tree (the smoke
# test uses it so a quick run never overwrites real results); relative paths are taken
# from the project folder.
OUT = str(ROOT / os.environ.get("GBIAS_OUT", "outputs"))
MODELS = os.path.join(OUT, "models")
LOGS = os.path.join(OUT, "logs")
CACHE = os.path.join(OUT, "cache")

STAGES = {
    "s1_localise": "where is the stereotype? baseline, patching, ablation sets, head stability",
    "s2_ablation": "does ablating whole components debias? held-out, random controls, cost",
    "s3_direction": "remove a direction instead: naive, validation, generalising edit, benchmarks",
    "s4_mechanism": "how does the edit work? path patching, receiver values, SAE features",
    "s5_comparison": "is it better than standard debiasing? baselines, CDA + edit, statistics",
    "s6_behaviour": "beyond next-token templates: generation, names, 'they'",
    "s7_generality": "other models: GPT-2 medium / large, Pythia training checkpoints",
}


def stage_dir(stage: str) -> str:
    """outputs/<stage>. Does not create it; scripts call os.makedirs in main()."""
    if stage not in STAGES:
        raise KeyError(f"unknown stage {stage!r}; known: {list(STAGES)}")
    return os.path.join(OUT, stage)


def sets_file(tag: str = "zero") -> str:
    """The ablation sets chosen in stage 1 (select_sets.py), read by later stages."""
    return os.path.join(stage_dir("s1_localise"), f"sets_{tag}.json")


def model_dir(name: str, for_writing: bool = False) -> str:
    """outputs/models/<name>; creates outputs/models/ when for_writing."""
    if for_writing:
        os.makedirs(MODELS, exist_ok=True)
    return os.path.join(MODELS, name)


def _choices():
    try:
        from src.lib.choices import as_dict
        return as_dict()
    except Exception:  # noqa: BLE001
        return None


def record_run(**info) -> None:
    """Append one JSON line to outputs/run_manifest.jsonl: script, arguments,
    time, platform and package versions, plus anything passed in."""
    import datetime
    import json
    import platform
    import sys
    from importlib import metadata
    vers = {}
    for pkg in ("torch", "transformer_lens", "transformers", "datasets", "pandas", "numpy", "sae_lens"):
        try:
            vers[pkg] = metadata.version(pkg)
        except Exception:  # noqa: BLE001
            vers[pkg] = None
    line = dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
                script=os.path.basename(sys.argv[0]), argv=sys.argv[1:],
                python=platform.python_version(), platform=platform.platform(),
                versions=vers, choices=_choices(), **info)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "run_manifest.jsonl"), "a") as f:
        f.write(json.dumps(line, default=str) + "\n")
