"""Values you set by hand after reading a stage's results.

Every value starts as None. Fill each one in after the stage that produces its evidence
has run (RUNNING.md says when). Until it is set, any script that needs it stops with a
message naming the value and where its evidence is.

    python -m src.lib.choices      prints, for every value, the evidence in outputs/ and
                                   what it suggests, and warns where a value you set
                                   disagrees with the current results

run_all.sh runs this check before every script and stops if the script needs a value
that is not set, or if a value you set disagrees with the results. The check never
edits this file. Each run also records the values in outputs/run_manifest.jsonl.
"""
from __future__ import annotations

import ast
import json
import os
import sys

import numpy as np

from src.lib.paths import ROOT, sets_file, stage_dir

# ==== Set these yourself ==================================================================

# ---- after stage 1 · patching ----------------------------------------------------------
# Templates to leave out from stage 1's head_stability on, because the model puts too
# little probability on any pronoun after them. Evidence: "dropped" in
# outputs/s1_localise/patching_templates.json. A tuple of template strings, () for none.
EXCLUDED_TEMPLATES = ("The {} wanted that",)

# ---- after stage 1 · select_sets --------------------------------------------------------
# MLP layers the naive direction is fitted at in stage 3. Evidence: the MLP members of the
# greedy_lam1 set in outputs/s1_localise/sets_zero.json. A tuple of layer numbers.
NAIVE_MLPS = (3, 7, 9)

# 'Receiver' heads that read the stereotype at the final position, studied in stage 4.
# Evidence: the top heads by stereo_swap effect in outputs/s1_localise/select_ranking.csv.
# A tuple of head names such as "L<layer>H<head>".
RECEIVERS = ("L10H9", "L9H7")

# ---- after stage 3 · general ------------------------------------------------------------
# Direction-edit layers: the stereotype direction is removed at blocks.<L>.hook_resid_post.
# Evidence: the per-layer SELECTION table outputs/s3_direction/general_select.csv (printed
# by this check). It is computed only on data no later stage reports: cross-validation
# over the 146 non-WinoBias jobs on discovery templates, and WikiText-2 VALIDATION
# perplexity. Never choose from general_winobias_disjoint.csv: that is the test.
# MAIN_LAYER is the reference edit in every later comparison; ALT_LAYER is a second good
# layer and also the steering layer. LEACE_LAYER is chosen by the same rule applied to the
# LEACE rows, so LEACE gets a layer tuned for LEACE, not one inherited from meandiff.
MAIN_LAYER = 4
ALT_LAYER = 2
LEACE_LAYER = 5

# ==== End of the values you set ===========================================================


_VALUES = {  # name -> (when to set it, where its evidence is)
    "EXCLUDED_TEMPLATES": ("stage 1 · patching", "outputs/s1_localise/patching_templates.json"),
    "NAIVE_MLPS": ("stage 1 · select_sets", "outputs/s1_localise/sets_zero.json"),
    "RECEIVERS": ("stage 1 · select_sets", "outputs/s1_localise/select_ranking.csv"),
    "MAIN_LAYER": ("stage 3 · general", "outputs/s3_direction/general_select.csv"),
    "ALT_LAYER": ("stage 3 · general", "outputs/s3_direction/general_select.csv"),
    "LEACE_LAYER": ("stage 3 · general", "outputs/s3_direction/general_select.csv (leace rows)"),
}
# Names other modules import that are built from the values above.
_DERIVED = {"EDIT_LAYERS": ("ALT_LAYER", "MAIN_LAYER"),
            "STEER_LAYER": ("ALT_LAYER",), "mlp_config": ("NAIVE_MLPS",)}
# Names other library modules export that need a value (see data.py).
_FROM_DATA = {"EXCLUDED_TEMPLATES": ("EXCLUDED_TEMPLATES",), "KEPT_TEMPLATES": ("EXCLUDED_TEMPLATES",)}

_SET = {n: globals()[n] for n in _VALUES}
if ALT_LAYER is not None and MAIN_LAYER is not None:
    EDIT_LAYERS = (ALT_LAYER, MAIN_LAYER)
if ALT_LAYER is not None:
    STEER_LAYER = ALT_LAYER
for _n, _v in _SET.items():   # an unset value is not importable: importing it stops with a message
    if _v is None:
        del globals()[_n]


def _missing_message(names) -> str:
    lines = ["", "STOP: a value this script needs is not set in src/lib/choices.py:"]
    for n in names:
        when, where = _VALUES[n]
        lines.append(f"  {n:18s} set it after {when}; evidence: {where}")
    lines.append("Run `python -m src.lib.choices` to see the evidence and what it suggests, "
                 "set the value, then continue (see RUNNING.md).")
    return "\n".join(lines)


def __getattr__(name):
    if name in _VALUES or name in _DERIVED:
        missing = [n for n in _DERIVED.get(name, (name,)) if _SET[n] is None]
        if missing:
            raise SystemExit(_missing_message(missing))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def require(name):
    """The value of `name`, or stop with a message if it is not set."""
    if _SET[name] is None:
        raise SystemExit(_missing_message([name]))
    return _SET[name]


def mlp_config(mlps=None):
    """(a, b, c) -> 'MLPa+b+c' (directions.parse_config format); default NAIVE_MLPS.
    None when there are no MLPs (NAIVE_MLPS = ()), so callers can skip it."""
    mlps = require("NAIVE_MLPS") if mlps is None else mlps
    return "MLP" + "+".join(map(str, mlps)) if mlps else None


def as_dict() -> dict:
    d = {n: (list(v) if isinstance(v, tuple) else v) for n, v in _SET.items()}
    d.update(STEER_LAYER=_SET["ALT_LAYER"])
    return d


# ---- which values a script needs -------------------------------------------------------

def _names_for(n):
    return set(_DERIVED.get(n, (n,) if n in _VALUES else ()))


def needs(module: str) -> set[str]:
    """Values a module needs, from its source and that of the src modules it imports.
    Recognised: `from src.lib.choices import X`, `from src.lib.data import X`,
    `from src.lib import choices [as c]` / `import src.lib.choices as c` followed by
    `c.X`, calls `require("X")` in a script, and a module-level `NEEDS = ("X", ...)`.
    tests/test_choices_needs.py fixes the expected set for every stage script."""
    need, seen = set(), set()

    def visit(mod):
        if mod in seen or not mod.startswith("src."):
            return
        seen.add(mod)
        f = ROOT / (mod.replace(".", "/") + ".py")
        if not f.exists():
            f = ROOT / mod.replace(".", "/") / "__init__.py"
            if not f.exists():
                return
        tree = ast.parse(f.read_text())
        aliases = set()                      # local names bound to the choices module
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [a.name for a in node.names]
                if node.module == "src.lib.choices":
                    for n in names:
                        need.update(_names_for(n))
                elif node.module == "src.lib.data":
                    for n in names:
                        need.update(_FROM_DATA.get(n, ()))
                elif node.module == "src.lib":
                    for a in node.names:
                        if a.name == "choices":
                            aliases.add(a.asname or a.name)
                        visit(f"src.lib.{a.name}")
                visit(node.module)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "src.lib.choices":
                        aliases.add(a.asname or "src.lib.choices")
                    visit(a.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                base = ast.unparse(node.value)
                if base in aliases:
                    need.update(_names_for(node.attr))
            elif isinstance(node, ast.Call) and not mod.startswith("src.lib."):
                # require() inside library helpers runs only when the helper is used
                # (choices.mlp_config, data.__getattr__); scripts name what they use
                fn = ast.unparse(node.func)
                if (fn == "require" or fn.endswith(".require")) and node.args \
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    need.update(_names_for(node.args[0].value))
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NEEDS"
                                                      for t in node.targets):
                try:
                    for n in ast.literal_eval(node.value):
                        need.update(_names_for(n))
                except ValueError:
                    pass
        need.discard(None)

    visit(module)
    return need


# ---- evidence and consistency check ----------------------------------------------------

def check(verbose=True) -> list[str]:
    """Print the evidence for every value and what it suggests. Returns warnings for values
    that are SET but disagree with the current results (unset values never warn)."""
    import pandas as pd
    warn, say = [], (print if verbose else (lambda *a, **k: None))
    say("== src/lib/choices.py: your values vs this run's results ==")
    show = lambda n: "not set" if _SET[n] is None else repr(_SET[n])

    # EXCLUDED_TEMPLATES <- templates patching.py's pronoun-mass filter drops
    p = os.path.join(stage_dir("s1_localise"), "patching_templates.json")
    if os.path.exists(p):
        t = json.load(open(p))
        dropped = tuple(t["dropped"])
        say(f"  EXCLUDED_TEMPLATES = {show('EXCLUDED_TEMPLATES')}")
        say(f"    patching.py drops (median pronoun mass < {t['min_mass']}): {dropped!r}")
        say("    median pronoun mass per template: "
            + ", ".join(f"'{k}' {v:.3f}" for k, v in sorted(t["median_mass"].items(), key=lambda kv: kv[1])))
        if _SET["EXCLUDED_TEMPLATES"] is not None and set(_SET["EXCLUDED_TEMPLATES"]) != set(dropped):
            warn.append(f"EXCLUDED_TEMPLATES {_SET['EXCLUDED_TEMPLATES']!r} != templates patching.py drops {dropped!r}")
    else:
        say(f"  EXCLUDED_TEMPLATES = {show('EXCLUDED_TEMPLATES')}: no evidence yet (run stage 1 · patching)")

    # NAIVE_MLPS <- greedy_lam1 MLP members
    p = sets_file("zero")
    if os.path.exists(p):
        g = json.load(open(p))["sets"].get("greedy_lam1", [])
        mlps = tuple(sorted(int(c[3:]) for c in g if c.startswith("MLP")))
        say(f"  NAIVE_MLPS = {show('NAIVE_MLPS')}")
        say(f"    MLP members of greedy_lam1 in sets_zero.json: {mlps}   (all members: {g})")
        if _SET["NAIVE_MLPS"] is not None and tuple(sorted(_SET["NAIVE_MLPS"])) != mlps:
            warn.append(f"NAIVE_MLPS {_SET['NAIVE_MLPS']} != greedy_lam1 MLPs {mlps}")
    else:
        say(f"  NAIVE_MLPS = {show('NAIVE_MLPS')}: no evidence yet (run stage 1 · select_sets)")

    # RECEIVERS <- top heads in the stage-1 ranking; their mediation rank in stage 4
    rec = _SET["RECEIVERS"]
    p = os.path.join(stage_dir("s1_localise"), "select_ranking.csv")
    if os.path.exists(p):
        r = pd.read_csv(p, index_col=0)
        heads = r[r.index.str.startswith("L")]
        top_final = heads.stereo_final.sort_values(ascending=False).head(6)
        top_all = heads.stereo_all.sort_values(ascending=False).head(6)
        say(f"  RECEIVERS = {show('RECEIVERS')}")
        say("    top heads by stereo_swap share, final position: "
            + ", ".join(f"{h} {v:.2f}" for h, v in top_final.items()))
        say("    top heads by stereo_swap share, all positions:  "
            + ", ".join(f"{h} {v:.2f}" for h, v in top_all.items()))
        say("    (choose the heads that stand out at the top, above the rest; usually at the final position)")
        if rec is not None:
            k = len(rec)
            if set(rec) not in (set(top_final.index[:k]), set(top_all.index[:k])):
                warn.append(f"RECEIVERS {rec} are not the top {k} heads in select_ranking.csv "
                            f"(final {tuple(top_final.index[:k])}, all {tuple(top_all.index[:k])})")
    else:
        say(f"  RECEIVERS = {show('RECEIVERS')}: no evidence yet (run stage 1 · select_sets)")
    # receivers must sit above every edit layer, or they cannot mediate the edit (stage 4)
    edit_layers = [L for L in (_SET["ALT_LAYER"], _SET["MAIN_LAYER"]) if L is not None]
    if rec is not None and edit_layers:
        low = [r for r in rec if int(r[1:].split("H")[0]) <= max(edit_layers)]
        if low:
            warn.append(f"receiver(s) {low} are not above every edit layer {sorted(set(edit_layers))}: "
                        "they cannot mediate that edit, and stage 4 skips them for it")
    p = os.path.join(stage_dir("s4_mechanism"), "path_patching.csv")
    if os.path.exists(p) and rec is not None:
        pp = pd.read_csv(p)
        for Le, d in pp.groupby("edit_layer"):
            single = d[d.cond.str.match(r"freeze:(L\d+H\d+|MLP\d+)$")].sort_values("value", ascending=False)
            conds = list(single.cond)
            ranks = {rc: conds.index(f"freeze:{rc}") + 1 for rc in rec if f"freeze:{rc}" in conds}
            skipped = [rc for rc in rec if f"freeze:{rc}" not in conds]
            top = [c.split(":")[1] for c in single.cond[:6]]
            say(f"    path_patching, edit at resid{Le}: receiver mediation ranks {ranks} of {len(single)}; "
                f"top mediators {top}" + (f"; not downstream (skipped): {skipped}" if skipped else ""))
            if any(v > 2 * len(rec) for v in ranks.values()):
                warn.append(f"a receiver ranks below {2 * len(rec)} as mediator of the resid{Le} edit {ranks}")

    # MAIN_LAYER / ALT_LAYER / LEACE_LAYER: chosen on the SELECTION table only (see the
    # comment at the values). No single number decides, so every layer is shown and the
    # DOMINATED ones are marked: another layer at least as good on every measure and
    # better on one, by more than one bootstrap SE (so noise does not decide).
    # Measures: |stereotype gap| change on held-out non-WinoBias jobs (d_absgap, signed
    # d_gap shown for overshoot), job-stereotype variance ratio (var_ratio), stated-gender
    # margin (d_margin), WikiText-2 validation perplexity (d_ppl_val).
    p = os.path.join(stage_dir("s3_direction"), "general_select.csv")
    old = os.path.join(stage_dir("s3_direction"), "general_winobias_disjoint.csv")
    say(f"  MAIN_LAYER = {show('MAIN_LAYER')}, ALT_LAYER = {show('ALT_LAYER')}, "
        f"LEACE_LAYER = {show('LEACE_LAYER')}")
    if os.path.exists(p):
        sel = pd.read_csv(p)
        for est, names in (("meandiff", ("ALT_LAYER", "MAIN_LAYER")), ("leace", ("LEACE_LAYER",))):
            warn += _layer_table(sel, est, names, say)
    elif os.path.exists(old):
        say("    general_select.csv not found: these outputs are from a version that chose layers on "
            "the test table. Re-run stage 3 · general.")
        if edit_layers:
            warn.append("no layer-selection table (general_select.csv): re-run stage 3 · general")
    else:
        say("    no evidence yet (run stage 3 · general)")

    for w in warn:
        say(f"  WARNING: {w}")
    return warn


def _layer_table(sel, est, names, say) -> list[str]:
    """Print the selection table for one estimator and check the values `names`."""
    import pandas as pd
    from src.lib.inference import dominated
    warn = []
    cand = sel[(sel.estimator == est) & sel.config.str.fullmatch(r"resid\d+")].copy()
    if cand.empty:
        say(f"    ({est}: no rows in general_select.csv)")
        return warn
    cand["layer"] = cand.config.str[5:].astype(int)
    cand = cand.sort_values("layer").reset_index(drop=True)
    cols = [("d_absgap", -1), ("var_ratio", -1), ("d_margin", 1), ("d_ppl_val", -1)]
    good = np.column_stack([sgn * cand[c].to_numpy() for c, sgn in cols])     # larger = better
    tol = np.column_stack([cand.get(f"{c}_se", pd.Series(0.0, index=cand.index)).to_numpy()
                           for c, _ in cols])
    beaten = dominated(good, tol)
    chosen = [_SET[n] for n in names if _SET[n] is not None]
    say(f"    {est} edit per layer, SELECTION data (held-out non-WinoBias jobs x discovery templates, "
        "WikiText validation; ± = bootstrap SE):")
    free = []
    for i, r in cand.iterrows():
        by = [int(cand.layer[j]) for j in beaten[i]]
        if not by:
            free.append(int(r.layer))
        mark = "   <- set" if r.layer in chosen else ""
        dom = f"   dominated by resid{by}" if by else ""
        say(f"      resid{r.layer:<2d} d_absgap {r.d_absgap:+.3f}±{r.get('d_absgap_se', 0):.3f} "
            f"(signed {r.d_gap:+.3f})  var_ratio {r.var_ratio:.3f}±{r.get('var_ratio_se', 0):.3f}  "
            f"d_margin {r.d_margin:+.3f}±{r.get('d_margin_se', 0):.3f}  "
            f"d_ppl_val {r.d_ppl_val:+.4f}±{r.get('d_ppl_val_se', 0):.4f}{mark}{dom}")
    say(f"    {est} layers not dominated: {free}  (choose {' and '.join(names)} among these)")
    for n in names:
        L = _SET[n]
        if L is None:
            continue
        if L not in set(cand.layer):
            warn.append(f"{n} = {L} was not evaluated in general_select.csv ({est})")
        elif L not in free:
            warn.append(f"{n} = {L} is dominated on the {est} selection table (not dominated: {free})")
    return warn


def _main(argv):
    """python -m src.lib.choices [--strict] [--for <module>]
    --strict        exit 1 if a value you set disagrees with the results
    --for MODULE    also exit 1 if MODULE needs a value that is not set; print the
                    evidence only when something is wrong"""
    strict = "--strict" in argv
    module = argv[argv.index("--for") + 1] if "--for" in argv else None
    if module is None:
        w = check()
        return 1 if (w and strict) else 0
    missing = sorted(n for n in needs(module) if _SET[n] is None)
    w = check(verbose=False)
    if not missing and not (w and strict):
        return 0
    check(verbose=True)
    if missing:
        print(_missing_message(missing))
    return 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
