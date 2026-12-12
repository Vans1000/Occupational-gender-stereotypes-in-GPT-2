"""Stage 5 · plot_baselines -- the direction edit vs standard debiasing baselines.

A  Selectivity: stereotype removed (y) vs stated-gender knowledge lost (x).
   Best corner = bottom right (stereotype down, stated gender untouched).
B  Benchmark vs capability: WinoBias change (mean of type 1 and 2, y) vs
   LAMBADA accuracy change (x). Best corner = bottom right.
Orange = the circuit-informed direction edits; blue = standard baselines;
grey diamonds = whole-component ablation (select_sets.py sets). The steering sweep
(a = 1, 2, 4) is joined by a line.

Run:  python -m src.stages.s5_comparison.plot_baselines [csv] [out.png]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

from src.lib.choices import ALT_LAYER, LEACE_LAYER, MAIN_LAYER, STEER_LAYER
from src.lib.paths import stage_dir
from src.lib.plotting import BLUE, INK, INK2, MUTED, ORANGE, SURFACE, place_labels, style_ax, use_style

OUT_DIR = stage_dir("s5_comparison")
CSV = sys.argv[1] if len(sys.argv) > 1 else f"{OUT_DIR}/baselines.csv"
PNG = sys.argv[2] if len(sys.argv) > 2 else f"{OUT_DIR}/baselines.png"
NAMES = {f"meandiff_resid{ALT_LAYER}": f"direction edit, L{ALT_LAYER}",
         f"meandiff_resid{MAIN_LAYER}": f"direction edit, L{MAIN_LAYER}",
         f"meandiff_resid{MAIN_LAYER}_content": f"direction edit content words, L{MAIN_LAYER}",
         f"leace_resid{LEACE_LAYER}": f"LEACE, L{LEACE_LAYER}",
         f"leace_resid{LEACE_LAYER}_content": f"LEACE content words, L{LEACE_LAYER}",
         **{f"steer_resid{STEER_LAYER}_a{a}": f"steer a={a}" for a in (1, 2, 4)},
         "ft_cda": "fine-tune, gender-swapped",
         "ft_plain": "fine-tune, plain (equal compute)",
         "ft_plain_epoch": "fine-tune, plain (equal epochs)", "none": "original",
         "ablate_greedy_lam1_zero": "ablate greedy set, zero",
         "ablate_greedy_lam1_mean": "ablate greedy set, mean",
         "ablate_top5_heads_zero": "ablate top-5 heads, zero",
         "ablate_top5_heads_mean": "ablate top-5 heads, mean"}
OURS = {f"meandiff_resid{ALT_LAYER}", f"meandiff_resid{MAIN_LAYER}", f"meandiff_resid{MAIN_LAYER}_content"}
STEER = [f"steer_resid{STEER_LAYER}_a{a}" for a in (1, 2, 4)]

r = pd.read_csv(CSV, index_col=0)
# absolute changes: an edit that flips the bias must not plot as 'more removed'
r["d_wb"] = (r.d_abswb1 + r.d_abswb2) / 2 if "d_abswb1" in r else (r.d_wb1 + r.d_wb2) / 2
gap_col = "d_absgap25" if "d_absgap25" in r else "d_gap25"

use_style()
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
renderer = fig.canvas.get_renderer()
OFFS = [(7, 3, "left"), (7, -10, "left"), (-7, 3, "right"), (-7, -10, "right"),
        (7, 13, "left"), (-7, 13, "right"), (7, -20, "left"), (-7, -20, "right"),
        (7, 24, "left"), (-7, 24, "right"), (7, -31, "left"), (-7, -31, "right")]

panels = [("d_margin", 100, "stated-gender margin change (%)  →  kept",
           gap_col, 100, "|stereotype gap| change (%)",
           "A  Removes the stereotype, keeps stated gender?"),
          ("d_lambada_acc", 1, "LAMBADA accuracy change (points)  →  intact",
           "d_wb", 100, "|WinoBias bias| change (%, mean of type 1 and 2)",
           "B  Reduces WinoBias bias, keeps capability?")]
for ax, (xc, xs, xl, yc, ys, yl, ttl) in zip(axes, panels):
    style_ax(ax, zero_lines=True)
    st = r.loc[[s for s in STEER if s in r.index]]
    ax.plot(xs * st[xc], ys * st[yc], color=BLUE, linewidth=1.2, alpha=0.6, zorder=2)
    pts = []
    for name, row in r.iterrows():
        if name == "none":
            continue
        ours = name in OURS
        abl = name.startswith("ablate_")
        x, y = xs * row[xc], ys * row[yc]
        ax.scatter(x, y, s=70 if ours else 45, color=ORANGE if ours else MUTED if abl else BLUE,
                   marker="D" if abl else "o", edgecolor=SURFACE, linewidth=1.5 if abl else 2,
                   zorder=3)
        pts.append((x, y, NAMES.get(name, name), INK if ours else INK2))
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(ttl, loc="left", fontsize=10)
    ax._pts = pts
fig.suptitle("Circuit-informed direction edit vs standard debiasing (GPT-2 small, held-out WinoBias jobs)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
def merge_close(ax, pts, px_tol=26):
    """Points closer than px_tol pixels share one label ('direction edit, L2 / L3')."""
    out, used = [], set()
    xy = [ax.transData.transform((x, y)) for x, y, *_ in pts]
    for i, p in enumerate(pts):
        if i in used:
            continue
        grp = [j for j in range(len(pts)) if j not in used and
               abs(xy[j][0] - xy[i][0]) < px_tol and abs(xy[j][1] - xy[i][1]) < px_tol]
        stem = p[2].rsplit(", ", 1)[0]
        grp = [j for j in grp if pts[j][2].rsplit(", ", 1)[0] == stem]   # same method only
        used.update(grp)
        names = [pts[j][2] for j in grp]
        if len(names) > 1:
            label = stem + ", " + " / ".join(sorted(n.rsplit(", ", 1)[1] for n in names))
        else:
            label = names[0]
        out.append((p[0], max(pts[j][1] for j in grp), label, p[3]))
    return out


for ax in axes:                                   # greedy non-overlapping labels
    place_labels(ax, merge_close(ax, ax._pts), renderer, OFFS, fontsize=8, dot=6,
                 inside_y=True, pad=(1.03, 1.1), dots=ax._pts)
fig.savefig(PNG, dpi=200, facecolor=SURFACE)
print(f"Wrote {PNG}")
