"""Stage 2 · plot_tradeoff -- bias reduction vs perplexity cost.

Top row:    change in stereotype gap        vs perplexity ratio (log scale)
Bottom row: change in stated-gender margin  vs perplexity ratio (log scale)
One column per ablation method. A good set sits low on the top row (bias down),
near zero on the bottom row (gender knowledge kept), and near x = 1x (cheap).
The x-axis is a log-scaled ratio (after / before) so that 1.02x and 7x can sit
on one axis without crushing the cheap sets together.

Run:  python -m src.stages.s2_ablation.plot_tradeoff        -> outputs/s2_ablation/tradeoff_zero.csv -> ..._zero.png
      python -m src.stages.s2_ablation.plot_tradeoff mean   -> outputs/s2_ablation/tradeoff_mean.csv -> ..._mean.png
      python -m src.stages.s2_ablation.plot_tradeoff some.csv out.png   (any other file; stage 3's
      naive.py results are plotted this way)
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from src.lib.paths import stage_dir
from src.lib.plotting import AXIS, BLUE, GRID, INK, INK2, ORANGE, SURFACE, place_labels, use_style

OUT_DIR = stage_dir("s2_ablation")
ARG = sys.argv[1] if len(sys.argv) > 1 else "zero"
if ARG.endswith(".csv"):                         # an explicit file
    CSV = ARG
    PNG = sys.argv[2] if len(sys.argv) > 2 else ARG[:-4] + ".png"
else:                                            # a sets tag: zero / mean
    CSV = f"{OUT_DIR}/tradeoff_{ARG}.csv"
    PNG = sys.argv[2] if len(sys.argv) > 2 else f"{OUT_DIR}/tradeoff_{ARG}.png"
HIGHLIGHT = "greedy_lam1"
# Blue for all sets, orange to pick out the stereotype-targeted greedy_lam1 set.
TICKS = [1, 1.5, 2, 3, 5, 8]
# label offsets (points) tried in order until one doesn't overlap
OFFSETS = [(6, 4, "left"), (6, -11, "left"), (-6, 4, "right"), (-6, -11, "right"),
           (6, 14, "left"), (6, -21, "left"), (-6, 14, "right"), (-6, -21, "right")]


res = pd.read_csv(CSV)
res = res[(res.set != "none") & ~res.set.str.contains("@")]
methods = list(dict.fromkeys(res.method))
# |gap|: an ablation that flips the stereotype is not 'more removed'
rows = [("d_abs_stereo_gap" if "d_abs_stereo_gap" in res else "d_stereo_gap", "Δ |stereotype gap| (%)"),
        ("d_explicit_margin", "Δ stated-gender margin (%)")]

use_style()
fig, axes = plt.subplots(2, len(methods), figsize=(4.4 * len(methods), 7.2),
                         sharex=True, sharey=True, facecolor=SURFACE, squeeze=False)
xmax = (1 + res.d_ppl).max() * 1.25
renderer = fig.canvas.get_renderer()
for j, m in enumerate(methods):
    d = res[res.method == m]
    for i, (col, label) in enumerate(rows):
        ax = axes[i, j]
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(0.97, xmax)
        ax.xaxis.set_major_locator(FixedLocator([t for t in TICKS if t <= xmax]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}×" for t in TICKS if t <= xmax])
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.axvline(1, color=AXIS, linewidth=1)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        pts = []
        for _, r in d.iterrows():
            hi = r.set == HIGHLIGHT
            x, y = 1 + r.d_ppl, 100 * r[col]
            ax.scatter(x, y, s=60 if hi else 40, color=ORANGE if hi else BLUE,
                       edgecolor=SURFACE, linewidth=2, zorder=3)
            pts.append((x, y, r.set, INK if hi else INK2))
        if i == 0:
            ax.set_title(f"direction removal ({m[4:]})" if m.startswith("dir_") else f"{m} ablation",
                         color=INK, fontsize=10, loc="left")
        if j == 0:
            ax.set_ylabel(label)
        if i == 1:
            ax.set_xlabel("WikiText perplexity, after ÷ before (log scale)")
        ax._pending = pts
fig.suptitle("Bias reduction vs language-modelling cost (held-out templates)",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout()
for ax in axes.flat:                 # place labels after layout is final
    place_labels(ax, ax._pending, renderer, OFFSETS)
os.makedirs(os.path.dirname(os.path.abspath(PNG)), exist_ok=True)
fig.savefig(PNG, dpi=200, facecolor=SURFACE)
print(f"Wrote {PNG}")
