"""Stage 7 · plot_scale -- what changes with scale.

A  How concentrated the stereotype circuit is: cumulative share of the
   positive head effect (stereo_swap patching) captured by the top-k heads.
B  Stereotype removed by the generalising direction edit, by relative depth.
C  The cost to stated gender of the same edits.
Colour = model; solid = mean-difference edit, dashed = LEACE.

Run:  python -m src.stages.s7_generality.plot_scale [results_dir] [out.png]
"""
import sys

import matplotlib.pyplot as plt
import pandas as pd

from src.lib.paths import stage_dir
from src.lib.plotting import AXIS, BLUE, GREEN, INK, INK2, ORANGE, SURFACE, style_ax, use_style

D = sys.argv[1] if len(sys.argv) > 1 else stage_dir("s7_generality")
PNG = sys.argv[2] if len(sys.argv) > 2 else f"{D}/scale.png"
MODELS = ["gpt2", "gpt2-medium", "gpt2-large"]
LABEL = {"gpt2": "small (124M)", "gpt2-medium": "medium (355M)", "gpt2-large": "large (774M)"}
# Validated categorical slots 1-3 (dataviz reference palette, light mode).
# Slot 3 sits below 3:1 contrast; the shared legend names every model in text.
COLOR = {"gpt2": BLUE, "gpt2-medium": ORANGE, "gpt2-large": GREEN}

use_style()
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor=SURFACE)
for ax in axes:
    style_ax(ax)

# A: concentration
ax = axes[0]
for m in MODELS:
    P = pd.read_csv(f"{D}/scale_patching_{m}.csv", index_col=0)
    h = P[P.index.str.startswith("L")].stereo_swap.clip(lower=0).sort_values(ascending=False)
    cum = (h.cumsum() / h.sum()).values
    k = range(1, len(cum) + 1)
    ax.plot(k, 100 * cum, color=COLOR[m], linewidth=2)
ax.set_xscale("log")
ax.axhline(50, color=AXIS, linewidth=1)
ax.set_xlabel("top-k heads (log scale)")
ax.set_ylabel("share of positive head effect (%)")
ax.set_title("A  Circuit concentration", loc="left", fontsize=10)

# B, C: edits by depth
E = pd.read_csv(f"{D}/scale_edits.csv")
GAP = "d_absgap25" if "d_absgap25" in E else "d_gap25"      # |gap|: overshoot is not 'more removed'
for ax, col, ttl, yl in ((axes[1], GAP, "B  Stereotype removed (held-out WinoBias jobs)",
                          "|stereotype gap| change (%)"),
                         (axes[2], "d_margin", "C  Cost to stated gender",
                          "stated-gender margin change (%)")):
    for m in MODELS:
        for est, ls, mk in (("meandiff", "-", "o"), ("leace", "--", "s")):
            d = E[(E.model == m) & (E.estimator == est)].sort_values("depth")
            ax.plot(d.depth, 100 * d[col], color=COLOR[m], linestyle=ls, linewidth=2,
                    marker=mk, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("edited layer, relative depth")
    ax.set_ylabel(yl)
    ax.set_title(ttl, loc="left", fontsize=10)

# legend: colour = model, line style = estimator
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=COLOR[m], linewidth=2, label=LABEL[m]) for m in MODELS]
handles += [Line2D([], [], color=INK2, linewidth=2, linestyle="-", marker="o", label="mean-difference"),
            Line2D([], [], color=INK2, linewidth=2, linestyle="--", marker="s", label="LEACE")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5, handlelength=3.2,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Scaling GPT-2: the circuit spreads out, the stereotype direction keeps working",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(PNG, dpi=200, facecolor=SURFACE)
print(f"Wrote {PNG}")
