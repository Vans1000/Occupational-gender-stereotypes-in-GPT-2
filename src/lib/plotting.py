"""Palette and helpers shared by the figures (validated dataviz palette, light mode)."""
from __future__ import annotations

import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURFACE = ("#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7", "#fcfcfb")


def use_style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})


def style_ax(ax, zero_lines=False):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if zero_lines:
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.axvline(0, color=AXIS, linewidth=1)


def place_labels(ax, pts, renderer, offsets, fontsize=7.5, dot=5, fallback=None,
                 inside_y=False, pad=(1.04, 1.1), dots=None):
    """Greedy non-overlapping labels. pts = [(x, y, text, color)]; each label
    tries `offsets` [(dx, dy, ha)] in order and keeps the first slot that stays
    inside the axes and overlaps neither a dot nor an earlier label. If every
    slot is taken it uses `fallback` (default: the first offset) and accepts
    the overlap. `dots` (default: pts) are the markers labels must avoid.
    Call after tight_layout, when positions are final."""
    taken = []
    for x, y, *_ in (pts if dots is None else dots):
        px, py = ax.transData.transform((x, y))
        taken.append((px - dot, py - dot, px + dot, py + dot))
    frame = ax.get_window_extent(renderer)
    for x, y, text, color in sorted(pts, key=lambda p: -p[1]):
        for dx, dy, ha in offsets:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                            fontsize=fontsize, color=color, ha=ha)
            bb = t.get_window_extent(renderer).expanded(*pad)
            ok = bb.x0 >= frame.x0 and bb.x1 <= frame.x1
            if inside_y:
                ok = ok and bb.y0 >= frame.y0 and bb.y1 <= frame.y1
            if ok and not any(bb.x0 < b[2] and bb.x1 > b[0] and bb.y0 < b[3] and bb.y1 > b[1]
                              for b in taken):
                taken.append((bb.x0, bb.y0, bb.x1, bb.y1))
                break
            t.remove()
        else:
            dx, dy, ha = fallback or offsets[0]
            ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=fontsize, color=color, ha=ha)
