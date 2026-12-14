"""Figure: every fix moves the display cost (matched sessions, identical crops; paper Tables matched and split).

Trade-off grid: one row per fix tested (grouped by app/session), one column per cost: tears per minute (compositor,
log), stale refreshes (app) and median read time (reader). In each cell, the reference reader of the same session
(hollow; encoder on the GPU at default priority, at low priority for the low-priority split session (2026-12-14), or
on the CPU with 512-token batches for the batch session) and the
fix (filled), joined by an arrow; blue = the cost falls, orange = it rises, grey = within 5 %; percent change
labelled. Means over a condition's blocks (live/matched_eval.py, per-block lines); Discover and Quill-split pool the
two sessions of each (2026-12-10/11). Earlier arrow-map version: fig_fix_map_v1_arrows.py.

  python figures/fig_fix_map.py
"""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from style import BLUE, ORANGE, INK, INK2, GRID, COL_W

ROOT = Path(__file__).resolve().parent.parent
B = re.compile(r"^\s*(\d+)\s+(\w+)\s+(\d+)\s+([\d.]+)/\s*\S+/\s*\S+\s+\S+/\s*\S+\s+\|\s+([\d.]+)\s+([\d.]+)")


def conds(names):   # comma-separated sessions are pooled: mean over all their blocks
    out = "\n".join(subprocess.run([sys.executable, str(ROOT / "live/matched_eval.py"), str(ROOT / "data/compositor" / n)],
                                   capture_output=True, text=True).stdout for n in names.split(","))
    acc = {}
    for l in out.splitlines():
        m = B.match(l)
        if m and m[2] != "A":
            acc.setdefault(m[2], []).append((float(m[6]), float(m[5]), float(m[4])))   # tears/min, stale %, read s
    return {c: np.mean(v, 0) for c, v in acc.items()}


GROUPS = [("Discover", "matched_disc,matched_disc2_trace", "GD", [("GL", "low priority"), ("CD", "encoder on CPU")]),
          ("Toybox, no objects", "matched_toy", "GD", [("GL", "low priority"), ("CD", "encoder on CPU")]),
          ("Quill", "matched_split_quill,matched_split_trace_quill", "GD", [("SD", "split dispatches")]),
          ("Quill, low priority", "matched_split_trace_low_quill", "GL", [("SL", "split dispatches")]),
          ("Quill, CPU encoder", "matched_ub_quill", "CD", [("KD", "32-token prefill")])]
rows = []                                     # (group, label, ref values, fix values)
for g, sess, ref, fixes in GROUPS:
    v = conds(sess)
    for f, lab in fixes:
        rows.append((g, lab, v[ref], v[f]))
        print(f"{g:22s} {lab:17s} ref {np.round(v[ref], 2)} fix {np.round(v[f], 2)}")

# y positions: rows top to bottom, a gap between groups
y, ys, gy, prev = 0.0, [], {}, None
for g, lab, _, _ in rows:
    if prev is not None and g != prev:
        y += 0.75
    gy.setdefault(g, []).append(y); ys.append(y); y += 1.0; prev = g
ymax = y - 1.0

COLS = [("Tears / min", "compositor", True, (4, 250), [5, 20, 100]),
        ("Stale (%)", "app refreshes", False, (-2, 32), [0, 10, 20, 30]),
        ("Read (s)", "reader, median", True, (2.6, 26), [3, 6, 10, 20])]
H = 4.0                                      # figure height (in); margins below keep fixed absolute sizes
fig, axs = plt.subplots(1, 3, figsize=(COL_W, H), sharey=True, gridspec_kw={"wspace": 0.14})
fig.subplots_adjust(left=0.335, right=0.985, top=1 - 0.41 / H, bottom=0.55 / H)
for j, (ax, (title, who, logx, xl, ticks)) in enumerate(zip(axs, COLS)):
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(*xl)
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t) for t in ticks], fontsize=7.2)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, lw=0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(j == 0); ax.spines["left"].set_color(GRID)
    ax.set_title(f"{title}\n", fontsize=7.6, color=INK, pad=1, loc="center")
    ax.text(0.5, 1.0, who, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.9, color=INK2)
    for (g, lab, r, f), yy in zip(rows, ys):
        a, b = r[j], f[j]
        ch = (b - a) / a
        small = abs(ch) < 0.05
        col = INK2 if small else (BLUE if b < a else ORANGE)
        span = np.log(xl[1] / xl[0]) if logx else xl[1] - xl[0]
        gap = abs(np.log(b / a)) / span if logx else abs(b - a) / span    # arrow only if the dots do not overlap
        if not small and gap > 0.06:
            ax.annotate("", xy=(b, yy), xytext=(a, yy),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, mutation_scale=7, shrinkA=2.8, shrinkB=2.4))
        ax.plot([a], [yy], "o", ms=5.5, mfc="white", mec=INK2, mew=0.9, zorder=4)
        ax.plot([b], [yy], "o", ms=5.5, color=col, mec="white", mew=0.6, zorder=5)
        txt = "\u00b10%" if abs(ch) < 0.005 else f"{100 * ch:+.0f}%".replace("-", "\u2212")
        xm = np.sqrt(a * b) if logx else (a + b) / 2          # label centred above the arrow
        ax.text(xm, yy - 0.36, txt, ha="center", va="bottom", fontsize=7, color=INK)
axs[0].set_ylim(ymax + 0.55, -1.0)
axs[0].set_yticks(ys)
axs[0].set_yticklabels([lab for _, lab, _, _ in rows], fontsize=7.4)
for g, yy in gy.items():                     # group headers above each group, at the far left
    axs[0].text(-0.06, min(yy) - 0.62, g, transform=axs[0].get_yaxis_transform(), ha="right", va="center",
                fontsize=7.4, fontweight="bold", color=INK)
for ax in axs:
    for g, yy in gy.items():
        if min(yy) > 0:
            ax.axhline(min(yy) - 0.875, color=GRID, lw=0.6, zorder=0)
h1, = axs[2].plot([], [], "o", ms=5.2, mfc="white", mec=INK2, mew=0.9)
h2, = axs[2].plot([], [], "o", ms=5.2, color=BLUE, mec="white")
h3, = axs[2].plot([], [], "o", ms=5.2, color=ORANGE, mec="white")
h4, = axs[2].plot([], [], "o", ms=5.2, color=INK2, mec="white")
fig.legend([h1, h2, h3, h4], ["reference", "cost falls", "cost rises", "within 5%"], loc="lower center", ncol=4,
           fontsize=7.2, handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(0.5, -0.005))
OUT = "fix_map"
plt.rcParams["savefig.bbox"] = "standard"   # exact column width, so text keeps its 6-7 pt size in the paper
fig.savefig(ROOT / f"figures/{OUT}.pdf", bbox_inches=None); fig.savefig(ROOT / f"figures/{OUT}.png", dpi=300, bbox_inches=None)
