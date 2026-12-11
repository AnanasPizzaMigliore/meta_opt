"""Figure: every fix moves the display cost (matched sessions, identical crops; paper Tables matched and split).

For each app/session, arrows from the reference reader (encoder on the GPU at default priority; for the prefill-batch
session, encoder on the CPU with the default 512-token batch) to each fix tested in the same session: low GPU
priority, encoder on the CPU, split attention dispatches, 32-token prefill batches. x: median read time; y: tears per
minute (a, log) and stale refreshes (b). Means over a condition's blocks (live/matched_eval.py, per-block lines); Discover and Quill-split pool the
two sessions of each (2026-12-10/11).

  python figures/fig_fix_map.py
"""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import BLUE, ORANGE, AQUA, INK, INK2, COL_W, panel_title

ROOT = Path(__file__).resolve().parent.parent
B = re.compile(r"^\s*(\d+)\s+(\w+)\s+(\d+)\s+([\d.]+)/\s*\S+/\s*\S+\s+\S+/\s*\S+\s+\|\s+([\d.]+)\s+([\d.]+)")


def conds(names):   # comma-separated sessions are pooled: mean over all their blocks
    out = "\n".join(subprocess.run([sys.executable, str(ROOT / "live/matched_eval.py"), str(ROOT / "data/compositor" / n)],
                                   capture_output=True, text=True).stdout for n in names.split(","))
    acc = {}
    for l in out.splitlines():
        m = B.match(l)
        if m and m[2] != "A":
            acc.setdefault(m[2], []).append((float(m[4]), float(m[6]), float(m[5])))   # read, tears/min, stale %
    return {c: np.mean(v, 0) for c, v in acc.items()}


FIX = {"GL": ("low priority", INK2, "--"), "CD": ("encoder on CPU", ORANGE, "-"), "SD": ("split dispatches", BLUE, "-"),
       "KD": ("32-token batches", AQUA, "-")}   # 3 validated hues + a dashed neutral
SESS = [("matched_disc,matched_disc2_trace", "Discover", "GD", ["GL", "CD"], "o"), ("matched_toy", "Toybox", "GD", ["GL", "CD"], "s"),
        ("matched_split_quill,matched_split_trace_quill", "Quill", "GD", ["SD"], "D"), ("matched_ub_quill", "Quill, enc. CPU", "CD", ["KD"], "D")]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(COL_W, 3.55), gridspec_kw={"wspace": 0.42})
seen = set()
for name, app, ref, fixes, mk in SESS:
    v = conds(name)
    print(name, {c: tuple(round(x, 2) for x in v[c]) for c in v})
    for k, a_ in ((1, ax), (2, bx)):
        x0, y0 = v[ref][0], v[ref][k]
        a_.plot([x0], [y0], mk, ms=3.4, color=INK if ref == "GD" else ORANGE, mec="white", mew=0.5, zorder=4)
        for f in fixes:
            lab, col, ls = FIX[f]
            a_.annotate("", xy=(v[f][0], v[f][k]), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, ls=ls, mutation_scale=6, shrinkA=1.5, shrinkB=0.5))
            if k == 1 and f not in seen:
                a_.plot([], [], color=col, lw=1.2, ls=ls, label=lab)
                seen.add(f)
        if k == 1:
            dx, dy, ha, va = {"Discover": (-0.2, 0.82, "right", "top"), "Toybox": (-0.2, 1.22, "right", "bottom"),
                              "Quill": (-0.2, 1.0, "right", "center"), "Quill, enc. CPU": (-0.2, 1.0, "right", "center")}[app]
            a_.text(x0 + dx, y0 * dy, app, fontsize=6, color=INK2, ha=ha, va=va)
ax.set_yscale("log")
ax.set_ylim(3, 300)
ax.set_ylabel("Tears per minute")
bx.set_ylabel("Stale (%)")
bx.set_ylim(0, 30)
for a_ in (ax, bx):
    a_.set_xlim(1.0, 9.5)
    a_.set_xlabel("Median read (s)", labelpad=1)
panel_title(ax, "a", "Compositor: tears")
panel_title(bx, "b", "App: stale refreshes")
fig.legend(loc="upper center", ncol=4, fontsize=6, handlelength=1.6, columnspacing=0.7, handletextpad=0.3,
           bbox_to_anchor=(0.5, 1.06))
OUT = "fix_map"
fig.savefig(ROOT / f"figures/{OUT}.pdf"); fig.savefig(ROOT / f"figures/{OUT}.png", dpi=300)
