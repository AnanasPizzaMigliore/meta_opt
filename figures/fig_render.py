"""Figure: frame rate of a foreground XR app (Meta's Discover sample) while the live reading loop runs, with the
reader's GPU context at default and at low priority (Qualcomm cl_qcom_priority_hint). Per-second compositor lines
(VrApi FPS) from data/compositor/comp_prio1 (blocks 1 = default, 2 = low); shaded: VLM reads in progress.
"""
import gzip
import re
from pathlib import Path

import matplotlib.pyplot as plt

from style import BLUE, GRID, INK, INK2, ORANGE, COL_W, LW_AUX, panel_title

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/compositor/comp_prio1"
T0, SPAN = 240, 150           # window: seconds 240-390 of each 10-minute block (same clips in both)

samples = []
for l in gzip.open(D / "vrapi.log.gz", "rt", errors="ignore"):
    m = re.match(r"^\s*(\d+\.\d+).*FPS=(\d+)/(\d+),", l)
    if m:
        samples.append((float(m[1]) * 1000, int(m[2])))
blocks = {int(f[0]): (f[1], float(f[2])) for f in (l.rstrip("\n").split("\t") for l in list(open(D / "blocks.tsv"))[1:])}


def reads(path):
    start, iv = {}, []
    for l in open(path):
        f = l.rstrip("\n").split("\t")
        if len(f) > 4 and f[0] == "#" and f[3] == "start_epoch_ms":
            start[f[1]] = float(f[4])
        elif len(f) > 6 and f[0] == "#" and f[5] == "vlm":
            e = start[f[1]] + float(f[4]); iv.append((e - float(f[6]), e))
    return iv


fig, axes = plt.subplots(2, 1, figsize=(COL_W, 1.95), sharex=True, gridspec_kw={"hspace": 0.5})
for ax, b, letter, title, col in ((axes[0], 1, "a", "Reader at default GPU priority", ORANGE),
                                  (axes[1], 2, "b", "Reader at low GPU priority", BLUE)):
    cond, t0 = blocks[b]
    xs = [(t - t0) / 1000 - T0 for t, _ in samples if T0 <= (t - t0) / 1000 <= T0 + SPAN]
    ys = [f for t, f in samples if T0 <= (t - t0) / 1000 <= T0 + SPAN]
    for a, e in reads(next(D.glob(f"*_b{b}_{cond}.tsv"))):
        a, e = (a - t0) / 1000 - T0, (e - t0) / 1000 - T0
        if e > 0 and a < SPAN:
            ax.axvspan(max(a, 0), min(e, SPAN), color=GRID, lw=0, zorder=0)
    ax.plot(xs, ys, color=col, lw=LW_AUX)
    ax.axhline(72, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_ylim(0, 80); ax.set_yticks([0, 36, 72]); ax.set_xlim(0, SPAN)
    panel_title(ax, letter, title)
    ax.set_ylabel("App fps")
axes[1].set_xlabel("Time within the 150 s excerpt (s)")
fig.savefig(ROOT / "render.pdf")
fig.savefig(ROOT / "render.png", dpi=220)
