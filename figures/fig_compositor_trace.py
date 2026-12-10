"""Figure: per-slice compositor timing beside Quill (Perfetto, xr_runtime_markers), from
data/compositor/matched_trace_quill/compositor_slices.csv.gz (written by live/compositor_trace.py).

(a) One large-crop read with the encoder on the GPU: for every compositor GPU slice (two per 72 Hz refresh), how
    long its GPU job waited after the compositor's CPU start; slices that finished after their scanout began are
    marked. Shaded: the read's prompt phase (encoder + prefill).
(b) Share of slices whose wait exceeds x: Quill alone, and during the decode and prompt phases of GPU-encoder reads.

  python figures/fig_compositor_trace.py
"""
import csv
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import BLUE, ORANGE, INK, INK2, COL_W, LW_MAIN, panel_title

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/compositor/matched_trace_quill"
rows = list(csv.DictReader(gzip.open(D / "compositor_slices.csv.gz", "rt")))
reads = [json.loads(l) for l in open(D / "reads.jsonl")]
r = max(reads, key=lambda x: x["prompt_n"])            # the largest crop of the traced reads
a, p, e = r["start_dev_ms"], r["start_dev_ms"] + r["prompt_ms"], r["end_dev_ms"]

fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 2.9), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.62})
t0 = a - 1500
sel = [x for x in rows if x["cond"] == "GD" and t0 <= float(x["epoch_ms"]) <= e + 1500]
t = np.array([(float(x["epoch_ms"]) - a) / 1e3 for x in sel])
w = np.array([float(x["wait_ms"]) for x in sel])
late = np.array([float(x["margin_ms"]) < 0 for x in sel])
ax.axvspan(0, (p - a) / 1e3, color=BLUE, alpha=0.10, lw=0)
ax.text(0.15, 9.6, "prompt phase", fontsize=6.5, color=INK2, va="top")
ax.text((p - a) / 1e3 + 0.1, 9.6, "decode", fontsize=6.5, color=INK2, va="top")
ax.plot(t[~late], w[~late], ".", ms=1.6, color=INK2, alpha=0.6, mew=0, rasterized=True)
ax.plot(t[late], w[late], "o", ms=3.2, color=ORANGE, mec="white", mew=0.4, zorder=3, label="finished after scanout began")
ax.set_xlim(-1.5, (e - a) / 1e3 + 1.5)
ax.set_ylim(0, 10)
ax.set_xlabel(f"Time from the read's start (s); crop of {r['prompt_n'] - 187} visual tokens", labelpad=1)
ax.set_ylabel("Wait (ms)")
ax.legend(loc="upper right", fontsize=6.5, handletextpad=0.2, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.86))
panel_title(ax, "a", "Compositor slices during one GPU-encoder read")

groups = [("Quill alone", lambda x: x["cond"] == "A", INK2, ":"),
          ("GPU read, decode", lambda x: x["cond"] == "GD" and x["phase"] == "decode", BLUE, "-"),
          ("GPU read, prompt", lambda x: x["cond"] == "GD" and x["phase"] == "prompt", ORANGE, "-")]
xs = np.linspace(0, 10, 501)
for name, f, col, ls in groups:
    v = np.array([float(x["wait_ms"]) for x in rows if f(x)])
    v = v[~np.isnan(v)]
    s = np.array([(v > x).mean() for x in xs])
    bx.step(xs, np.where(s > 0, s, np.nan), where="post", color=col, ls=ls, lw=LW_MAIN, label=f"{name} (n={len(v):,})")
    nl = sum(1 for x in rows if f(x) and float(x["margin_ms"]) < 0)
    print(f"{name:18s} n={len(v):6d} p50 {np.percentile(v, 50):.2f} p99 {np.percentile(v, 99):.2f} max {v.max():.2f} ms, late {nl}")
bx.set_yscale("log")
bx.set_ylim(1e-4, 1.2)
bx.set_xlim(0, 10)
bx.set_xlabel("Wait of the compositor's GPU job (ms)", labelpad=1)
bx.set_ylabel("Share > x")
bx.legend(loc="upper right", fontsize=6.5, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
panel_title(bx, "b", "Distribution of the wait")
print(f"read: {r['image']} tokens {r['prompt_n'] - 187}, prompt {r['prompt_ms'] / 1e3:.2f} s, wall {r['wall_s']:.2f} s, "
      f"late slices in window {late.sum()}")
OUT = "compositor_trace"
fig.savefig(ROOT / f"figures/{OUT}.pdf"); fig.savefig(ROOT / f"figures/{OUT}.png", dpi=300)
