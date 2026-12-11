"""Figure: per-slice compositor timing beside Quill (Perfetto, xr_runtime_markers), from
data/compositor/matched_split_trace_quill/compositor_slices.csv.gz (written by live/compositor_trace.py; every block
traced, 2026-12-11; the earlier partial-block version used matched_trace_quill).

(a) One large-crop read with the encoder on the GPU: for every compositor GPU slice (two per 72 Hz refresh), how
    long its GPU job waited after the compositor's CPU start; slices that finished after their scanout began are
    marked. Shaded: the read's prompt phase (encoder + prefill).
(b) Share of slices whose wait exceeds x: Quill alone, and during the prompt phase of reads with the original and the
    split GPU encoder (no slice is late during decode in either, so decode is not drawn).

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
D = ROOT / "data/compositor/matched_split_trace_quill"
rows = list(csv.DictReader(gzip.open(D / "compositor_slices.csv.gz", "rt")))
reads = [json.loads(l) for l in open(D / "reads.jsonl")]
r = max((x for x in reads if x["cond"] == "GD"), key=lambda x: (x["prompt_n"], -x["block"]))  # largest crop, first GD block
a, p, e = r["start_dev_ms"], r["start_dev_ms"] + r["prompt_ms"], r["end_dev_ms"]

plt.rcParams["savefig.bbox"] = "standard"                  # exact column width: text prints at its true size
fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 3.2), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.66})
fig.subplots_adjust(left=0.145, right=0.975, top=0.935, bottom=0.105)
t0 = a - 1500
sel = [x for x in rows if x["cond"] == "GD" and t0 <= float(x["epoch_ms"]) <= e + 1500]
t = np.array([(float(x["epoch_ms"]) - a) / 1e3 for x in sel])
w = np.array([float(x["wait_ms"]) for x in sel])
late = np.array([float(x["margin_ms"]) < 0 for x in sel])
ax.axvspan(0, (p - a) / 1e3, color=BLUE, alpha=0.10, lw=0)
ax.text(0.15, 12.4, "prompt phase (encoder, prefill)", fontsize=6.3, color=INK2, va="top")
ax.text((p - a) / 1e3 + 0.15, 12.4, "decode", fontsize=6.3, color=INK2, va="top")
ax.plot(t[~late], w[~late], ".", ms=1.6, color=INK2, alpha=0.6, mew=0, rasterized=True)
ax.plot(t[late], w[late], "o", ms=3.2, color=ORANGE, mec="white", mew=0.4, zorder=3, label="late job")
ax.plot([], [], ".", ms=4, color=INK2, mew=0, label="on time")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8,
          borderaxespad=0, borderpad=0.1, markerscale=1.0)
ax.set_xlim(-1.5, (e - a) / 1e3 + 1.5)
ax.set_yticks([0, 5, 10])
ax.set_ylim(0, 13)
ax.set_xlabel(f"Time from the read's start (s); crop of {r["prompt_n"] - 187:,} visual tokens", labelpad=1)
ax.set_ylabel("Wait (ms)")
panel_title(ax, "a", "One read, original GPU encoder")
ax.grid(axis="x", visible=False)

groups = [("Quill alone", lambda x: x["cond"] == "A", INK2, ":"),
          ("original encoder", lambda x: x["cond"] == "GD" and x["phase"] == "prompt", ORANGE, "-"),
          ("split encoder", lambda x: x["cond"] == "SD" and x["phase"] == "prompt", BLUE, "-")]
xs = np.linspace(0, 12, 601)
for name, f, col, ls in groups:
    v = np.array([float(x["wait_ms"]) for x in rows if f(x)])
    v = v[~np.isnan(v)]
    s = np.array([(v > x).mean() for x in xs])
    bx.step(xs, np.where(s > 0, s, np.nan), where="post", color=col, ls=ls, lw=LW_MAIN, label=name)
    nl = sum(1 for x in rows if f(x) and float(x["margin_ms"]) < 0)
    print(f"{name:18s} n={len(v):6d} p50 {np.percentile(v, 50):.2f} p99 {np.percentile(v, 99):.2f} max {v.max():.2f} ms, late {nl}")
bx.set_yscale("log")
bx.set_ylim(1e-4, 1.2)
bx.set_xlim(0, 12)
bx.set_xlabel("Wait of the compositor's GPU job (ms)", labelpad=1)
bx.set_ylabel("Jobs waiting > x")
bx.set_yticks([1, 1e-2, 1e-4]); bx.set_yticklabels(["100%", "1%", "0.01%"]); bx.minorticks_off()
bx.legend(loc="upper right", fontsize=6.5, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
panel_title(bx, "b", "All jobs: Quill alone, and prompt phases of reads")
bx.grid(axis="x", visible=False)
print(f"read: {r['image']} tokens {r['prompt_n'] - 187}, prompt {r['prompt_ms'] / 1e3:.2f} s, wall {r['wall_s']:.2f} s, "
      f"late slices in window {late.sum()}")
OUT = "compositor_trace"
fig.savefig(ROOT / f"figures/{OUT}.pdf"); fig.savefig(ROOT / f"figures/{OUT}.png", dpi=300)
