"""Figure: display cost against correct dates for the four rules run interleaved beside Quill Player
(two sessions, two blocks per rule each; paper Table 'ocrfirst').

x: logged tears per minute pooled over the rule's four blocks (whisker: range over blocks; first 3 s of each block
dropped, as live/refresh_cost.py). y: correct dates of 88 dated decisions, dot at 20 s after the clip's first frame,
bar up to the end (no deadline). Data: data/compositor/matched_e2e_quill_of{1,2}; rules and timing as
live/ocrfirst_session.py.

  python figures/fig_ocrfirst_tradeoff.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from style import BLUE, ORANGE, INK, INK2, COL_W, LW_MAIN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "live"))
sys.path.insert(0, str(ROOT / "policies"))
from ocrfirst_session import RULE, decisions, counts  # noqa: E402
from display_revision import read_blocks  # noqa: E402
from refresh_cost import block_samples, log_samples  # noqa: E402

SESS = [ROOT / "data/compositor/matched_e2e_quill_of1", ROOT / "data/compositor/matched_e2e_quill_of2"]
NAME = {"O": "OCR repeat", "K": "Cross-check", "F": "Race", "Y": "Delayed fallback"}
COL = {"O": INK, "K": ORANGE, "F": INK2, "Y": BLUE}

pooled = {c: [0, 0] for c in "AOKFY"}      # tears, seconds
blocks = {c: [] for c in "AOKFY"}          # per-block tears/min
ds = {c: [] for c in "OKFY"}
for D in SESS:
    samples = log_samples(D)
    for b in read_blocks(D):
        c = b["cond"]
        ss = block_samples(samples, b)
        tear = sum(s[2] for s in ss)
        pooled[c][0] += tear; pooled[c][1] += len(ss)
        blocks[c].append(60 * tear / len(ss))
        if c in RULE:
            ds[c] += decisions(next(D.glob(f"live2_*_b{b['block']}_{c}.tsv")), RULE[c])

fig, ax = plt.subplots(figsize=(COL_W, 1.85))
app = 60 * pooled["A"][0] / pooled["A"][1]
ax.axvline(app, color=INK2, lw=0.6, ls=":")
ax.text(app * 1.08, 1.5, "app alone", fontsize=6.5, color=INK2, va="bottom")
for c in "OKFY":
    x = 60 * pooled[c][0] / pooled[c][1]
    y20, yend = counts(ds[c], "o", 20)[0], counts(ds[c], "o", 1e9)[0]
    lo, hi = min(blocks[c]), max(blocks[c])
    ax.plot([lo, hi], [y20, y20], color=COL[c], lw=0.8, solid_capstyle="butt")
    ax.plot([x, x], [y20, yend], color=COL[c], lw=LW_MAIN, solid_capstyle="butt")
    ax.plot([x], [y20], "o", ms=5, color=COL[c], mec="white", mew=0.8, zorder=3)
    ax.plot([x], [yend], "_", ms=7, mew=LW_MAIN, color=COL[c], zorder=3)
    lx, ly, ha, va = {"O": (x * 1.12, y20 - 1.2, "left", "top"), "Y": (x / 1.12, 31, "right", "center"),
                      "F": (x / 1.12, 30, "right", "center"), "K": (x, y20 - 1.5, "center", "top")}[c]
    ax.text(lx, ly, NAME[c], fontsize=6.5, color=INK, ha=ha, va=va)
    print(f"{NAME[c]:18s} tears/min {x:5.1f} (blocks {lo:.1f}-{hi:.1f})  correct by 20 s {y20}, end {yend}")
print(f"app alone tears/min {app:.2f}")
ax.set_xscale("log")
ax.set_xlim(0.3, 40)
ax.set_xticks([0.5, 1, 2, 5, 10, 20])
ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
ax.set_ylim(0, 40)
ax.set_xlabel("Logged tears per minute (log scale)")
ax.set_ylabel("Correct dates (of 88)")
ax.text(0.99, 0.02, "dot: by 20 s; bar: to the end", transform=ax.transAxes, fontsize=6.5, color=INK2,
        ha="right", va="bottom")
fig.savefig(ROOT / "ocrfirst_tradeoff.pdf"); fig.savefig(ROOT / "ocrfirst_tradeoff.png", dpi=300)
