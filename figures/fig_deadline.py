"""Figure: correct dates by deadline in the real-time headset replay (Table 6 real-time runs, 148 clips), and the paired
difference cross-check minus two-frame OCR repeat with a 95% product-level bootstrap band (37 products).
Data: data/real/live2/live2_{xcheck_opt,ocronly,gated_opt,ocrfirst_from_xcheck_opt}.tsv; outcomes as policies/live_eval.py. Times: when the
loop acts on an answer (VLM decisions: after the localisation in progress, policies/live_eval.act_times).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import AQUA, BLUE, INK, INK2, ORANGE, COL_W, LW_MAIN, LW_AUX, panel_title

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "policies"))
import real_eval as re_  # noqa: E402
from live_eval import tri, act_times  # noqa: E402

L2 = ROOT / "data/real/live2"


def load(name, rule):
    out = {}
    act = act_times(L2 / name)
    for l in open(L2 / name):
        x = l.rstrip("\n").split("\t")
        if x[0] == "#" or l.startswith("clip") or not l.strip() or x[1] != rule:
            continue
        p, c = x[0].split("_")[:2]
        ms = act.get((x[0], rule), {}).get(int(x[3]), int(x[3])) if x[2] != "ABSTAIN" else int(x[3])
        out[x[0]] = (re_.outcome(tri(x[2]), None if c == "c" else tuple(re_.TRUTH[p])), ms / 1e3)
    return out


THREE = "--three" in sys.argv   # refocused paper (2026-12-09): only the three rules it uses; gated VLM repeat = "VLM repeat"
if THREE:
    R = {"Cross-check (VLM+OCR)": load("live2_xcheck_opt.tsv", "xcheck"), "OCR repeat": load("live2_ocronly.tsv", "ocr2"),
         "VLM repeat": load("live2_gated_opt.tsv", "gated")}
else:
    R = {"Cross-check (VLM+OCR)": load("live2_xcheck_opt.tsv", "xcheck"), "OCR repeat": load("live2_ocronly.tsv", "ocr2"),
         "tuned OCR only": load("live2_ocronly.tsv", "conf3_80"), "gated VLM repeat": load("live2_gated_opt.tsv", "gated"),
         "OCR-first (traces)": load("live2_ocrfirst_from_xcheck_opt.tsv", "ocrfirst")}  # policies/ocr_first.py
clips = sorted(set.intersection(*[set(r) for r in R.values()]))
T = np.arange(0, 45.01, 0.25)
cum = lambda r, kind: np.array([sum(r[c][0] in kind and r[c][1] <= t for c in clips) for t in T])

plt.rcParams["savefig.bbox"] = "standard"                  # exact column width: text prints at its true size
fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 3.1), sharex=True, gridspec_kw={"height_ratios": [2.1, 1], "hspace": 0.34})
fig.subplots_adjust(left=0.115, right=0.975, top=0.935, bottom=0.115)
sty = {"Cross-check (VLM+OCR)": (BLUE, "-", LW_MAIN), "OCR repeat": (ORANGE, "-", LW_MAIN),
       "tuned OCR only": (INK2, (0, (3, 2)), LW_AUX), "gated VLM repeat": (AQUA, (0, (5, 1.5, 1, 1.5)), LW_AUX),
       "OCR-first (traces)": (INK, (0, (1, 1)), LW_MAIN), "VLM repeat": (AQUA, (0, (5, 1.5, 1, 1.5)), LW_AUX)}
short = {"Cross-check (VLM+OCR)": "Cross-check"}
ends = []
for name, r in R.items():
    col, ls, lw = sty[name]
    y = cum(r, ("correct",)); bad = sum(r[c][0] in ("wrong", "false") for c in clips)
    ax.step(T, y, where="post", color=col, ls=ls, lw=lw)
    ends.append((y[-1], short.get(name, name), bad, col, ls, lw))
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=col, ls=ls, lw=lw) for _, _, _, col, ls, lw in ends]
ax.legend(hs, [f"{lab}, {bad} err." for _, lab, bad, *_ in ends], loc="upper left", bbox_to_anchor=(0.0, 1.0),
          fontsize=7, handlelength=2.0, borderaxespad=0.3, labelspacing=0.3, frameon=True, facecolor="white",
          edgecolor="none", framealpha=1, borderpad=0.3)
ax.set_ylabel("Correct dates")
ax.set_ylim(0, 60); ax.set_yticks([0, 20, 40, 60])
panel_title(ax, "a", "Correct dates confirmed by each deadline")

prods = sorted({c.split("_")[0] for c in clips})
A, B = R["OCR repeat"], R["Cross-check (VLM+OCR)"]
D = np.array([[sum(int(B[c][0] == "correct" and B[c][1] <= t) - int(A[c][0] == "correct" and A[c][1] <= t)
                   for c in clips if c.startswith(p + "_")) for t in T] for p in prods])
rng = np.random.default_rng(0); idx = rng.integers(0, len(prods), (10000, len(prods)))   # as policies/live_deadline.py
bs = D[idx].sum(1)
lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
bx.fill_between(T, lo, hi, step="post", color=BLUE, alpha=0.18, lw=0)
bx.step(T, D.sum(0), where="post", color=BLUE, lw=LW_MAIN)
bx.axhline(0, color=INK2, lw=0.6)
bx.set_ylabel("Clips")
bx.set_yticks([-20, -10, 0, 10]); bx.set_ylim(-21, 13)
bx.text(44.4, -12.5, "line: difference; band: pointwise 95%", fontsize=6.3, color=INK2, ha="right", va="center")
bx.set_xlabel("Deadline after the first frame (s)")
panel_title(bx, "b", "Cross-check minus OCR repeat")
bx.set_xlim(0, 45); bx.set_xticks([0, 10, 20, 30, 40])
for a_ in (ax, bx):
    a_.axvline(12, color=INK2, lw=0.6, ls=":")
    a_.grid(axis="x", visible=False)
ax.text(12.5, 1.2, "nominal clip end", fontsize=6.3, color=INK2, va="bottom")
fig.align_ylabels()
OUT = "deadline3" if THREE else "deadline"
fig.savefig(ROOT / f"{OUT}.pdf"); fig.savefig(ROOT / f"{OUT}.png", dpi=300)
for t in (10, 12, 20, 30, 45):
    i = int(t / 0.25); print(t, {n: int(cum(r, ('correct',))[i]) for n, r in R.items()}, "diff", int(D.sum(0)[i]), [lo[i], hi[i]])
print("band below zero at", list(T[hi < 0]), "; above zero at", list(T[lo > 0]))
