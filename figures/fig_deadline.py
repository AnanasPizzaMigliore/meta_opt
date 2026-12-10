"""Figure: correct dates by deadline in the real-time headset replay (Table 4 runs, 148 clips), and the paired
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

fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL_W, 2.75), sharex=True, gridspec_kw={"height_ratios": [2.1, 1], "hspace": 0.32})
sty = {"Cross-check (VLM+OCR)": (BLUE, "-", LW_MAIN), "OCR repeat": (ORANGE, "-", LW_MAIN),
       "tuned OCR only": (INK2, (0, (3, 2)), LW_AUX), "gated VLM repeat": (AQUA, (0, (5, 1.5, 1, 1.5)), LW_AUX),
       "OCR-first (traces)": (INK, (0, (1, 1)), LW_MAIN), "VLM repeat": (AQUA, (0, (5, 1.5, 1, 1.5)), LW_AUX)}
for name, r in R.items():
    col, ls, lw = sty[name]
    y = cum(r, ("correct",)); bad = sum(r[c][0] in ("wrong", "false") for c in clips)
    ax.step(T, y, where="post", color=col, ls=ls, lw=lw, label=f"{name[0].upper() + name[1:]} ({bad} err.)")
ax.set_ylabel("Correct dates")
ax.legend(loc="upper left", fontsize=6.5, ncol=2, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25,
          columnspacing=0.9)
ax.set_ylim(0, 80); ax.set_yticks([0, 20, 40, 60])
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
bx.set_ylabel("Cross-check \u2212\nOCR rep. (clips)")
bx.set_xlabel("Deadline after the first frame (s)")
panel_title(bx, "b", "Cross-check minus OCR repeat, pointwise 95% band")
bx.set_xlim(0, 45)
for a_ in (ax, bx):
    a_.axvline(12, color=INK2, lw=0.6, ls=":")
ax.text(12.4, 1.5, "nominal clip end", fontsize=6, color=INK2, va="bottom")
fig.align_ylabels()
OUT = "deadline3" if THREE else "deadline"
fig.savefig(ROOT / f"{OUT}.pdf"); fig.savefig(ROOT / f"{OUT}.png", dpi=300)
for t in (10, 12, 20, 30, 45):
    i = int(t / 0.25); print(t, {n: int(cum(r, ('correct',))[i]) for n, r in R.items()}, "diff", int(D.sum(0)[i]), [lo[i], hi[i]])
print("band below zero at", list(T[hi < 0]), "; above zero at", list(T[lo > 0]))
