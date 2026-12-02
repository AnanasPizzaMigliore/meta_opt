"""Experiment 3: compare localisation speed variants of the OCR port with the default port.

  llm-env python exp3/exp3_eval.py exp3/v0_base.tsv exp3/v1_*.tsv ...
Per variant: per-frame time (detector, recogniser incl. line crops, rest; mean and median, x86 single thread, so
relative only), lines recognised, agreement with the first file (same OCR date, crop IoU), OCR-date accuracy on dated
frames and dates on no-date frames, and decisions on the 148 clips over the first seven sampled frames:
  OCR cross-check   desktop VLM read of the frame (reads_cap1024.json; assumes the crop is close, see IoU) equals the
                    variant's OCR date
  OCR repeat        first OCR date seen on two frames
"""
import os as _os, pathlib as _pl
REPO = _pl.Path(__file__).resolve().parents[2]
WORK = _pl.Path(_os.environ.get("META_OPT_WORK", _pl.Path.home()))  # large inputs not in the repo (README)
import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(REPO / "policies"))
import real_eval as re_
import reading_policy as rp

L = re_.L


def tri(s):
    if s == "NONE":
        return rp.NONE
    y, m, d = s.split("-")
    return tuple(None if "?" in v else int(v) for v in (y, m, d))


def load(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        out[f[0]] = dict(level=f[1], date=tri(f[2]), box=[int(v) for v in f[3].split(",")], n=int(f[4]),
                         td=float(f[5]), tr=float(f[6]), tp=float(f[7]))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 1.0


reads = {}
def clip_frames(clip):
    if clip not in reads:
        reads[clip] = json.load(open(L / clip / "reads_cap1024.json"))
    return sorted(reads[clip])


def decide(V, clip, rule):
    seen = collections.Counter()
    fr = clip_frames(clip)[:rp.BUDGET]
    for f in fr:
        x = V.get(f"{clip}_{f}")
        if x is None:
            continue
        if rule == "xcheck":
            v = rp.tri(reads[clip][f])
            if x["date"] != rp.NONE and v == x["date"]:
                return v
        else:
            if x["date"] != rp.NONE:
                seen[x["date"]] += 1
                if seen[x["date"]] == 2:
                    return x["date"]
    return "abstain"


paths = sys.argv[1:]
base = load(paths[0])
clips = sorted({k.rsplit("_", 1)[0] for k in base})
print(f"{'variant':22s} {'det':>5s} {'rec':>5s} {'tot':>5s} {'med':>5s} {'lines':>5s} {'sameDate':>8s} {'IoU>=.9':>7s} "
      f"{'OCRacc':>6s} {'OCRfalse':>8s} | {'xcheck C/W/F':>13s} {'ocr2 C/W/F':>11s}")
for p in paths:
    V = load(p)
    k = [n for n in base if n in V]
    tot = [V[n]["td"] + V[n]["tr"] + V[n]["tp"] for n in k]
    same = sum(V[n]["date"] == base[n]["date"] for n in k) / len(k)
    ious = [iou(V[n]["box"], base[n]["box"]) for n in k]
    acc = []; false = 0; nc = 0
    for n in k:
        pr, side = n.split("_")[0], n.split("_")[1]
        if side == "c":
            nc += 1; false += V[n]["date"] != rp.NONE
        else:
            acc.append(V[n]["date"] != rp.NONE and re_.match(V[n]["date"], tuple(re_.TRUTH[pr])))
    res = {}
    for rule in ("xcheck", "ocr2"):
        c = collections.Counter()
        for clip in clips:
            pr, side = clip.split("_")[0], clip.split("_")[1]
            c[re_.outcome(decide(V, clip, rule), None if side == "c" else tuple(re_.TRUTH[pr]))] += 1
        res[rule] = f"{c['correct']}/{c['wrong']}/{c['false']}"
    print(f"{Path(p).stem:22s} {st.mean(V[n]['td'] for n in k):5.0f} {st.mean(V[n]['tr'] for n in k):5.0f} {st.mean(tot):5.0f} "
          f"{st.median(tot):5.0f} {st.mean(V[n]['n'] for n in k):5.1f} {100 * same:7.1f}% {100 * sum(i >= .9 for i in ious) / len(ious):6.1f}% "
          f"{100 * st.mean(acc):5.1f}% {false:4d}/{nc:<3d} | {res['xcheck']:>13s} {res['ocr2']:>11s}")
