"""Timed estimate: OCR repeat vs OCR cross-check by deadline, with PP-OCRv5 mobile or PP-OCRv6 tiny localisation.

  llm-env python timed_ocr_model.py
Same 148 held-out clips and first 7 sampled frames as Table 3; OCR dates, gate levels, crops and desktop VLM reads
from each OCR model's own offline run (clips/ for v5, clips_ppocrv6/tiny/ for v6 tiny).
Timing model (pipelined like the live loop): the CPU localises the frames one after another; when a frame has an
OCR date, the cross-check reads its crop on the GPU as soon as the GPU is free, while the CPU goes on; a decision
is ready when its deciding localisation (OCR repeat) or read (cross-check) finishes.
Per-frame costs are headset measurements: v5 localisation of every frame (replay_loc.tsv), v6 tiny localisation
of 259 frames (replay_loc_v6tiny.tsv; other frames: v5 time x the median tiny/v5 ratio on the 259 frames measured
in the same session, replay_loc_v5sub.tsv), and the headset read of each frame's v5 crop (replay_vlm.jsonl; used
for the v6 crop too). Frames are taken as available at once (no camera arrival, no dropping), so absolute times
are optimistic; the comparison between the two OCR models is the point.
"""
import collections
import json
import statistics as st
from pathlib import Path

import numpy as np

import real_eval as re_
import reading_policy as rp

M = Path(__file__).resolve().parent.parent / "data" / "measurements"


def loc_times(name):
    out = {}
    for l in open(M / name):
        if l.startswith("frame"):
            continue
        f = l.rstrip("\n").split("\t")
        out[f[0]] = float(f[8]) / 1e3
    return out


v5 = loc_times("replay_loc.tsv")
v6m = loc_times("replay_loc_v6tiny.tsv")
v5s = loc_times("replay_loc_v5sub.tsv")
ratio = st.median(v6m[k] / v5s[k] for k in v6m if k in v5s)
reads = {}
for l in open(M / "replay_vlm.jsonl"):
    j = json.loads(l)
    reads[j["image"].replace("/x2/", "_")] = j["read_s"]
print(f"v6 tiny / v5 localisation ratio (median over {len(v6m)} frames): {ratio:.2f}; "
      f"v5 median {st.median(v5.values()):.2f} s, v6 tiny measured median {st.median(v6m.values()):.2f} s, "
      f"read median {st.median(reads.values()):.2f} s")


def clips(root, model):
    re_.L = root
    out = {}
    for p in sorted(re_.TRUTH):
        if p < "p004":
            continue
        for c in "abdc":
            d = root / f"{p}_{c}_rot0"
            m, r = json.load(open(d / "meta.json")), json.load(open(d / "reads_cap1024.json"))
            fr = []
            for f in sorted(r)[:rp.BUDGET]:
                k = f"{p}_{c}_rot0_{f}"
                tl = v5[k] if model == "v5" else v6m.get(k, v5[k] * ratio)
                fr.append(dict(ocr=re_.ocr_date(m[f]), vlm=rp.tri(r[f]), tl=tl, tr=reads[k]))
            out[(p, c)] = fr
    return out


def ocr_repeat(fr):
    seen, t = collections.Counter(), 0.0
    for x in fr:
        t += x["tl"]
        if x["ocr"] != rp.NONE:
            seen[x["ocr"]] += 1
            if seen[x["ocr"]] == 2:
                return x["ocr"], t
    return "abstain", t


def xcheck(fr):
    cpu = gpu = 0.0
    for x in fr:
        cpu += x["tl"]
        if x["ocr"] == rp.NONE:
            continue
        gpu = max(gpu, cpu) + x["tr"]
        if x["vlm"] != rp.NONE and x["vlm"] == x["ocr"]:
            return x["vlm"], gpu
    return "abstain", max(cpu, gpu)


def outcomes(cl, rule):
    return {k: (re_.outcome(a, None if k[1] == "c" else tuple(re_.TRUTH[k[0]])), t)
            for k, fr in cl.items() for a, t in [rule(fr)]}


C5 = clips(re_.SET / "clips", "v5")
C6 = clips(re_.SET / "clips_ppocrv6" / "tiny", "v6")
R = {"v5 OCR repeat": outcomes(C5, ocr_repeat), "v5 cross-check": outcomes(C5, xcheck),
     "v6t OCR repeat": outcomes(C6, ocr_repeat), "v6t cross-check": outcomes(C6, xcheck)}
keys = sorted(C5)
prods = sorted({k[0] for k in keys})
rng = np.random.default_rng(0)
idx = rng.integers(0, len(prods), (10000, len(prods)))
DL = (5, 7.5, 10, 15, 20, 30, 1e9)
print("\ncorrect/wrong/false by deadline (s)")
print(f"{'':18s}" + "".join(f"{('all' if d > 1e8 else d):>10}" for d in DL))
for name, o in R.items():
    row = []
    for d in DL:
        c = collections.Counter(v[0] if v[1] <= d else "late" for v in o.values())
        row.append(f"{c['correct']}/{c['wrong']}/{c['false']}")
    print(f"{name:18s}" + "".join(f"{r:>10}" for r in row))
for a, b in (("v5 OCR repeat", "v5 cross-check"), ("v6t OCR repeat", "v6t cross-check"),
             ("v5 cross-check", "v6t cross-check"), ("v5 OCR repeat", "v6t OCR repeat")):
    print(f"\n{b} minus {a}: correct [95% product CI] | wrong+false")
    for d in DL:
        per = collections.defaultdict(lambda: np.zeros(2))
        for k in keys:
            oa = R[a][k][0] if R[a][k][1] <= d else "late"
            ob = R[b][k][0] if R[b][k][1] <= d else "late"
            bad = lambda o: o in ("wrong", "false")
            per[k[0]] += [(ob == "correct") - (oa == "correct"), bad(ob) - bad(oa)]
        Mx = np.array([per[p] for p in prods])
        bs = Mx[idx].sum(1)
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        print(f"  {('all' if d > 1e8 else d):>5}: {Mx[:, 0].sum():+3.0f} [{ci[0, 0]:+.0f}, {ci[1, 0]:+.0f}]"
              f"   {Mx[:, 1].sum():+3.0f} [{ci[0, 1]:+.0f}, {ci[1, 1]:+.0f}]")
for name, o in R.items():
    tc = [t for v, t in o.values() if v == "correct"]
    print(f"{name:18s} median time to a correct date {st.median(tc):.1f} s")
