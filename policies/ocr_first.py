"""Trace-driven estimate of the OCR-first policy proposed in the paper's discussion: answer with OCR repeat (the
first OCR date seen on two frames) and confirm a date OCR has seen only once with a VLM read (the cross-check).

  [DUMP=out.tsv] python policies/ocr_first.py <live tsv>[:RULE] ...

The live cross-check run calls the VLM on every localised frame with an OCR date, which is exactly what the OCR-first
policy does until it stops (a date seen once is always sent to the VLM), so its trace is the OCR-first trace up to
the OCR-first decision. OCR-first decides at the earlier of (a) the cross-check's decision, timed when the loop acts
on it (act_times in live_eval.py), and (b) the localisation that completes a second sighting of an OCR date. Reads
counted for OCR-first are those started before its decision (a read in flight cannot be cancelled). Reported per
file: correct / wrong / false at 10 s, 20 s and the end for the cross-check (as logged), OCR repeat on the same frames
(the loop's frames, so slightly fewer than a separate OCR-only run) and OCR-first; strict counts at the end; VLM reads
per clip; median time to a correct date.
"""
import collections
import statistics as st
import os
import sys

import real_eval as re_
from live_eval import act_times, tri
from replay_time import strict


def clips(path, want):
    tr, dec = collections.defaultdict(list), {}
    for l in open(path):
        r = l.rstrip("\n").split("\t")
        if r[0] == "#" and len(r) > 6:
            if r[2] == want:
                tr[r[1]].append(r)
        elif r[0] and r[0] != "clip" and len(r) >= 7 and r[1] == want:
            dec[r[0]] = (r[2], int(float(r[3])))
    return tr, dec


def run(arg):
    path, _, want = arg.partition(":")
    want = want or "xcheck"
    tr, dec = clips(path, want)
    act = act_times(path)
    res = {k: [] for k in ("xcheck", "ocr repeat", "ocr-first")}
    reads = {"xcheck": [], "ocr-first": []}
    for clip, (ans, ms) in dec.items():
        p, c = clip.split("_")[0], clip.split("_")[1]
        truth = None if c == "c" else tuple(re_.TRUTH[p])
        end = ms
        xt = act.get((clip, want), {}).get(ms, ms) if ans != "ABSTAIN" else None
        seen, ot, oans = collections.Counter(), None, "ABSTAIN"
        for r in tr[clip]:
            if r[5] == "ocr" and r[8] != "NONE":
                seen[r[8]] += 1
                if seen[r[8]] == 2 and ot is None:
                    ot, oans = int(r[4]), r[8]
        end = max([end] + [int(r[4]) for r in tr[clip]])
        cand = [(t, a) for t, a in ((xt, ans), (ot, oans)) if t is not None]
        ft, fa = min(cand) if cand else (None, "ABSTAIN")
        for k, (a, t) in {"xcheck": (ans, xt), "ocr repeat": (oans, ot), "ocr-first": (fa, ft)}.items():
            o = re_.outcome(tri(a), truth)
            res[k].append((o, strict(o, tri(a), truth) if a != "ABSTAIN" else o, t / 1e3 if t is not None else None))
        if DUMP:
            DUMP.write(f"{clip}\tocrfirst\t{fa}\t{ft if ft is not None else end}\t0\t0\t0\n")
        v = [r for r in tr[clip] if r[5] == "vlm"]
        reads["xcheck"].append(len(v))
        reads["ocr-first"].append(sum(1 for r in v if ft is None or int(r[4]) - int(r[6]) < ft))
    print(f"== {arg}  ({len(dec)} clips)")
    print(f"{'rule':11s} {'C/W/F @10s':>11s} {'@20s':>9s} {'end':>9s} {'strict end':>11s} {'to correct (s)':>14s} {'reads/clip':>10s}")
    for k, v in res.items():
        def at(D, i=0):
            n = collections.Counter(x[i] for x in v if x[2] is not None and x[2] <= D)
            return f"{n['correct']}/{n['wrong']}/{n['false']}"
        tc = [x[2] for x in v if x[0] == "correct"]
        rd = f"{st.mean(reads[k]):.2f}" if k in reads else "0"
        print(f"{k:11s} {at(10):>11s} {at(20):>9s} {at(1e9):>9s} {at(1e9, 1):>11s} {st.median(tc) if tc else float('nan'):14.1f} {rd:>10s}")


DUMP = open(os.environ["DUMP"], "a") if os.environ.get("DUMP") else None  # append OCR-first decisions as a live tsv

if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a)
