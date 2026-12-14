"""Matched-work GPU-sharing replay (bench/matched_gpu.py): per block and per condition, the reader's latency and
what it costs the foreground app, with identical reading work in every reader block.

  python live/matched_eval.py <session dir>
Conditions: A = app alone; G/C = vision encoder on GPU/CPU; D/L = default/low GPU context priority.
Read: wall time on the headset from request to reply (median, p90, max) and queueing (start minus arrival).
App: stale = share of display refreshes that reuse the app's previous frame; tears = compositor misses per minute;
worst = most stale refreshes in one second; dip = longest run of seconds >= 2 fps under the display rate;
app GPU = p95 of the app's GPU time per frame; "in read" = the same over seconds overlapping a VLM read.
"""
import collections
import gzip
import json
import os
import re
import statistics as st
import sys

D = sys.argv[1]
LINE = re.compile(r"^\s*(\d+\.\d+).*FPS=(\d+)/(\d+),.*?Tear=(\d+),.*?Stale=(\d+),.*?App=([\d.]+)ms")
S = []
log = os.path.join(D, "vrapi.log")
for l in (open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")):
    m = LINE.match(l)
    if m:
        S.append((float(m[1]) * 1000, int(m[2]), int(m[3]), int(m[4]), int(m[5]), float(m[6])))
blocks = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "blocks.tsv"))][1:]
reads = [json.loads(l) for l in open(os.path.join(D, "reads.jsonl"))]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else float("nan")


def app(s):
    if not s:
        return dict(stale=float("nan"), tears=float("nan"), n=0)
    return dict(stale=100 * sum(x[4] for x in s) / sum(x[2] for x in s), tears=60 * sum(x[3] for x in s) / len(s), n=len(s))


rows = collections.defaultdict(list)
print(f"{'blk':>3} {'cond':4} {'reads':>5} {'read med/p90/max (s)':>21} {'queue med/max':>13} | {'stale%':>6} "
      f"{'tears/min':>9} {'worst':>5} {'dip':>4} {'appGPU95':>8} | in read: stale% tears/min (s)")
for b, cond, t0, t1, valid in blocks:
    t0, t1 = float(t0), float(t1)
    s = [x for x in S if t0 + 3000 <= x[0] <= t1]
    rd = [r for r in reads if r["block"] == int(b)]
    iv = [(r["start_dev_ms"], r["end_dev_ms"]) for r in rd]
    inr = [x for x in s if any(a < x[0] and x[0] - 1000 < e for a, e in iv)]
    run = best = 0
    for x in s:
        run = run + 1 if x[1] < x[2] - 1 else 0
        best = max(best, run)
    a, ai = app(s), app(inr)
    w = [r["wall_s"] for r in rd]
    qu = [(r["start_dev_ms"] - r["sched_dev_ms"]) / 1e3 for r in rd]
    row = dict(stale=a["stale"], tears=a["tears"], worst=max((x[4] for x in s), default=0), dip=best,
               app95=q([x[5] for x in s], 95), wmed=st.median(w) if w else 0, w90=q(w, 90), wmax=max(w, default=0),
               qmed=st.median(qu) if qu else 0, qmax=max(qu, default=0), istale=ai["stale"], itears=ai["tears"],
               ins=ai["n"], dates=[tuple(r["date"]) for r in sorted(rd, key=lambda r: r["k"])])
    rows[cond].append(row)
    print(f"{b:>3} {cond:4} {len(rd):5d} {row['wmed']:7.2f}/{row['w90']:6.2f}/{row['wmax']:6.2f} "
          f"{row['qmed']:6.1f}/{row['qmax']:5.1f} | {row['stale']:6.2f} {row['tears']:9.1f} {row['worst']:5d} "
          f"{best:4d} {row['app95']:8.1f} | {row['istale']:6.1f} {row['itears']:9.1f} ({ai['n']:3d})"
          f"{'' if valid == '1' else '  INVALID'}")

rng = lambda k, r, f="{:.1f}": "-".join(dict.fromkeys(f.format(x[k]) for x in sorted(r, key=lambda x: x[k])[::max(1, len(r) - 1)]))
print("\nper condition (range over blocks)")
print(f"{'cond':4} {'read median (s)':>15} {'read max':>9} {'stale %':>11} {'tears/min':>10} {'worst':>6} {'dip (s)':>7} {'app GPU p95':>11}")
for c in ["A", "GD", "CD", "GL", "CL"] + sorted(k for k in rows if k not in ("A", "GD", "CD", "GL", "CL")):
    r = rows.get(c)
    if not r:
        continue
    print(f"{c:4} {rng('wmed', r, '{:.2f}'):>15} {rng('wmax', r):>9} {rng('stale', r, '{:.2f}'):>11} {rng('tears', r):>10} "
          f"{rng('worst', r, '{:d}'):>6} {rng('dip', r, '{:d}'):>7} {rng('app95', r):>11}")
ref = (rows.get("GD") or rows.get("GL") or [{}])[0].get("dates")
if ref:
    same = {c: [sum(a == b for a, b in zip(ref, x["dates"])) for x in r] for c, r in rows.items() if c != "A"}
    print("\nanswers identical to the first GD block:", {c: v for c, v in same.items()})
