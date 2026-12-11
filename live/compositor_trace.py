"""Per-slice compositor timing from the Perfetto traces of a traced matched session (bench/matched_gpu.py, TRACE_CFG).

  python live/compositor_trace.py <session dir>

The Quest compositor renders each display half as a short GPU job just before that half is scanned out
(xr_runtime_markers: SliceGpu0/1 = GPU execution, SliceScanout0/1 = scanout window, both tagged with frameIndex and
screenSlice; SliceCpuStart = the compositor's CPU start for the slice; SliceTear = a slice whose GPU work ended after
its scanout began). For every slice we derive
  margin = scanout start - GPU end      (negative = late = tear)
  wait   = GPU start - CPU start        (time the compositor's job waited before running on the GPU)
  run    = GPU end - GPU start
and check (1) that SliceTear marks exactly the slices with margin < 0, (2) that SliceTear counted per second agrees
with VrApi's per-second Tear field (logcat, epoch clock; aligned via the trace's REALTIME clock snapshot; a VrApi
line reports the second before it is logged), and (3) by
condition and read phase, whether late slices waited (GPU busy with other work) or ran long.
"""
import bisect
import collections
import glob
import gzip
import json
import os
import re
import sys

import numpy as np
from perfetto.trace_processor import TraceProcessor

D = sys.argv[1]
L = re.compile(r"^\s*(\d+\.\d+).*?FPS=(\d+)/(\d+),.*?Tear=(\d+),.*?Stale=(\d+)")
vr = {}
log = os.path.join(D, "vrapi.log")
fh = open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")
for l in fh:
    m = L.match(l)
    if m:
        vr[int(round(float(m[1])))] = int(m[4])
R = [json.loads(l) for l in open(os.path.join(D, "reads.jsonl"))] if os.path.exists(os.path.join(D, "reads.jsonl")) else []


def phase(cond, ems, reads):
    if cond == "A":
        return "alone"
    for r in reads:
        a, e = r["start_dev_ms"], r["end_dev_ms"]
        if a <= ems <= e:
            return "prompt" if ems <= a + r["prompt_ms"] else "decode"
        if a - 500 <= ems <= e + 500:
            return "edge"
    return "idle"


csv_rows = []       # per slice, written to <dir>/compositor_slices.csv.gz
rows = []           # (cond, phase, margin_ms, wait_ms, run_ms, tear_marked)
agree = []          # (cond, vr_tear, trace_tear) per second
check = collections.Counter()
for f in sorted(glob.glob(os.path.join(D, "trace_b*_*.pftrace"))):
    blk, cond = re.search(r"trace_b(\d+)_(\w+)\.pftrace", f).groups()
    blk = int(blk)
    tp = TraceProcessor(trace=f)
    snap = list(tp.query("select ts, clock_value v from clock_snapshot where clock_name='REALTIME' order by ts limit 1"))[0]
    off = snap.v - snap.ts                             # ns: epoch = ts + off

    def q(names):
        out = collections.defaultdict(list)
        for r in tp.query(f"""select s.name, s.ts, s.dur,
                 extract_arg(s.arg_set_id, 'debug.frameIndex') fi, extract_arg(s.arg_set_id, 'debug.screenSlice') sl
                 from slice s where s.name in ({','.join(repr(n) for n in names)}) order by s.ts"""):
            out[r.name].append((r.ts, r.dur, r.fi, r.sl))
        return out
    S = q(["SliceGpu0", "SliceGpu1", "SliceScanout0", "SliceScanout1", "SliceTear", "SliceCpuStart"])
    scan = {}
    for k in ("SliceScanout0", "SliceScanout1"):
        for ts, dur, fi, sl in S[k]:
            scan[(fi, sl)] = ts
    cpu = [x[0] for x in S["SliceCpuStart"]]
    tears = [x[0] for x in S["SliceTear"]]
    # a SliceTear ends when the late slice's GPU job ends (checked 2026-12-11: median 0 ms, same screen slice in >99 %,
    # one marker per late slice; it starts 0-4 ms after scanout). Earlier matching at scanout start missed most.
    tear_end = sorted((x[0] + x[1], x[3]) for x in S["SliceTear"])
    tear_end_t = [x[0] for x in tear_end]
    reads = [r for r in R if r["block"] == blk]
    late_ts = []
    for k in ("SliceGpu0", "SliceGpu1"):
        for ts, dur, fi, sl in S[k]:
            so = scan.get((fi, sl))
            if so is None:
                continue
            j = bisect.bisect_right(cpu, ts) - 1
            wait = (ts - cpu[j]) / 1e6 if j >= 0 and ts - cpu[j] < 20e6 else float("nan")
            margin = (so - (ts + dur)) / 1e6
            e_ = ts + dur
            i = bisect.bisect_left(tear_end_t, e_ - 200_000)
            marked = i < len(tear_end_t) and tear_end_t[i] <= e_ + 200_000 and tear_end[i][1] == sl
            check[(margin < 0, marked)] += 1
            if margin < 0:
                late_ts.append(so)
            rows.append((cond, phase(cond, (ts + off) / 1e6, reads), margin, wait, dur / 1e6, marked))
            csv_rows.append(f"{blk},{cond},{(ts + off) / 1e6:.3f},{sl},{margin:.3f},{wait:.3f},{dur / 1e6:.3f},{int(marked)},{rows[-1][1]}")
    # per-second agreement with VrApi (VrApi line at epoch second t covers (t-1, t])
    per_s = collections.Counter(int(np.ceil((t + off) / 1e9)) + 1 for t in tears)   # VrApi logs ~1 s after
    secs = [int(np.ceil((x[0] + off) / 1e9)) + 1 for x in S["SliceGpu0"]]
    if secs:
        for t in range(min(secs) + 1, max(secs)):
            if t in vr:
                agree.append((cond, vr[t], per_s.get(t, 0)))
    tp.close()

with gzip.open(os.path.join(D, "compositor_slices.csv.gz"), "wt") as fo:
    fo.write("block,cond,epoch_ms,screen_slice,margin_ms,wait_ms,run_ms,tear_marked,phase\n" + "\n".join(csv_rows) + "\n")
print(f"== {os.path.basename(D.rstrip('/'))}: {len(rows)} compositor slices")
print("(1) late slice (margin < 0) vs SliceTear marker:", dict(check))
a = np.array([(v, t) for _, v, t in agree])
if len(a):
    d = a[:, 0] - a[:, 1]
    print(f"(2) per second, VrApi Tear vs SliceTear: {len(a)} s, totals {a[:, 0].sum()} vs {a[:, 1].sum()}, "
          f"equal in {np.mean(d == 0) * 100:.1f}% of seconds, within 1 in {np.mean(abs(d) <= 1) * 100:.1f}%, "
          f"r = {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.3f}")
    for c in sorted({x[0] for x in agree}):
        b = np.array([(v, t) for cc, v, t in agree if cc == c])
        print(f"    {c:3s}: {len(b)} s, VrApi {b[:, 0].sum()} vs trace {b[:, 1].sum()}")
print("(3) per condition and phase: slices, late per 1k, wait ms p50/p99/max, run ms p50/p99, late slices: "
      "share with wait > alone p99 / with run > alone p99")
X = collections.defaultdict(list)
for c, ph, m, w, r, mk in rows:
    X[(c, ph)].append((m, w, r))
al = np.array(X.get(("A", "alone"), [(0, 0, 0)]))
w99, r99 = np.nanpercentile(al[:, 1], 99), np.nanpercentile(al[:, 2], 99)
print(f"    alone p99: wait {w99:.2f} ms, run {r99:.2f} ms")
for key in sorted(X, key=lambda k: (("A", "GD", "SD").index(k[0]) if k[0] in ("A", "GD", "SD") else 9,
                                   ("alone", "idle", "edge", "prompt", "decode").index(k[1]))):
    v = np.array(X[key])
    late = v[v[:, 0] < 0]
    sw = np.mean(late[:, 1] > w99) * 100 if len(late) else float("nan")
    sr = np.mean(late[:, 2] > r99) * 100 if len(late) else float("nan")
    print(f"    {key[0]:3s} {key[1]:6s} n={len(v):6d} late/1k {1000 * len(late) / len(v):6.2f}  "
          f"wait {np.nanpercentile(v[:, 1], 50):5.2f}/{np.nanpercentile(v[:, 1], 99):6.2f}/{np.nanmax(v[:, 1]):7.2f}  "
          f"run {np.percentile(v[:, 2], 50):4.2f}/{np.percentile(v[:, 2], 99):5.2f}  "
          f"late: wait>{sw:5.1f}%  run>{sr:5.1f}%")
