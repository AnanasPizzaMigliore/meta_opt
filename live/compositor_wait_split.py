"""Split the compositor's per-slice wait (CPU start -> GPU start) into a CPU part and a GPU-queue part.

The traced xr_runtime_markers also carry the TimeWarp thread's own slices. For every half-frame the compositor thread
(OVR::TimeWarp) logs SliceCpuTargetWakeup, SliceCpuStart, ComposeLayerGroup and Flush, then its GPU job (SliceGpu0/1)
starts. We take the end of the last Flush between the slice's CPU start and its GPU start as the submission:
  cpu_ms   = Flush end - SliceCpuStart       (composition and submission on the CPU)
  queue_ms = GPU start - Flush end            (submitted, waiting for the GPU)
  wake_ms  = SliceCpuStart - SliceCpuTargetWakeup   (thread wake-up lateness; not part of wait_ms)
Phases and late/marked flags are joined from compositor_slices.csv.gz (live/compositor_trace.py) on block, epoch
and screen slice.

  python live/compositor_wait_split.py <raw trace dir> <data dir> [<raw dir> <data dir> ...]
writes <data dir>/compositor_wait_split.csv.gz and prints a summary per condition and phase.
"""
import bisect
import collections
import csv
import glob
import gzip
import os
import re
import sys

import numpy as np
from perfetto.trace_processor import TraceProcessor

args = sys.argv[1:]
for raw, D in zip(args[::2], args[1::2]):
    lut = {}
    for r in csv.DictReader(gzip.open(os.path.join(D, "compositor_slices.csv.gz"), "rt")):
        lut[(r["block"], r["epoch_ms"], r["screen_slice"])] = (r["phase"], float(r["margin_ms"]) < 0, r["tear_marked"] == "1")
    out = []
    for f in sorted(glob.glob(os.path.join(raw, "trace_b*_*.pftrace")), key=lambda p: int(re.search(r"_b(\d+)_", p).group(1))):
        blk, cond = re.search(r"_b(\d+)_([A-Z]+)\.pftrace", f).groups()
        tp = TraceProcessor(trace=f)
        snap = list(tp.query("select ts, clock_value v from clock_snapshot where clock_name='REALTIME' order by ts limit 1"))[0]
        off = snap.v - snap.ts
        S = collections.defaultdict(list)
        for r in tp.query("""select s.name, s.ts, s.dur, extract_arg(s.arg_set_id, 'debug.frameIndex') fi,
                 extract_arg(s.arg_set_id, 'debug.screenSlice') sl from slice s
                 where s.name in ('SliceGpu0','SliceGpu1','SliceScanout0','SliceScanout1','SliceCpuStart','SliceCpuTargetWakeup')
                 order by s.ts"""):
            S[r.name].append((r.ts, r.dur, r.fi, r.sl))
        fl = [(r.ts + r.dur) for r in tp.query("""select s.ts, s.dur from slice s join thread_track tt on s.track_id = tt.id
                 join thread using(utid) where s.name = 'Flush' and thread.name = 'OVR::TimeWarp' order by s.ts""")]
        tp.close()
        fl.sort()
        cpu = [x[0] for x in S["SliceCpuStart"]]
        wak = [x[0] for x in S["SliceCpuTargetWakeup"]]
        scan = {(fi, sl): ts for k in ("SliceScanout0", "SliceScanout1") for ts, _, fi, sl in S[k]}
        n0 = len(out)
        for k in ("SliceGpu0", "SliceGpu1"):
            for ts, dur, fi, sl in S[k]:
                if (fi, sl) not in scan:
                    continue
                j = bisect.bisect_right(cpu, ts) - 1
                if j < 0 or ts - cpu[j] >= 20e6:
                    continue
                i = bisect.bisect_right(fl, ts) - 1          # last Flush end before the GPU start ...
                if i < 0 or fl[i] < cpu[j]:                  # ... and after this slice's CPU start
                    continue
                w = bisect.bisect_right(wak, cpu[j]) - 1
                key = (blk, f"{(ts + off) / 1e6:.3f}", str(sl))
                ph, late, marked = lut.get(key, ("?", None, None))
                out.append((blk, cond, ph, int(bool(late)), int(bool(marked)), (fl[i] - cpu[j]) / 1e6, (ts - fl[i]) / 1e6,
                            (cpu[j] - wak[w]) / 1e6 if w >= 0 and cpu[j] - wak[w] < 5e6 else float("nan")))
        print(f"{os.path.basename(f)}: {len(out) - n0} slices, unmatched phase {sum(1 for x in out[n0:] if x[2] == '?')}",
              flush=True)
    with gzip.open(os.path.join(D, "compositor_wait_split.csv.gz"), "wt") as fo:
        fo.write("block,cond,phase,late,marked,cpu_ms,queue_ms,wake_ms\n")
        fo.write("\n".join(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in x) for x in out) + "\n")
    print(f"\n== {D}")
    print("cond phase        n      cpu p50/p99/max      queue p50/p99/max   | late n  cpu p50  queue p50  queue share of wait (median)")
    g = collections.defaultdict(list)
    for x in out:
        g[(x[1], x[2])].append(x)
    for (cond, ph), xs in sorted(g.items()):
        if ph not in ("alone", "prompt", "decode"):
            continue
        c = np.array([x[5] for x in xs]); q = np.array([x[6] for x in xs])
        L = [x for x in xs if x[3]]
        lc = np.array([x[5] for x in L]); lq = np.array([x[6] for x in L])
        sh = np.median(lq / (lq + lc)) if len(L) else float("nan")
        print(f"{cond:4s} {ph:7s} {len(xs):7d}  {np.percentile(c, 50):5.2f}/{np.percentile(c, 99):5.2f}/{c.max():6.2f}"
              f"   {np.percentile(q, 50):5.2f}/{np.percentile(q, 99):5.2f}/{q.max():6.2f}   | {len(L):5d}  "
              f"{np.median(lc) if len(L) else float('nan'):6.2f}  {np.median(lq) if len(L) else float('nan'):8.2f}  {sh:8.2f}")
