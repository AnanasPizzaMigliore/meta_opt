"""Experiment 1 analysis: compositor frame delivery per block (run_compositor.sh output).

  python3 compositor_eval.py <session dir>
Per block: seconds logged, mean FPS, stale frames (missed refreshes) per minute and as a share of refreshes,
seconds below the refresh target, longest run of such seconds, app GPU time (median, p95), CPU/GPU clock levels
and temperature. For loop blocks, stale frames in seconds with an OCR pass or a VLM read in progress against the rest.
"""
import collections
import gzip
import glob
import os
import re
import statistics as st
import sys

D = sys.argv[1]
LINE = re.compile(r"^\s*(\d+\.\d+).*VrApi\s*:\s*FPS=(\d+)/(\d+),.*?Stale=(\d+),.*?CPU4/GPU=(\d+)/(\d+),.*?Temp=([\d.]+)C.*?App=([\d.]+)ms")
samples = []
_log = os.path.join(D, "vrapi.log")
for l in (open(_log, errors="ignore") if os.path.exists(_log) else gzip.open(_log + ".gz", "rt", errors="ignore")):
    m = LINE.match(l)
    if m:
        t, fps, tgt, stale, cl, gl, temp, app = m.groups()
        samples.append((float(t) * 1000, int(fps), int(tgt), int(stale), int(cl), int(gl), float(temp), float(app)))
blocks = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "blocks.tsv"))][1:]


def busy_seconds(tsv):
    """Wall-clock intervals (ms) in which an OCR pass or a VLM read was running."""
    iv, start = [], {}
    for l in open(tsv):
        f = l.rstrip("\n").split("\t")
        if len(f) > 4 and f[0] == "#" and f[3] == "start_epoch_ms":
            start[f[1]] = float(f[4])
        elif len(f) > 6 and f[0] == "#" and f[5] in ("ocr", "vlm") and f[1] in start:
            end = start[f[1]] + float(f[4]); iv.append((end - float(f[6]), end))
    return iv


def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else float("nan")


print(f"{'blk':>3} {'cond':4} {'s':>4} {'FPS':>6} {'stale/min':>9} {'stale%':>7} {'s<tgt':>5} {'run':>4} "
      f"{'App ms med/p95':>15} {'CPU/GPU lvl':>11} {'temp':>10}  stale/s busy vs idle")
agg = collections.defaultdict(list)
for b, cond, t0, t1, valid in blocks:
    t0, t1 = float(t0), float(t1)
    S = [s for s in samples if t0 + 5000 <= s[0] <= t1]          # skip the first 5 s of each block
    if not S:
        print(f"{b:>3} {cond:4} no samples"); continue
    n = len(S); stale = sum(s[3] for s in S); below = [s[1] < s[2] - 1 for s in S]
    run = best = 0
    for x in below:
        run = run + 1 if x else 0; best = max(best, run)
    extra = ""
    tsv = glob.glob(os.path.join(D, f"*_b{b}_{cond}.tsv"))
    if tsv:
        iv = busy_seconds(tsv[0])
        busy = [any(a <= s[0] and s[0] - 1000 <= e for a, e in iv) for s in S]
        sb = [s[3] for s, x in zip(S, busy) if x]; si = [s[3] for s, x in zip(S, busy) if not x]
        extra = f"  {st.mean(sb) if sb else float('nan'):.2f} ({len(sb)} s) vs {st.mean(si) if si else float('nan'):.2f} ({len(si)} s)"
    row = dict(n=n, fps=st.mean(s[1] for s in S), spm=60 * stale / n, sp=100 * stale / sum(s[2] for s in S),
               below=sum(below), run=best, app=st.median(s[7] for s in S), app95=q([s[7] for s in S], 95))
    agg[cond].append(row)
    print(f"{b:>3} {cond:4} {n:4d} {row['fps']:6.2f} {row['spm']:9.2f} {row['sp']:6.2f}% {row['below']:5d} {best:4d} "
          f"{row['app']:6.2f} / {row['app95']:6.2f} {st.median(s[4] for s in S):5.0f}/{st.median(s[5] for s in S):<5.0f} "
          f"{S[0][6]:4.1f}->{S[-1][6]:4.1f}C{'' if valid == '1' else '  INVALID'}{extra}")
print("\nper condition (mean over blocks): A = app alone, B = + loop optimised, C = + loop stock, D = optimised on priority-capable server, L = same at low GPU priority")
for cond in sorted(agg):
    r = agg[cond]
    print(f"  {cond}: {len(r)} blocks, FPS {st.mean(x['fps'] for x in r):.2f}, stale {st.mean(x['sp'] for x in r):.2f}% "
          f"({st.mean(x['spm'] for x in r):.1f}/min), seconds below target {sum(x['below'] for x in r)}, "
          f"longest run {max(x['run'] for x in r)} s, app GPU p95 {st.mean(x['app95'] for x in r):.2f} ms")
