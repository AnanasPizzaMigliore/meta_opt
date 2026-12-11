"""Per block: stale share and tears in seconds with a VLM read in flight, with only OCR running, and with neither;
tears/min, worst second, GPU%/CPU% of the app; reader work (clips, VLM reads, median read).
  python compositor_split.py <session dir>
"""
import gzip, os, re, sys, glob, statistics as st
D = sys.argv[1]
L = re.compile(r"^\s*(\d+\.\d+).*FPS=(\d+)/(\d+),.*?Tear=(\d+),.*?Stale=(\d+),.*?GPU%=([\d.]+),CPU%=([\d.]+)")
S = []
_log = os.path.join(D, "vrapi.log")
for l in (open(_log, errors="ignore") if os.path.exists(_log) else gzip.open(_log + ".gz", "rt", errors="ignore")):
    m = L.match(l)
    if m: S.append((float(m[1]) * 1000, int(m[2]), int(m[3]), int(m[4]), int(m[5]), float(m[6]), float(m[7])))
def iv(tsv, kind):
    out, start = [], {}
    for l in open(tsv):
        f = l.rstrip("\n").split("\t")
        if len(f) > 4 and f[0] == "#" and f[3] == "start_epoch_ms": start[f[1]] = float(f[4])
        elif len(f) > 6 and f[0] == "#" and f[5] == kind and f[1] in start:
            e = start[f[1]] + float(f[4]); out.append((e - float(f[6]), e))
    return out
# A VrApi line stamped t reports the second (t-2, t-1] (checked against per-frame compositor traces), so it counts as
# "in flight" when a read overlaps that second (2026-12-11; before, (t-1, t]: in-flight stale shares change by <= 1.5
# points on comp_full1/comp_full1b/comp_prio1). VRAPI_SHIFT=0 restores the old window.
SH = 1000 * float(os.environ.get("VRAPI_SHIFT", "1"))
def hit(t, ivs): t = t - SH; return any(a < t and t - 1000 < b for a, b in ivs)
print(f"{'blk':>3} {'c':1} {'stale%':>6} {'tears/min':>9} {'worst':>5} | stale% / tears/s in  VLM-s | OCR-only-s | neither  | appGPU% CPU% | clips reads med-read")
for row in [l.rstrip('\n').split('\t') for l in open(os.path.join(D, 'blocks.tsv'))][1:]:
    b, c, t0, t1 = int(row[0]), row[1], float(row[2]), float(row[3])
    s = [x for x in S if t0 + 3000 <= x[0] <= t1]
    tsv = glob.glob(os.path.join(D, f"*_b{b}_{c}.tsv"))
    V = iv(tsv[0], "vlm") if tsv else []; O = iv(tsv[0], "ocr") if tsv else []
    g = {"v": [], "o": [], "n": []}
    for x in s: g["v" if hit(x[0], V) else "o" if hit(x[0], O) else "n"].append(x)
    f = lambda xs: f"{100*sum(x[4] for x in xs)/max(1,sum(x[2] for x in xs)):5.1f}/{sum(x[3] for x in xs)/max(1,len(xs)):4.2f} ({len(xs):3d}s)"
    clips = reads = 0; rd = []
    if tsv:
        for l in open(tsv[0]):
            x = l.rstrip("\n").split("\t")
            if x[0] == "#" and len(x) > 6 and x[5] == "vlm": rd.append(float(x[6]) / 1e3)
            elif x[0] != "#" and not l.startswith("clip") and l.strip(): clips += 1
    print(f"{b:3d} {c} {100*sum(x[4] for x in s)/sum(x[2] for x in s):6.2f} {60*sum(x[3] for x in s)/len(s):9.1f} {max(x[4] for x in s):5d} | "
          f"{f(g['v'])} | {f(g['o'])} | {f(g['n'])} | {st.mean(x[5] for x in s):.2f} {st.mean(x[6] for x in s):.2f} | "
          f"{clips:3d} {len(rd):3d} {st.median(rd) if rd else 0:5.2f}")
