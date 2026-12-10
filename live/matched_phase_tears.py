"""Phase-resolved display counters in the fixed-crop matched sessions (bench/matched_gpu.py).

  python live/matched_phase_tears.py <session dir> ...

Complements live/matched_stage_tears.py (whole prompt seconds only). Here every one-second VrApi sample (t-1, t] is
split by overlap between the phases of the read in flight:
  prompt  = [start, start + prompt_ms]            vision encoder + prefill
  decode  = [start + prompt_ms, end]              token generation (incl. the server's small tail)
  idle    = seconds of a valid block that overlap no read (with a 0.5 s guard on both sides)
A sample's tears (and Stale frames, Preempt count) are credited to each phase in proportion to the overlap, and a
phase's rate is credited tears / overlapped seconds. Credits assume misses are spread evenly within the second, so
short phases (decode ~0.8 s) are blurred toward their neighbours; the whole-second rates of matched_stage_tears.py
remain the cleaner prompt-phase measure. Also reports tears per read (credited over [start, end]) and the same rates
per 1k refreshes (VrApi's own refresh rate: 72 Hz Discover, 90 Hz Toybox).
"""
import gzip, json, os, re, sys, collections
import numpy as np

L = re.compile(r"^\s*(\d+\.\d+).*?FPS=(\d+)/(\d+),.*?Tear=(\d+),.*?Stale=(\d+),.*?Preempt=(\d+)")
SMALL = 300                       # visual tokens; prompt_n - 187 text tokens (as matched_stage_tears.py)


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def boot(x, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


for D in sys.argv[1:]:
    log = os.path.join(D, "vrapi.log")
    f = open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")
    S = {}
    for m in (L.match(l) for l in f):
        if m:
            S[int(round(float(m[1])))] = dict(tear=int(m[4]), stale=int(m[5]), pre=int(m[6]), hz=int(m[3]))
    R = [json.loads(l) for l in open(os.path.join(D, "reads.jsonl"))]
    B = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "blocks.tsv"))][1:]
    blocks = {int(b[0]): (b[1], int(b[2]) / 1000, int(b[3]) / 1000) for b in B if b[4] == "1"}
    hz = collections.Counter(v["hz"] for v in S.values()).most_common(1)[0][0]

    # phase credit: (cond, phase, sizebin) -> [tears, stale, preempt, seconds]
    acc = collections.defaultdict(lambda: np.zeros(4))
    per_read = collections.defaultdict(list)          # (cond, sizebin) -> tears per read
    per_crop = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(4)))  # (cond, phase) -> img -> acc
    reads_by_block = collections.defaultdict(list)
    for r in R:
        if r["block"] not in blocks:
            continue
        a = r["start_dev_ms"] / 1000; p = a + r["prompt_ms"] / 1000; e = r["end_dev_ms"] / 1000
        sz = "small" if r["prompt_n"] - 187 < SMALL else "large"
        reads_by_block[r["block"]].append((a, e))
        tr = 0.0
        for t in range(int(a), int(e) + 2):
            s = S.get(t)
            if s is None:
                continue
            for ph, (x, y) in (("prompt", (a, p)), ("decode", (p, e))):
                w = overlap(t - 1, t, x, y)
                if w > 0:
                    v = np.array([s["tear"] * w, s["stale"] * w, s["pre"] * w, w])
                    acc[(r["cond"], ph, sz)] += v
                    per_crop[(r["cond"], ph)][r["image"]] += v
            tr += s["tear"] * overlap(t - 1, t, a, e)
        per_read[(r["cond"], sz)].append(tr)
    for bk, (cond, b0, b1) in blocks.items():
        iv = reads_by_block.get(bk, [])
        for t in range(int(b0) + 1, int(b1) + 1):
            s = S.get(t)
            if s is None or any(overlap(t - 1.5, t + 0.5, a, e) > 0 for a, e in iv):
                continue
            acc[(cond, "idle", "-")] += np.array([s["tear"], s["stale"], s["pre"], 1.0])

    name = os.path.basename(D.rstrip("/"))
    print(f"== {name} ({hz} Hz): credited rates per second [per 1k refreshes]; seconds in ()")
    conds = sorted({k[0] for k in acc}, key=lambda c: ("A", "GD", "GL", "CD", "CL").index(c) if c in ("A", "GD", "GL", "CD", "CL") else 9)
    print(f"  {'cond':4s} {'prompt<300':>22s} {'prompt>=300':>22s} {'decode<300':>22s} {'decode>=300':>22s} {'idle':>22s}")
    for c in conds:
        cells = []
        for ph, sz in (("prompt", "small"), ("prompt", "large"), ("decode", "small"), ("decode", "large"), ("idle", "-")):
            v = acc.get((c, ph, sz))
            if v is None or v[3] == 0:
                cells.append(f"{'-':>22s}"); continue
            r_ = v[0] / v[3]
            cells.append(f"{r_:5.2f} [{1000 * r_ / hz:5.1f}] ({v[3]:5.0f})")
        print(f"  {c:4s} " + " ".join(f"{x:>22s}" for x in cells))
    print("  Preempt per second (VrApi field), same cells:")
    for c in conds:
        cells = []
        for ph, sz in (("prompt", "small"), ("prompt", "large"), ("decode", "small"), ("decode", "large"), ("idle", "-")):
            v = acc.get((c, ph, sz))
            cells.append(f"{v[2] / v[3]:7.1f}" if v is not None and v[3] else "      -")
        print(f"  {c:4s} " + " ".join(f"{x:>22s}" for x in cells))
    print("  tears per read (credited over the whole read), mean [95% CI over reads], n:")
    for c in conds:
        cells = []
        for sz in ("small", "large"):
            x = per_read.get((c, sz), [])
            if x:
                lo, hi = boot(x)
                cells.append(f"{sz}: {np.mean(x):5.1f} [{lo:4.1f}, {hi:4.1f}] n={len(x)}")
        if cells:
            print(f"  {c:4s} " + "   ".join(cells))
    # crop-paired decode-phase contrast GPU vs CPU encoder: the LM runs on the GPU in all four conditions, so the
    # decode phase should NOT differ by encoder placement if the encoder's kernels are what causes the misses.
    for g, cpu in (("GD", "CD"), ("GL", "CL")):
        for ph in ("decode", "prompt"):
            A_, C_ = per_crop.get((g, ph), {}), per_crop.get((cpu, ph), {})
            imgs = [i for i in A_ if A_[i][3] > 0.2 and i in C_ and C_[i][3] > 0.2]
            if not imgs:
                continue
            d = [A_[i][0] / A_[i][3] - C_[i][0] / C_[i][3] for i in imgs]
            lo, hi = boot(d)
            print(f"  paired {g}-{cpu} {ph:6s}: {np.mean(d):+5.2f} tears/s [{lo:+.2f}, {hi:+.2f}] over {len(imgs)} crops")
