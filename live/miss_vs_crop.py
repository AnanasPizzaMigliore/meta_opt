"""Compositor misses per second of a VLM read, by the size of the crop read, per reader condition (mechanism check
for the paper's Sec. 'long kernels contribute'). If long GPU kernels cause the misses, misses per read-second should
grow with the crop's visual tokens when the encoder runs on the GPU (attention kernels grow ~quadratically) and much
less when only the language model, or nothing, uses the GPU.

  python live/miss_vs_crop.py <session dir> [<session dir> ...]

Per read: interval [end - duration, end] from the trace's vlm line; crop from the same frame's ocr line (x0,y0,x1,y1
in the 1728 px frame, enlarged 2x before reading; one visual token per 32x32 px, whole frames ~980 tokens); misses =
VrApi Tear counts in one-second samples whose second overlaps the read, divided by the overlapped seconds.
"""
import gzip, glob, math, os, re, sys, statistics as st, collections

L = re.compile(r"^\s*(\d+\.\d+).*?Tear=(\d+),")
BINS = [(0, 150, "<150"), (150, 400, "150-400"), (400, 2000, ">=400")]


def tokens(box):
    x0, y0, x1, y1 = map(int, box.split(","))
    if (x0, y0, x1, y1) == (0, 0, 1728, 1728):
        return 980
    return math.ceil(2 * (x1 - x0) / 32) * math.ceil(2 * (y1 - y0) / 32)


def session(D):
    log = os.path.join(D, "vrapi.log")
    f = open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")
    S = {}
    for l in f:
        m = L.match(l)
        if m:
            S[int(float(m[1]))] = int(m[2])
    out = collections.defaultdict(list)          # cond -> [(tokens, misses, seconds)]
    for row in [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "blocks.tsv"))][1:]:
        b, c = row[0], row[1]
        for t in glob.glob(os.path.join(D, f"*_b{b}_{c}.tsv")):
            start, box = {}, {}
            for l in open(t):
                r = l.rstrip("\n").split("\t")
                if r[0] != "#" or len(r) < 5:
                    continue
                if r[3] == "start_epoch_ms":
                    start[r[1]] = float(r[4])
                elif r[5] == "ocr":
                    box[(r[1], r[3])] = r[-1]
                elif r[5] == "vlm" and r[1] in start and (r[1], r[3]) in box:
                    e = start[r[1]] + float(r[4]); a = e - float(r[6])
                    secs = range(int(a // 1000), int(e // 1000) + 1)
                    n = sum(S.get(s, 0) for s in secs); k = sum(1 for s in secs if s in S)
                    if k:
                        out[c].append((tokens(box[(r[1], r[3])]), n, k))
    return out


def main():
    allc = collections.defaultdict(list)
    for D in sys.argv[1:]:
        for c, v in session(D).items():
            allc[(os.path.basename(D.rstrip("/")), c)] += v
    print(f"{'session':22s} {'cond':4s} {'reads':>5s} | misses per read-second by crop tokens " + " ".join(f"{b[2]:>14s}" for b in BINS) + " | Spearman-like rank corr")
    for (s, c), v in sorted(allc.items()):
        cells = []
        for lo, hi, _ in BINS:
            w = [x for x in v if lo <= x[0] < hi]
            cells.append(f"{sum(x[1] for x in w) / max(1, sum(x[2] for x in w)):6.2f} (n={len(w):2d})")
        # rank correlation between tokens and per-read misses/second
        xs = [x[0] for x in v]; ys = [x[1] / x[2] for x in v]
        rk = lambda a: [sorted(a).index(z) + (a.count(z) - 1) / 2 for z in a]
        rx, ry = rk(xs), rk(ys); mx, my = st.mean(rx), st.mean(ry)
        num = sum((p - mx) * (q - my) for p, q in zip(rx, ry)); den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry)) or 1
        print(f"{s:22s} {c:4s} {len(v):5d} | " + " ".join(f"{x:>14s}" for x in cells) + f" | {num / den:+.2f}")


if __name__ == "__main__":
    main()
