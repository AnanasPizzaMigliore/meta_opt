"""Within-read timing of tears and tears per read (mechanism checks for the paper's Table 7).

  python live/tear_phase.py <session dir> ...

(1) Tears per read and per read-second by crop tokens, with read counts, per (session, condition).
(2) Phase: for reads of >= 3 one-second samples, tears in the read's first second(s) (encoder phase when the encoder
    is on the GPU or the CPU) against its last second (prefill tail + decode on the GPU), per second.
"""
import sys, collections, os
sys.path.insert(0, os.path.dirname(__file__))
import miss_vs_crop as m
import gzip, glob, re

def reads(D):
    log = os.path.join(D, "vrapi.log")
    f = open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")
    S = {int(float(x[1])): int(x[2]) for x in (m.L.match(l) for l in f) if x}
    out = collections.defaultdict(list)
    for row in [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "blocks.tsv"))][1:]:
        b, c = row[0], row[1]
        for t in glob.glob(os.path.join(D, f"*_b{b}_{c}.tsv")):
            start, box = {}, {}
            for l in open(t):
                r = l.rstrip("\n").split("\t")
                if r[0] != "#" or len(r) < 5: continue
                if r[3] == "start_epoch_ms": start[r[1]] = float(r[4])
                elif r[5] == "ocr": box[(r[1], r[3])] = r[-1]
                elif r[5] == "vlm" and r[1] in start and (r[1], r[3]) in box:
                    e = start[r[1]] + float(r[4]); a = e - float(r[6])
                    secs = [s for s in range(int(a // 1000), int(e // 1000) + 1) if s in S]
                    if secs: out[c].append((m.tokens(box[(r[1], r[3])]), [S[s] for s in secs]))
    return out

pool = collections.defaultdict(list)
for D in sys.argv[1:]:
    name = os.path.basename(D.rstrip("/")).replace("comp_full1b", "comp_full1")
    for c, v in reads(D).items(): pool[(name, c)] += v
print(f"{'session':18s} {'cond':4s} | tears/read (n) <150 | 150-400 | >=400 | phase (reads>=3 s): first s / middle / last s tears per s")
for (s, c), v in sorted(pool.items()):
    cells = []
    for lo, hi, _ in m.BINS:
        w = [x for x in v if lo <= x[0] < hi]
        cells.append(f"{sum(sum(x[1]) for x in w) / max(1, len(w)):5.1f} ({len(w):2d})")
    L = [x[1] for x in v if len(x[1]) >= 3]
    first = sum(x[0] for x in L) / max(1, len(L)); last = sum(x[-1] for x in L) / max(1, len(L))
    mid = sum(sum(x[1:-1]) for x in L) / max(1, sum(len(x) - 2 for x in L))
    print(f"{s:18s} {c:4s} | " + " | ".join(cells) + f" | {first:4.2f} / {mid:4.2f} / {last:4.2f}  (n={len(L)})")
