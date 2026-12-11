"""Fixed-crop, stage-resolved tear rates in the matched-work sessions (bench/matched_gpu.py; paper Table 6).

  python live/matched_stage_tears.py <session dir> ...

Each block reads the same 24 crops; reads.jsonl gives, per read, device-clock start/end, prompt (vision encoder +
prefill) and decode times and prompt tokens. Tears come from VrApi's per-second Tear counter. We count tears only
in one-second samples that lie wholly inside a read's prompt phase (so read length does not inflate the rate), and
report tears per such second, by crop size and condition, plus a crop-paired comparison GPU vs CPU encoder.
"""
import gzip, json, os, re, sys, collections, statistics as st
import numpy as np

L = re.compile(r"^\s*(\d+\.\d+).*?Tear=(\d+),")
for D in sys.argv[1:]:
    log = os.path.join(D, "vrapi.log")
    f = open(log, errors="ignore") if os.path.exists(log) else gzip.open(log + ".gz", "rt", errors="ignore")
    S = {int(float(m[1])): int(m[2]) for m in (L.match(l) for l in f) if m}     # second -> tears in the second ending there
    R = [json.loads(l) for l in open(os.path.join(D, "reads.jsonl"))]
    per = collections.defaultdict(lambda: [0, 0])                              # (cond, image) -> [tears, seconds]
    tok = {}
    for r in R:
        a = r["start_dev_ms"] / 1000; b = a + r["prompt_ms"] / 1000
        # VrApi line at time t summarises (t-1, t]; take whole seconds inside [a, b]
        secs = [t for t in range(int(np.ceil(a)) + 1, int(np.floor(b)) + 1) if t in S]
        p = per[(r["cond"], r["image"])]; p[0] += sum(S[t] for t in secs); p[1] += len(secs)
        tok[r["image"]] = r["prompt_n"] - 197
    print(f"== {os.path.basename(D.rstrip('/'))}: tears per second wholly inside the prompt phase (encoder + prefill)")
    bins = [(0, 300, "<300 vis. tok"), (300, 2000, ">=300")]
    for c in ("GD", "GL", "CD", "CL"):
        cells = []
        for lo, hi, lab in bins:
            ks = [k for k in per if k[0] == c and lo <= tok[k[1]] < hi]
            t = sum(per[k][0] for k in ks); s = sum(per[k][1] for k in ks)
            cells.append(f"{lab}: {t / s if s else float('nan'):5.2f} ({s:3d} s, {len({k[1] for k in ks if per[k][1]})} crops)")
        print(f"  {c}  " + "  |  ".join(cells))
    for g, cpu in (("GD", "CD"), ("GL", "CL")):
        imgs = [i for i in tok if per[(g, i)][1] and per[(cpu, i)][1]]
        d = [per[(g, i)][0] / per[(g, i)][1] - per[(cpu, i)][0] / per[(cpu, i)][1] for i in imgs]
        rng = np.random.default_rng(0); bs = [np.mean(rng.choice(d, len(d))) for _ in range(4000)]
        hi_ = sum(1 for x in d if x > 0)
        print(f"  paired {g}-{cpu} over {len(imgs)} crops with whole prompt seconds in both: mean diff {np.mean(d):+.2f} tears/s "
              f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], GPU higher on {hi_}/{len(d)}")
    # rate vs crop size within GPU-encoder conditions (rank correlation per crop)
    for c in ("GD", "CD"):
        xs = [tok[k[1]] for k in per if k[0] == c and per[k][1]]; ys = [per[k][0] / per[k][1] for k in per if k[0] == c and per[k][1]]
        rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
        print(f"  {c}: rank corr (crop tokens, tear rate in prompt seconds) = {np.corrcoef(rx, ry)[0, 1]:+.2f} over {len(xs)} crops")
