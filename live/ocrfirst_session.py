"""Interleaved same-session comparison beside Quill Player: app alone (A), OCR repeat only (O), the cross-check (K),
OCR-first racing the cross-check (F) and the delayed VLM fallback (Y), on the same 30 clips in mirrored order
(live/run_matched_live.sh; rules in live/liveloop2.cpp).

  python live/ocrfirst_session.py <session dir> [<session dir> ...]

Per block: stale refreshes (%), logged Tear events per 1,000 observed refreshes (first 3 s of a block dropped, as in
refresh_cost.py), VLM reads launched per clip, and correct / wrong / false dates acted on by 10, 12 and 20 s and at the
end, lenient and strict; pooled, also logged tears per clip and minutes per block (a read in flight when OCR
answers runs to completion, which can lengthen a block). Decision times are when the loop acts (live_eval.act_times). Pooled per condition, and paired
by product against OCR repeat (bootstrap over products, both blocks pooled).
"""
import numpy as np
import sys
from collections import Counter, defaultdict
from pathlib import Path

from display_revision import act_times, re_, read_blocks, tri
from refresh_cost import block_samples, log_samples
from replay_time import strict

RULE = {"O": "ocr2", "K": "xcheck", "F": "ocrfirst", "Y": "ocrdelay"}
NAME = {"A": "app alone", "O": "OCR repeat only", "K": "cross-check", "F": "OCR-first (race)", "Y": "delayed VLM fallback"}
DEADLINES = (10, 12, 20, 1e9)


def decisions(path, rule):
    acted = act_times(path)
    launched, out = {}, []
    rows = [line.rstrip("\n").split("\t") for line in path.open()]
    for r in rows:
        if r[0] == "#" and len(r) >= 7 and r[2] == rule and r[3] == "source":
            launched[r[1]] = int(r[6])
    for r in rows:
        if r[0] in ("#", "clip") or len(r) < 7 or r[1] != rule:
            continue
        clip, ans, ms = r[0], r[2], int(float(r[3]))
        product, posture = clip.split("_")[:2]
        truth = None if posture == "c" else tuple(re_.TRUTH[product])
        a = tri(ans)
        o = re_.outcome(a, truth)
        s = strict(o, a, truth) if ans != "ABSTAIN" else o
        t = acted.get((clip, rule), {}).get(ms, ms) / 1000 if ans != "ABSTAIN" else None
        out.append(dict(clip=clip, product=product, o=o, s=s, t=t, launched=launched.get(clip, 0)))
    return out


def counts(ds, key, deadline):
    c = Counter(d[key] for d in ds if d["t"] is not None and d["t"] <= deadline)
    return c["correct"], c["wrong"], c["false"]


def fmt(ds):
    cells = []
    for D in DEADLINES:
        l, s = counts(ds, "o", D), counts(ds, "s", D)
        cells.append(f"{l[0]:2d}/{l[1]}/{l[2]} (s {s[0]}/{s[1]})")
    return "  ".join(cells)


def boot(a, b, deadline, key="o", n=10000):
    """Paired difference in correct dates by `deadline`, bootstrap over products (10,000 resamples, seed 0, 2.5/97.5
    percentiles: the scheme of policies/live_deadline.py and figures/fig_deadline.py)."""
    per = defaultdict(lambda: [0, 0])
    for i, ds in enumerate((a, b)):
        for d in ds:
            per[d["product"]][i] += d[key] == "correct" and d["t"] is not None and d["t"] <= deadline
    prods = sorted(per)
    diffs = np.array([per[p][0] - per[p][1] for p in prods])
    idx = np.random.default_rng(0).integers(0, len(prods), (n, len(prods)))
    lo, hi = np.percentile(diffs[idx].sum(1), [2.5, 97.5])
    return int(diffs.sum()), int(round(lo)), int(round(hi))


def summary(pooled, disp, title):
    print(title)
    for c in ("A", "O", "K", "F", "Y"):
        if c not in disp:
            continue
        hz, tear, stale, n = disp[c]
        line = f"    {c:2s} {NAME[c]:20s} {100 * stale / hz:6.2f}  {1000 * tear / hz:7.2f}  {60 * tear / n:6.1f}/min"
        if c in pooled:
            ds = pooled[c]
            line += f"  {sum(d['launched'] for d in ds) / len(ds):6.2f}   {fmt(ds)}"
            tc = sorted(d["t"] for d in ds if d["o"] == "correct")
            line += f"  median to correct {tc[len(tc) // 2]:.1f} s" if tc else ""
            nb = len(ds) / 30   # 30 clips per block
            line += f"  tears/clip {tear / len(ds):.2f}  min/block {n / 60 / nb:.1f}"
        print(line)
    for ref in ("O", "K"):
        if ref not in pooled:
            continue
        print(f"  paired by product against {NAME[ref]} (correct dates; 95% bootstrap CI over products):")
        for c in ("K", "F", "Y"):
            if c in pooled and c != ref:
                cells = []
                for Dl in DEADLINES:
                    for key in ("o", "s"):
                        d, lo, hi = boot(pooled[c], pooled[ref], Dl, key)
                        cells.append(f"{'end' if Dl > 1e8 else str(Dl) + ' s'}{' strict' if key == 's' else ''} {d:+d} [{lo:+d}, {hi:+d}]")
                print(f"    {c} - {ref}: " + "; ".join(cells))


def main():
    allp, alld = defaultdict(list), defaultdict(lambda: [0, 0, 0, 0])
    for arg in sys.argv[1:]:
        D = Path(arg)
        samples = log_samples(D)
        pooled = defaultdict(list)
        disp = defaultdict(lambda: [0, 0, 0, 0])
        print(f"== {D.name}")
        print("blk cond                  stale%  Tear/1k  tears/min  VLM/clip  correct/wrong/false by 10 s, 12 s, 20 s, end (strict)")
        for b in read_blocks(D):
            c = b["cond"]
            ss = block_samples(samples, b)
            hz, tear, stale = sum(s[1] for s in ss), sum(s[2] for s in ss), sum(s[3] for s in ss)
            for acc in (disp[c], alld[c]):
                acc[0] += hz; acc[1] += tear; acc[2] += stale; acc[3] += len(ss)
            line = f"{b['block']:>3s} {c:2s} {NAME[c]:20s} {100 * stale / hz:6.2f}  {1000 * tear / hz:7.2f}  {60 * tear / len(ss):6.1f}/min"
            if c in RULE:
                path = next(D.glob(f"live2_*_b{b['block']}_{c}.tsv"))
                ds = decisions(path, RULE[c])
                pooled[c] += ds; allp[c] += ds
                line += f"  {sum(d['launched'] for d in ds) / len(ds):6.2f}   {fmt(ds)}"
            print(line + ("" if b["valid"] == "1" else "  INVALID"))
        summary(pooled, disp, "pooled over blocks:")
    if len(sys.argv) > 2:
        summary(allp, alld, "== all sessions pooled:")


if __name__ == "__main__":
    main()
