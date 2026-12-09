"""Correct-by-deadline comparison of two live runs (paired by clip, product-level bootstrap), plus discordant clips.
  llm-env python live_deadline.py A.tsv:RULE B.tsv:RULE
A decision counts at deadline D only if the loop acted on it by D s after the clip's first frame (live_eval.act_times,
the paper's convention); later decisions = no answer. Bootstrap: 10,000 product resamples, seed 0 (as figures/fig_deadline.py).
"""
import collections, sys
import numpy as np
import real_eval as re_
from live_eval import act_times, tri

def load(arg):
    path, _, rule = arg.partition(":")
    out, act = {}, act_times(path)
    for l in open(path):
        if not l.strip() or l[0] == "#" or l.startswith("clip"): continue
        clip, r, ans, ms, *_ = l.rstrip("\n").split("\t")
        if rule and r != rule: continue
        p, c = clip.split("_")[0], clip.split("_")[1]
        t = act.get((clip, r), {}).get(int(float(ms)), float(ms)) if ans != "ABSTAIN" else float(ms)
        out[clip] = (re_.outcome(tri(ans), None if c == "c" else tuple(re_.TRUTH[p])), t / 1e3)
    return out

A, B = load(sys.argv[1]), load(sys.argv[2])
clips = sorted(set(A) & set(B)); prods = sorted({c.split("_")[0] for c in clips})
rng = np.random.default_rng(0); idx = rng.integers(0, len(prods), (10000, len(prods)))
print(f"A={sys.argv[1]}  B={sys.argv[2]}  ({len(clips)} clips, {len(prods)} products)")
print(" D(s)   A C/W/F    B C/W/F    B-A correct [95% CI]   B-A wrong+false [95% CI]")
for D in (5, 7.5, 10, 12.5, 15, 20, 30, 1e9):
    per = collections.defaultdict(lambda: np.zeros(2)); tot = {"A": collections.Counter(), "B": collections.Counter()}
    for c in clips:
        oa = A[c][0] if A[c][1] <= D else "late"; ob = B[c][0] if B[c][1] <= D else "late"
        tot["A"][oa] += 1; tot["B"][ob] += 1
        bad = lambda o: o in ("wrong", "false")
        per[c.split("_")[0]] += [(ob == "correct") - (oa == "correct"), bad(ob) - bad(oa)]
    M = np.array([per[p] for p in prods]); bs = M[idx].sum(1)
    ci = np.percentile(bs, [2.5, 97.5], axis=0)
    f = lambda t: f"{t['correct']:2d}/{t['wrong']}/{t['false']}"
    print(f"{'all' if D > 1e8 else D:>5}   {f(tot['A']):9s}  {f(tot['B']):9s}  {M[:,0].sum():+3.0f} [{ci[0,0]:+.0f}, {ci[1,0]:+.0f}]"
          f"            {M[:,1].sum():+3.0f} [{ci[0,1]:+.0f}, {ci[1,1]:+.0f}]")
onlyA = [c for c in clips if A[c][0] == "correct" and B[c][0] != "correct"]
onlyB = [c for c in clips if B[c][0] == "correct" and A[c][0] != "correct"]
print(f"correct only in A ({len(onlyA)}): " + ", ".join(f"{c}->{B[c][0]}" for c in onlyA))
print(f"correct only in B ({len(onlyB)}): " + ", ".join(f"{c}->{A[c][0]}" for c in onlyB))
print("products with A-only:", len({c.split('_')[0] for c in onlyA}), " B-only:", len({c.split('_')[0] for c in onlyB}))
