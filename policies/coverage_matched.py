"""Coverage-matched comparison for the paper's Table 2: VLM agreement made stricter (k of the first seven frames
must agree, dates only, impossible dates ignored) until its coverage falls to the cross-check's, with headset reads.

  python policies/coverage_matched.py
"""
import collections, sys
sys.argv = [sys.argv[0]]
import replay_time as rt
import real_eval as re_
import reading_policy as rp

def until_k(fr, k, gated):
    seen = collections.Counter(); read = []
    for i, x in enumerate(fr):
        if gated and x["level"] not in rp.GATE_LEVELS: continue
        read.append(i); v = x["v"]
        if v == rp.NONE or not rp.valid(v): continue
        seen[v] += 1
        if seen[v] == k: return v, i + 1, read
    return "abstain", len(fr), read

import json
hv = {json.loads(l)["image"]: json.loads(l) for l in open(rt.VLM)}
lt = {}
products = [p for p in sorted(re_.TRUTH) if p >= "p004"]
clips = {(p, c): rt.clip_frames(p, c, hv, lt) for p in products for c in "abdc"}
rules = {f"VLM dates, {k} agree{', gated' if g else ''}": (lambda fr, k=k, g=g: until_k(fr, k, g)) for k in (2, 3, 4, 5) for g in (False, True)}
rules["cross-check"] = rt.ocr_confirmed_skip; rules["OCR repeat"] = rt.ocr_until2
print(f"{'rule':30s} C   W   F   cov%  prec%  strict C/W")
for name, f in rules.items():
    cnt = collections.Counter(); cs = collections.Counter()
    for (p, c), fr in clips.items():
        for x in fr: x["v"] = x["hvlm"]
        a, n, rd = f(fr); truth = None if c == "c" else tuple(re_.TRUTH[p])
        o = re_.outcome(a, truth); cnt[o] += 1; cs[rt.strict(o, a, truth)] += 1
    em = cnt["correct"] + cnt["wrong"] + cnt["false"]
    print(f"{name:30s} {cnt['correct']:3d} {cnt['wrong']:3d} {cnt['false']:3d} {100*(cnt['correct']+cnt['wrong'])/111:5.1f} {100*cnt['correct']/em if em else 0:5.1f}  {cs['correct']}/{cs['wrong']}")
