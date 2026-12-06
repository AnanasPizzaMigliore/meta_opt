"""Unbiased same-evidence comparison (paper Sec. 6.2): score the cross-check and OCR repeat on every fixed subset of
k of the first seven frames (in order), so neither rule chooses the other's frames. Headset VLM reads; OCR dates from
the offline pipeline ("py") or the headset's C++ port ("port", data/real/live2/onloc_port_2292_frames.tsv.gz).
  K=4 python policies/fixed_subsets.py
"""
import sys, json, gzip, itertools, statistics as st
sys.path.insert(0, 'policies')
import real_eval as re_, replay_time as rt
from live_eval import tri
import os
K = int(os.environ.get("K", 4))  # (replay_time reads sys.argv, so k comes from the environment)
hv = {x['image']: x for x in map(json.loads, rt.VLM.open())}
port = {}
for l in gzip.open('data/real/live2/onloc_port_2292_frames.tsv.gz', 'rt'):
    r = l.rstrip('\n').split('\t'); port[r[0]] = tri(r[2]) if r[2] != 'NONE' else rt.rp.NONE
clips = {}
for p in sorted(re_.TRUTH):
    if p < 'p004': continue
    for c in 'abdc':
        d = re_.L / f'{p}_{c}_rot0'
        keys = sorted(json.load(open(d / 'reads_cap1024.json')))[:7]
        fr = rt.clip_frames(p, c, hv, {})
        for f, k in zip(fr, keys):
            f['v'] = f['hvlm'] if f['hvlm'] is not None else rt.rp.NONE
            f['port'] = port.get(f'{p}_{c}_rot0_{k}', rt.rp.NONE)
        clips[p, c] = fr
def run(src, strict):
    res = []
    for sub in itertools.combinations(range(7), K):
        cx = co = 0
        for (p, c), fr in clips.items():
            t = None if c == 'c' else tuple(re_.TRUTH[p])
            fs = [dict(f, ocr=f[src] if src == 'port' else f['ocr']) for i, f in enumerate(fr) if i in sub]
            for rule in (rt.ocr_confirmed_skip, rt.ocr_until2):
                a = rule(fs)[0]; o = re_.outcome(a, t)
                if strict: o = rt.strict(o, a, t)
                if o == 'correct':
                    if rule is rt.ocr_confirmed_skip: cx += 1
                    else: co += 1
        res.append((cx, co))
    return res
for src in ('ocr', 'port'):
    for strict in (False, True):
        r = run(src, strict); m = [a - b for a, b in r]
        print(f"OCR={'py' if src=='ocr' else 'port'} {'strict' if strict else 'lenient'} k={K}: subsets {len(r)}, "
              f"cross-check mean {st.mean(a for a,_ in r):.1f}, OCR repeat mean {st.mean(b for _,b in r):.1f}, "
              f"margin mean {st.mean(m):+.1f} (min {min(m):+d}, max {max(m):+d})")
