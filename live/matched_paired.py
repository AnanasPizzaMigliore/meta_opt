"""Crop-paired tears and stale refreshes per read between conditions of one matched session (bench/matched_gpu.py).

  python live/matched_paired.py <session dir>[,<session dir>...] <base cond> <cond> ...

Several comma-separated session dirs (same crops) are pooled: each crop is averaged over all their blocks.
A VrApi line stamped T reports the tears of (T-2, T-1] (checked against per-frame compositor traces,
live/compositor_trace.py), so it is credited to that second (2026-12-11; before, to (T-1, T]: per-read
tears change by < 0.5, stale levels by ~10 %, paired differences by < 1 %; set VRAPI_SHIFT=0 for the old crediting).

Per read, VrApi Tear and Stale counts are credited by overlap of each one-second sample with [start, end]; each crop is
averaged over its blocks per condition; differences are bootstrapped over crops (10,000 resamples, seed 0).
"""
import gzip, json, re, sys, collections, numpy as np
L = re.compile(r"^\s*(\d+\.\d+).*?FPS=(\d+)/(\d+),.*?Tear=(\d+),.*?Stale=(\d+)")
def ov(a,b,c,d): return max(0.0, min(b,d)-max(a,c))
def boot(x,n=10000):
    x=np.asarray(x,float); m=x[np.random.default_rng(0).integers(0,len(x),(n,len(x)))].mean(1); return np.percentile(m,[2.5,97.5])
import os
SH=int(os.environ.get("VRAPI_SHIFT", 1))
DS, base, others = sys.argv[1].split(","), sys.argv[2], sys.argv[3:]
S={}; R=[]
for si,D in enumerate(DS):
    for l in gzip.open(D+"/vrapi.log.gz","rt",errors="ignore"):
        m=L.match(l)
        if m: S[int(round(float(m[1])))-SH]=(int(m[4]),int(m[5]))
    B={int(b.split("\t")[0]) for b in list(open(D+"/blocks.tsv"))[1:] if b.split("\t")[4].strip()=="1"}
    R+=[r for r in map(json.loads, open(D+"/reads.jsonl")) if r["block"] in B]
pc=collections.defaultdict(lambda: collections.defaultdict(list)); sz={}; wall=collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    a=r["start_dev_ms"]/1000; e=r["end_dev_ms"]/1000
    t_=s_=0.0
    for t in range(int(a),int(e)+2):
        if t in S: w=ov(t-1,t,a,e); t_+=S[t][0]*w; s_+=S[t][1]*w
    pc[r["cond"]][r["image"]].append((t_,s_)); sz[r["image"]]="small" if r["prompt_n"]-197<300 else "large"
    wall[r["cond"]][r["image"]].append(r["wall_s"])
for o in others:
  for group in ("small","large","all"):
    imgs=[i for i in pc[base] if i in pc[o] and (group=="all" or sz[i]==group)]
    for k,name in ((0,"tears"),(1,"stale")):
        b=np.array([np.mean([x[k] for x in pc[base][i]]) for i in imgs]); c=np.array([np.mean([x[k] for x in pc[o][i]]) for i in imgs])
        lo,hi=boot(c-b)
        print(f"{o}-{base} {group:5s} n={len(imgs):2d} {name}/read {b.mean():6.1f} -> {c.mean():6.1f}  diff {np.mean(c-b):+6.1f} [{lo:+.1f}, {hi:+.1f}]  ({100*np.mean(c-b)/b.mean():+.0f}%) lower on {sum(c<b)}/{len(imgs)}")
    wb=np.array([np.mean(wall[base][i]) for i in imgs]); wc=np.array([np.mean(wall[o][i]) for i in imgs])
    print(f"{o}-{base} {group:5s} mean read {wb.mean():.2f} -> {wc.mean():.2f} s")
