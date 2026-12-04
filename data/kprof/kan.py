import sys, csv, collections
for f in sys.argv[1:]:
    rows=[(r[1].strip(), float(r[2])) for r in csv.reader(open(f)) if r and r[0]!='op name']
    tot=sum(d for _,d in rows); mx=max(d for _,d in rows)
    long14=[d for _,d in rows if d>13.9]; long11=[d for _,d in rows if d>11.1]; long8=[d for _,d in rows if d>8.3]
    print(f"== {f}: {len(rows)} kernels, total {tot:.0f} ms, max {mx:.1f} ms; >13.9ms: {len(long14)} ({100*sum(long14)/tot:.0f}% of time); >11.1: {len(long11)} ({100*sum(long11)/tot:.0f}%); >8.3: {len(long8)}")
    by=collections.defaultdict(list)
    for k,d in rows: by[k].append(d)
    for k,v in sorted(by.items(), key=lambda x:-sum(x[1]))[:6]:
        v.sort(); print(f"   {k:42s} n={len(v):5d} sum={sum(v):7.0f} max={v[-1]:6.1f} p99={v[int(.99*(len(v)-1))]:6.1f} >13.9:{sum(1 for d in v if d>13.9)}")
