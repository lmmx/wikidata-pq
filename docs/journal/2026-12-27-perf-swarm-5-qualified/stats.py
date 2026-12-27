import json,sys,math,statistics as st
T={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,11:2.201}
rows=[json.loads(l) for f in sys.argv[2:] for l in open(f)]; ctl=sys.argv[1]
def g(r,m):
    if '.' in m: s,k=m.split('.'); return r['stages'][s][k]
    return r[m]
by={}
for r in rows: by.setdefault(r['arm'],{})[r['round']]=r
for m in ("wall_s","cpu_s","peak_rss_all_mb","maxrss_one_mb","disk_peak_gb","work_peak_gb","split.wall_s","run_main.wall_s","run_scholar.wall_s","finalise.wall_s","finalise.cpu_s"):
    out=[f"{m:20s}"]
    for a in by:
        out.append(f"{a} {st.mean(g(r,m) for r in by[a].values()):9.2f}")
    for a in by:
        if a==ctl: continue
        L=[math.log(g(by[a][k],m)/g(by[ctl][k],m)) for k in by[ctl] if k in by[a]]; n=len(L); mu=st.mean(L); h=T[n-1]*st.stdev(L)/n**.5 if n>1 else math.inf
        out.append(f"{a}/{ctl} {math.exp(mu):.3f} [{math.exp(mu-h):.3f}, {math.exp(mu+h):.3f}] n={n}")
    print("  ".join(out))
print({a:sorted({r['published_digest'][:12] for r in v.values()}) for a,v in by.items()}, "other cpu max",max(r['other_cpu_s'] for r in rows))
