# pair.py CONTROL ARM RUNS.jsonl... : paired ratios (geometric mean, 95% t interval of the logs) over the files' rounds
import json,math,statistics as s,sys
T={2:12.71,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262,11:2.228,12:2.201}
c,a=sys.argv[1:3]
for f in sys.argv[3:]:
    R=[json.loads(l) for l in open(f)]; g={(r['round'],r['arm']):r for r in R}
    rounds=sorted({r['round'] for r in R if (r['round'],a) in g and (r['round'],c) in g})
    print(f,len(rounds),'rounds, digests',{r['digest'] for r in R},'parity',all(r['parity'] for r in R))
    for k in('wall','cpu','peak_anon_mb'):
        l=[math.log(g[r,a][k]/g[r,c][k]) for r in rounds]; m=s.mean(l); h=T[len(l)]*s.stdev(l)/len(l)**.5
        print('  %-13s %.3f [%.3f, %.3f]  %.2f -> %.2f'%(k,math.exp(m),math.exp(m-h),math.exp(m+h),s.median(g[r,c][k] for r in rounds),s.median(g[r,a][k] for r in rounds)))
