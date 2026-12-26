# fact.py RUNS.jsonl...: paired ratios (geometric mean, 95% t interval of the logs) of the five arms
import json,math,statistics as s,sys
T={2:12.71,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262,12:2.201}
def iv(l):
    m=s.mean(l); h=T[len(l)]*s.stdev(l)/len(l)**.5 if len(l)>1 else float('nan'); return '%.3f [%.3f, %.3f]'%(math.exp(m),math.exp(m-h),math.exp(m+h))
P=[('M35','S35','pq-glue master, D off / released'),('D35','M35','D on / off, mibz2 .35'),('D38','M38','D on / off, mibz2 .38'),('D35','S35','D / released stack'),('M38','M35','mibz2 .38/.35, D off'),('D38','D35','mibz2 .38/.35, D on'),('D38','S35','both / released')]
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; g={(r['round'],r['arm']):r for r in R}; rounds=sorted({r['round'] for r in R}); arms=sorted({r['arm'] for r in R})
    rounds=[r for r in rounds if all((r,a) in g for a in arms)]
    print('##',f,'rounds',len(rounds),'digests',{r['digest'] for r in R},'files',{r['files'] for r in R})
    K=[k for k in ('wall','cpu','peak_anon_mb','anon_peak') if k in R[0]]
    for a in arms: print('  ',a,' '.join('%s %.2f'%(k,s.median(g[r,a][k] for r in rounds)) for k in K))
    for x,y,n in P:
        if x in arms and y in arms: print('  %-34s'%n,'  '.join(k+' '+iv([math.log(g[r,x][k]/g[r,y][k]) for r in rounds]) for k in K))
    if {'M35','D35','M38','D38'}<=set(arms):
        for k in K:
            print('   pooled',k,'D',iv([(math.log(g[r,'D35'][k]/g[r,'M35'][k])+math.log(g[r,'D38'][k]/g[r,'M38'][k]))/2 for r in rounds]),' mibz2',iv([(math.log(g[r,'M38'][k]/g[r,'M35'][k])+math.log(g[r,'D38'][k]/g[r,'D35'][k]))/2 for r in rounds]))
