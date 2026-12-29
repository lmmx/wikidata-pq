"""Use the published metric lists at a revision but recompute paired contrasts from each job."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev, median
from math import sqrt
from hashlib import sha256
import csv, json, ast, sys, zipfile
from versions import source
from oldproject import rows, schedule, corrected
from oldmath import EV
def metrics(sha):
    top=ast.parse(source(sha,'bench/combine.py')).body
    node=next(s for s in top if isinstance(s,ast.Assign) and s.targets[0].id=='METRICS')
    return [t[1] for t in ast.literal_eval(node.value)]
def source_jobs(d,n,project):
    with (EV/'action-archives.tsv').open() as f: entries=list(csv.DictReader(f,delimiter='\t'))
    raw={}
    for e in entries:
        if int(e['run'][-5:])!=n:continue
        file=d/e['run']/(e['id']+'.zip')
        assert sha256(file.read_bytes()).hexdigest()==e['sha256']
        with zipfile.ZipFile(file) as z:
            o=json.loads(z.read('results.json'))
        for r in o['runs']:
            raw[(int(e['id']),r['arm'])]=dict(r,throughput=o['workload']['entities']/r['wall'])
    reduced=list(rows(n))
    for r in reduced:
        v=raw[r['id'],r['arm']]
        if project:
            p=schedule(corrected(r),False)
            for key in ('finalise_eta','eta','refs_eta','eta_refs','release_wall_modelled'):
                v[key]=p[key]
        yield r['round'],r['order'],r['arm'],v

def calculate(jobs,k):
    d=defaultdict(dict)
    for rnd,order,arm,r in jobs:
        d[rnd,order][arm]=r.get(k)
    rounds=defaultdict(list)
    for (i,order),pair in d.items():
        if pair['before'] and pair['after'] is not None:
            rounds[i].append(pair['after']/pair['before'])
    pairs=[p for p in rounds.values() if len(p)==2]
    if not pairs:return
    ar=[100*(fmean(pair)-1) for pair in pairs]
    geo=[100*((sqrt(a*b) if a>0 and b>0 else (a+b)/2)-1) for a,b in pairs]
    width=lambda x:0 if len(x)==1 else stdev(x)*({2:12.71,3:4.30}[len(x)])/sqrt(len(x))
    return len(pairs),fmean(ar),width(ar),fmean(geo),width(geo)
def verify(d):
    with (EV/'oldpairs.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('last5 list_from key n arithmetic width geometric width_geo'.split())
        for n,h in [(30334,'fde78af'),(37787,'a0ca3d9'),(39011,'b90dda2'),(18967,'62ea815'),(18967,'77d3559')]:
            keys=metrics(h)
            jobs=list(source_jobs(d,n,h=='77d3559'))
            relative={k:calculate(jobs,k) for k in keys}
            changed={k:r for k,r in relative.items() if r}
            assert (len(changed),sum(1 for r in changed.values() if abs(r[1])>r[2]))=={
                'fde78af':(32,4),'a0ca3d9':(33,0),'b90dda2':(36,0),'62ea815':(59,6),'77d3559':(60,7)
            }[h],(h,len(changed),sum(1 for r in changed.values() if abs(r[1])>r[2]))
            for k,r in changed.items():w.writerow([n,h,k,r[0],*[round(x,5) for x in r[1:]]])
            print(n,'listed',len(keys),'paired',len(changed),'absent',[k for k in keys if k not in changed])
            print('  exclude zero in arithmetic intervals',[(k,round(r[1],2),round(r[2],2)) for k,r in changed.items() if abs(r[1])>r[2]])
            if n==18967:
                diffs=sorted([(abs(a-b),k) for k,(_,a,e,b,g) in changed.items()],reverse=True)
                print('  median absolute difference',round(median(x for x,k in diffs),4),'largest',[(k,round(x,3)) for x,k in diffs[:6]])
if __name__=='__main__':verify(Path(sys.argv[1]))
