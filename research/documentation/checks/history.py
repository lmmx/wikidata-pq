"""A second implementation from pinned records, without importing the generator.
Arguments: results directory, generated JSON, path for chain cross-check JSON.
Test assertions use the dashboard's precision and critical-value table."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import stdev,fmean
from math import exp,sqrt,prod
import csv,json,re,sys,subprocess
from store import ROOT,HERE,runs,group,blob
MASTER='d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72'
BACK={'eta':(10,9),'split_eta':(10,),'pipeline_eta':(10,9),'finalise_eta':(9,8)}
T=(None,None,12.71,4.30,3.18,2.78,2.57,2.45,2.36,2.31,2.26)
def triple(vals):
    n=len(vals)
    half=stdev(vals)*T[min(n,10)]/sqrt(n) if n>=2 else 0
    return (float(format(fmean(vals),'.4g')),float(format(half,'.2g')),n)

def value(row,k):
    if not k.startswith('phase:'):
        x=row.get(k)
        return None if type(x) not in (int,float) else x
    _,span,f=k.split(':',2)
    d=row.get('phases',{})
    if span!='per_byte':return d.get(span,{}).get(f)
    a,b=d.get('finalise'),d.get('finalise_x3')
    if a and b and (f in a or f in b):
        return b.get(f,0)-a.get(f,0)

def relative(pair,key):
    x=[]
    for _,arms in pair:
        before=value(arms['before'],key)
        after=value(arms['after'],key)
        if not before or after is None:return None
        x.append(after/before)
    return fmean(x)

def duration(job):
    d=job.get('durations') or {}
    if d.get('setup_s') is None:return {}
    parts=[(k,v) for a in d['arms'].values() for k,v in a.items()]
    dd={'setup':d['setup_s'],'timed':sum(v for k,v in parts if k=='core')+(d.get('parity_s') or 0),
        'supplementary':sum(v for k,v in parts if k!='core')}
    dd['total']=sum(dd.values())
    return {'bench_duration_'+k+'_s':v for k,v in dd.items()}

def db(store,cpus):
    records=[]
    for r,p,jobs in runs(store):
        if r['tier']=='quick':
            records.append((r,jobs,'ledger'))
    for p in sorted((ROOT/'docs/benchmarks/backfill').glob('*.json')):
        d=json.loads(p.read_text())
        assert d['record']['reference']=='after' and d['record']['bench']=='11.0.0'
        records.append((d['record'],d['halves'],'backfill'))
    for r,jobs,source in records:
        def armdata(j):
            cpu=j['machine']['cpu'].replace('(R)','').lower().replace('platinum ','')
            model=next(c for c in cpus if c.lower() in cpu)
            arms={row['arm']:row for row in j['runs']}
            assert set(arms)=={'before','after'} and len(j['runs'])==2
            return model,arms
        a=jobs[0]['arms']
        key=(a['before']['sha'],a['after']['sha'])
        assert all((j['arms']['before']['sha'],j['arms']['after']['sha'])==key for j in jobs)
        yield (r,source,key,[(armdata(j),duration(j)) for j in jobs],
               [[armdata(j) for j in pair] for pair in group(jobs)])

def select_phases(records):
    ret=[]
    for span in ['split','pipeline','per_byte']:
        for r,source,(a,b),jobs,_ in reversed(records):
            samples=defaultdict(list)
            for (_,arms),_ in jobs:
                row=arms['after']
                phases=row.get('phases') or {}
                series=([span] if span!='per_byte' else ['finalise','finalise_x3'])
                for f in set().union(*(set(phases.get(s,{})) for s in series)):
                    k='phase:'+span+':'+f
                    if (v:=value(row,k)) is not None:samples[k].append(v)
            if samples:
                means={k:fmean(v) for k,v in samples.items()}
                total=sum(v for v in means.values() if v>0)
                picked=[k for k in sorted(means,key=means.get,reverse=True) if total and means[k]/total>=.08][:5]
                print(span,source,r['bench'],a[:7],b[:7],','.join(k.split(':',2)[2] for k in picked))
                ret.extend(picked)
                break
    return ret

def verify(store,path,out):
    data=json.loads(path.read_text())
    C=data['commits']
    cpus=data['cpus']
    pr=lambda i:('#'+str(C[i]['pr'])) if C[i]['pr'] else C[i]['sha'][:7]
    named=lambda num:next(i for i,c in enumerate(C) if c['pr']==num)
    assert data['master']==MASTER
    entries=list(db(store,cpus))
    hashes={h for _,_,pair,*_ in entries for h in pair}
    actual=subprocess.check_output(['git','log','--reverse','--first-parent','--format=%H',MASTER],cwd=ROOT,text=True)
    assert [c['sha'] for c in C]==[s for s in actual.splitlines() if s in hashes]
    assert len(C)==len(hashes)
    idx={c['sha']:i for i,c in enumerate(C)}
    figs={f['key']:f for f in data['figures']}
    assert len(entries)==len(data['records'])==142
    assert len(figs)==61 and len(C)==173 and len(cpus)==7
    print(len(entries),'edges,',len(C),'commits from',pr(0),'through',pr(len(C)-1),len(figs),'figures')
    print('phase selection, latest usable input in file order')
    assert select_phases(entries)==[k for k in figs if k.startswith('phase:')]
    print('phase selection if ledger only')
    select_phases([e for e in entries if e[1]=='ledger'])
    tests=Counter()
    for _,_,_,jobs,_ in entries:
        for (_,arms),_ in jobs:
            for row in arms.values():
                for total,a,b in [('finalise_cpu','compact_cpu','sort_cpu'),
                                  ('finalise_wall','compact_wall','sort_wall'),
                                  ('total_wall','wall','finalise_wall'),
                                  ('measured_wall','total_wall','split_wall_total'),
                                  ('measured_cpu','cpu_total','finalise_cpu')]:
                    if all(k in row for k in (total,a,b)):
                        extra=row['split_cpu_total'] if total=='measured_cpu' else 0
                        assert abs(row[total]-row[a]-row[b]-extra)<1e-6
                        tests[total]+=1
    print('verified arm sums',dict(tests))
    backfills=[]
    stats=Counter()
    points=defaultdict(list)
    rounds=defaultdict(dict)
    for (rec,source,(before,after),jobs,pairs),link in zip(entries,data['records']):
        mj=int(rec['bench'].split('.')[0])
        b,a=idx[before],idx[after]
        assert (link['before'],link['after'],link['source'],link['bench'])==(b,a,source,rec['bench'])
        reverse=source=='backfill'
        if reverse:
            assert pr(a)=='#132'
            backfills.append(pr(b))
        for (cpu,arms),took in jobs:
            for j,row in [(a,arms['after']),(b,arms['before']),(a,took)]:
                for k in figs:
                    for model,computed,field in [(mj,False,k)]+[(m,True,f'{k}_{m}') for m in BACK.get(k,())]:
                        v=value(row,field)
                        if v is not None:points[k,model,computed,mj,j].append((cpu,v))
        for k in figs:
            ratios=[relative(pair,k) for pair in pairs]
            if any(ratios):
                vals=[100*((1/v if reverse else v)-1) for v in ratios if v]
                rounds[k][(b if reverse else a,a if reverse else b,source,mj)]=triple(vals)
    print('backfill PRs',*sorted(backfills,key=lambda q:int(q[1:])))
    counts=Counter()
    comparisons=[]
    for k,f in figs.items():
        q=Counter()
        for line in f['lines']:
            for p in line['points']:
                cols=(k,line['model'],line['computed'],line['measured_by'],p['c'])
                vals=points.pop(cols)
                assert triple([v for _,v in vals])==(p['m'],p['e'],p['n']),cols
                bycpu=defaultdict(list)
                for cpu,v in vals:bycpu[cpu].append(v)
                assert {str(cpus.index(cpu)):list(triple(v)) for cpu,v in bycpu.items()}==p['k'],cols
                q['earlier' if line['computed'] else 'mixed']+=1
                q['cpu']+=len(bycpu)
                if k=='eta' and not line['computed']:
                    counts.update(cpu for cpu,_ in vals)
                    if all(x in bycpu for x in ('EPYC 7763','EPYC 9V45')):
                        comparisons.append((fmean(bycpu['EPYC 9V45'])/fmean(bycpu['EPYC 7763']),pr(p['c']),line['measured_by']))
        for c in f['changes']:
            key=(c['c'],c['vs'],c['source'],c['bench'])
            assert rounds[k].pop(key)==(c['m'],c['e'],c['n']),(k,key)
            q[c['source']]+=1
            q['singleton']+=(c['n']==1)
        stats.update(q)
        yield [k,f['kind'],f['unit'],f['boundary'],f['role'],*[q[col] for col in COLS]]
    assert not points and not any(rounds.values())
    print('checked',dict(stats))
    print('CPU counts on original ETA series',dict(counts.most_common()))
    print('9V45 / 7763 same-commit same-major mean ETA (unrounded observations)',len(comparisons),'pairs',
          'mean',round(fmean(r[0] for r in comparisons),5),'range',min(comparisons),max(comparisons))
    print('b18 start',pr(data['starts']['18']),'first 7763 ETA',
          pr(next(p['c'] for l in figs['eta']['lines'] if l['measured_by']==18 and not l['computed']
                  for p in l['points'] if str(cpus.index('EPYC 7763')) in p['k'])))
    for num in (134,140,148):
        print('change at',num,[(k,c['m']) for k in ('measured_wall','wall','split_wall_total','measured_cpu','cpu_total','partition_cpu','close_cpu','split_cpu_total')
                                for c in figs[k]['changes'] if c['c']==named(num)])
    ledger=sorted((r for r in data['records'] if r['source']=='ledger'),key=lambda r:r['after'])
    baseline=named(133)
    print('adjacent ledger records with nonidentical join commits since #133',
          sum(x['after']!=y['before'] for x,y in zip(ledger,ledger[1:]) if x['after']>=baseline))
    golden={}
    for k,f in figs.items():
        changes={(v['vs'],v['c']):v for v in f['changes'] if v['source']=='ledger'}
        history=[]
        factors=[]
        half=[]
        stop=None
        for r in ledger:
            if r['after']<=baseline:continue
            c=changes.get((r['before'],r['after']))
            if c is None:
                stop=r['after']
                break
            factors.append(1+c['m']/100)
            half.append((c['e']/(100+c['m']))**2)
            ratio=prod(factors)
            e=sqrt(sum(half))
            history.append([c['c'],100*(ratio-1),100*(ratio*exp(-e)-1),100*(ratio*exp(e)-1)])
        golden[k]={'curve':history,'stop':stop}
        if k in ('measured_wall','measured_cpu','eta','disk_peak_mb','peak_sum_rss_mb','release_wall_modelled','finalise_link_7_wall'):
            print(k,'#133',len(history),'steps',([pr(history[-1][0])]+[round(x,3) for x in history[-1][1:]]) if history else 'empty',
                  ('break '+pr(stop)) if stop else 'end')
    out.write_text(json.dumps({'baseline':baseline,'chains':golden}))
    print('chain lengths',dict(sorted(Counter(len(c['curve']) for c in golden.values()).items())))

COLS=['mixed','earlier','cpu','ledger','backfill','singleton']
if __name__=='__main__':
    rows=list(verify(*map(Path,sys.argv[1:])))
    with (HERE/'evidence/figures.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['metric','kind','unit','boundary','role',*COLS])
        w.writerows(rows)
