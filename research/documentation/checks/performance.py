"""Reconcile old samples and #267, independently of the public report renderer."""
from math import sqrt, log, exp, ceil, isclose
from pathlib import Path
from statistics import mean, stdev, linear_regression
import json, sys, re
D=Path(__file__).resolve().parents[1]
B=D.parents[1]
J=B/'docs/journal'
sys.path.insert(0,str(B/'bench'))
import release, combine
old=(B/'docs/guide/performance.md').read_text()
journal=(J/'2026-10-03-release-20260928-run.md').read_text()
def table(body):
    return [[v.strip() for v in l.strip('|').split('|')] for l in body.splitlines() if l.startswith('|') and re.match(r'[ 0-9]',l[1])]
def num(v):
    return float(v.replace(',','').replace('×','').replace('x','').replace('%','').split()[0])
source=table(old)
journal_rows=table(journal)
totals=[row for row in source if len(row)==5 and row[0] in ('main','scholarly')]
for i,row in enumerate(totals):
    set_name=('scholar','main')[i]
    n=tuple(map(num,row[1:]))
    assert any(r[0].startswith(set_name) and r[1:]==row[1:] for r in journal_rows)
    assert n[0]==release.RELEASE_CHUNKS[set_name]
    assert n[1]==getattr(release,'RELEASE_'+set_name.upper()+'_ENTITIES')
    assert round(n[3]*1e9)==release.RELEASE_SOURCE_BYTES[set_name]
assert sum(num(s[2]) for s in totals)==release.RELEASE_ENTITIES==121815642
assert sum(num(s[1]) for s in totals)==23035
print('Route totals and bench scale agree:',int(sum(num(s[1]) for s in totals)),'set chunks,',release.RELEASE_ENTITIES,'entities')
assert '103,272,886,026 bytes' in (J/'2026-10-01-official-dump-releases.md').read_text()
assert release.RELEASE_DUMP_BYTES==103488697311
print('Historical 20260928 dump 103272886026 bytes vs model dump',release.RELEASE_DUMP_BYTES,'download seconds',release.RELEASE_DUMP_BYTES/release.RELEASE_DOWNLOAD_RATE)
samples=[s for s in source if len(s)==3 and s[0][0].isdigit()]
assert len(samples)==8 and all(any(r[1:]==s for r in journal_rows) for s in samples)
idx=sorted(int(r[0]) for r in journal_rows if r[1:] in samples)
assert idx==list(range(118,126))
rows,mb,gap=zip(*[tuple(map(num,r)) for r in samples])
fit=linear_regression(mb,gap)
print('Chunks',idx,'least squares',fit,'max absolute residual seconds',round(max(abs(y-fit.intercept-x*fit.slope) for x,y in zip(mb,gap)),4))
assert '2476 the last partitioned' in journal and 'chunk 2477 at' in journal
assert '326, 305, 316, 314, 307, 1,096 and 330 s' in old and '326, 305, 316, 314, 307, 1,096 and 330 s' in journal
print('11.9 GB from resume 23:35 to 09:10',round(11.9*60/575,4),'GB/h. Seven inter-group gaps sum',sum([326,305,316,314,307,1096,330]),'s')
workers=[s for s in source if len(s)==7 and s[0].isdigit()]
assert len(workers)==7
for s in workers:
    assert any([v.replace('x','×') for v in r]==s for r in journal_rows)
    count,wall,h,rate,speedup,cpu,rss=map(num,s)
    assert abs(43200/h-wall)<.51
    assert abs(speedup-h/778)<.0051
    assert round(rate*12/h)==31
    print('workers',int(count),'s from printed rate',round(43200/h,2),'MB implied',round(rate*12/h,2),'relative rate',round(h/778,4))
print('Run-rate example in journal: 4.4 + 4.6 × 1.5 =',4.4+4.6*1.5,'seconds, implied rate',round(3600/(4.4+4.6*1.5),2))
name='2026-12-28-group-merger-on-ci'
def data(base):
    return [json.loads(l) for l in (J/name/(base+'.jsonl')).read_text().splitlines()]
records=data('ci-rounds')
ci={d['round']:d['figures'] for d in records}
assert set(ci)=={str(i)+a for i in (1,2,3) for a in ('f','r')}
assert all(d['parity_ok'] is True for d in records)
assert len(set(d['cpu'] for d in records))==3
# Cross-check the stored components, with allowance for rounding.
for job in ci.values():
    for d in job.values():
        assert abs(d['split_wall_total']+d['wall']+d['finalise_wall']-d['measured_wall'])<=.01001
        assert abs(d['split_eta']+d['pipeline_eta']+d['finalise_eta']-d['eta'])<=1
        assert d['release_pipeline_hidden_modelled']==1
        assert d['release_download_modelled']==d['release_split_end_modelled']==d['release_compute_end_modelled']==7137
        # The record omits the standalone local compute value. Rebuild it from
        # the stage estimates with the quick workload's four workers.
        cores=d['pipeline_workers']
        assert cores==4
        load=min(cores,d['cpu_total']/d['wall'])*d['pipeline_eta']
        work=cores*d['split_eta']
        x=min(cores,d['split_cpu_total']/d['split_wall_total'])
        rate=min(x,max(x*1024/1134,cores*work/(work+load)))
        compute=max(work/rate,(work+load)/cores)
        assert abs(compute+d['finalise_eta']+d['refs_eta']-d['release_local_wall_modelled'])<=1
        assert d['release_finalise_start_link_7_modelled']==12272
        for rate in [7,30,60,120]:
            start=d[f'release_finalise_start_link_{rate}_modelled']
            if rate!=7:assert start==7137
            assert abs(start+d[f'release_finalise_link_{rate}_modelled']-d[f'release_wall_link_{rate}_modelled'])<=1
        # Independently reconstruct 60 pushes in order of readiness, prioritising
        # a waiting main group after the split. All CPU is hidden in these runs.
        for rate in [7,30,60,120]:
            dt=d['upload_eta_modelled']*7/rate/60
            jobs=[(i*release.RELEASE_DUMP_BYTES/release.RELEASE_DOWNLOAD_RATE/60, i%2==0) for i in range(1,61)]
            t=0
            while jobs:
                t=max(t,min(x for x,_ in jobs))
                ready=[pair for pair in jobs if pair[0]<=t]
                job=min(ready,key=lambda p:(p[1] if t>=release.RELEASE_DUMP_BYTES/release.RELEASE_DOWNLOAD_RATE else False,p[0]))
                jobs.remove(job)
                t+=dt
                if not job[1]:main_end=t
            assert abs(round(t)-d[f'release_uploads_end_link_{rate}_modelled'])<=1
            assert abs(round(max(main_end,7137))-d[f'release_finalise_start_link_{rate}_modelled'])<=1
print('CI six halves on three CPU models. Stored parity all true. Twelve sums, local walls and 48 modelled upload schedules checked.')
def for_combine(j,x):
    return dict(round=int(j[0]),order={'f':'forward','r':'reverse'}[j[-1]],names=['before','after'],figures=x,cpus=[j],parity_ok=True,parity={},before_cached=False)
pairs=combine.paired([for_combine(j,x) for j,x in ci.items()])
assert len(pairs)==3
print('means of before and after, three geometric paired ratios, mean change %, Student 95% half-width (points)')
summary={}
for k in ('overlap_wall','overlap_link_7_wall','measured_wall','finalise_link_7_wall','close_cpu','worker_peak_mb','split_eta','pipeline_eta','finalise_eta','eta','release_local_wall_modelled',*[f'release_wall_link_{n}_modelled' for n in [7,30,60,120]],'split_wall_total','split_cpu_total'):
    a,b=[mean(x[m][k] for x in ci.values()) for m in ('before','after')]
    def ratio(j):return ci[j]['after'][k]/ci[j]['before'][k]
    rs=[sqrt(ratio(str(i)+'f')*ratio(str(i)+'r')) for i in (1,2,3)]
    pct=(mean(rs)-1)*100
    hw=4.30*stdev(rs)/sqrt(3)*100
    assert all(isclose(x,y) for x,y in zip(rs,combine.ratios_of(pairs,k),strict=True))
    assert isclose(hw,combine.interval(rs)*100)
    summary[k]=(a,b,pct,hw)
    print(k,*(round(x,5) for x in (a,b,*rs,pct,hw)))
assert round(summary['pipeline_eta'][2],1)==-20.4 and round(summary['pipeline_eta'][3],1)==6.7
assert round(summary['measured_wall'][2],1)==-49.1 and round(summary['measured_wall'][3],1)==3.4
assert all(abs(pct)<hw for k,(a,b,pct,hw) in summary.items() if k.startswith('release_wall_link_'))
assert [ci[j]['after']['worker_peak_mb']-ci[j]['before']['worker_peak_mb'] for j in sorted(ci)]==[1,0,1,0,0,1]
print('Unpaired ratio of the two means for measured wall (differs from paired)',round((summary['measured_wall'][1]/summary['measured_wall'][0]-1)*100,4))
local=data('buckets-4cpu')
assert len(local)==12 and all(d['dirty'] for d in local)
assert len({d['published_digest'] for d in local})==1
assert all(d['parity_ok'] is None for d in local)
print('Local two dirty arms, equal published_digest in all 12; parity_ok null. Means, geometric mean ratio, 95% log interval (t5=2.571)')
def vals(arm,k):
    rows=sorted((x for x in local if x['arm']==arm),key=lambda d:d['round'])
    assert [r['round'] for r in rows]==list(range(6))
    return [r[k] if k in r else r['stages'][k]['wall_s'] for r in rows]
for k in ('wall_s','cpu_s','run_main','finalise','split','peak_rss_all_mb'):
    a,b=vals('master',k),vals('candidate',k)
    logs=[log(y/x) for x,y in zip(a,b)]
    c=mean(logs)
    h=2.571*stdev(logs)/sqrt(6)
    print(k,*(round(x,6) for x in (mean(a),mean(b),exp(c),exp(c-h),exp(c+h))))
    if k=='split':assert c>h
    if k=='wall_s':assert c<-h
# Check the proposed typography and numbers, including the scale of the drawing.
new=(D/'drafts/docs/guide/performance.md').read_text()
display=table(new)
for row in samples+workers+totals:assert row in display
plotted=[r for r in display if len(r)==4 and '±' in r[3]]
keys=['measured_wall','close_cpu','overlap_wall','finalise_link_7_wall','pipeline_eta','eta','release_local_wall_modelled','release_wall_link_7_modelled']
def timefmt(s):
    return sum(float(x)*{'h':3600,'min':60,'s':1}[u] for x,u in re.findall(r'([\d.]+) (h|min|s)',s))
for r,k in zip(plotted,keys,strict=True):
    a,b,pct,hw=summary[k]
    tol=.5001 if 'h' in r[1] else .0051
    assert abs(timefmt(r[1])-a)<=tol and abs(timefmt(r[2])-b)<=tol
    for val,v in zip(r[-1].replace('−','-').split(' ± '),[pct,hw]):
        assert abs(float(val[:-1])-v)<=.5001*10**-len(val.split('.')[1][:-1])
drawing=new.split(chr(96)*3+'text\n')[1].splitlines()[2:5]
for row,targets in zip(drawing,[[0,7137],[7137/60,12272,17481],[12272,36477]]):
    marks=[i for i,c in enumerate(row) if c in '├┤┬└']
    assert marks==[round(t/450) for t in targets],(row,marks,targets)
print('Draft: historical cells retained, eight reconstructed before/after pairs, 16 confidence figures and seven scale positions match')
