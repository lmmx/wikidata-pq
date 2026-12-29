"""Arithmetic checks on expiring historical Actions data. No harness imports.
Run oldarch.py to redo the reduction from the archives. The retained table suffices
for these arithmetic checks. A run pair on one runner is not two independent machines.
"""
from pathlib import Path
from collections import defaultdict
from statistics import fmean as mean, stdev
from math import sqrt
import csv
EV=Path(__file__).resolve().parents[1]/'evidence'
SC=121815642/33220
MAIN,SCH=665335,509777
P,Q=46658623,26408738  # bytes as measured on the #128 sample
BASE=25252181
ROWS=49500000000*SCH/BASE
def rows(n,side=None):
    with (EV/'era-inputs.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if int(r['run'][-5:])==n and (not side or r['arm']==side):
                yield {k:(v if k in ('cpu','arm','order','bench','tier','sha') else float(v)) for k,v in r.items() if v}

def fmt(x):
    s=int(round(x))
    return ('-' if s<0 else '')+f'{abs(s)//3600}h{abs(s)//60%60:02}m{abs(s)%60:02}s'
def avg(rr,key):
    return mean(r[key] for r in rr)
def r2(v):return round(v,2)
def interval(values,mul=2.26):
    return mul*stdev(values)/sqrt(len(values))
def pairmean(values):
    assert len(values)%2==0
    return [mean(values[i:i+2]) for i in range(0,len(values),2)]
def report(key,rr,f,g):
    # Change is a mean of within-arm ratios. Expose both interval conventions.
    a=[f(r) for r in rr]
    b=[g(r) for r in rr]
    d=[y-x for x,y in zip(a,b)]
    p=[100*(y/x-1) for x,y in zip(a,b)]
    print(key,'means',fmt(mean(a)),fmt(mean(b)),'difference',fmt(mean(d)),'change',round(mean(p),3),'%')
    if len(a)==12:
        assert all(r['id']==s['id'] for r,s in zip(rr[::2],rr[1::2]))
        print('  widths seconds/points, 12 values t=2.26',*[r2(interval(x)) for x in (a,b,d,p)],
              '6 job means t=2.57',*[r2(interval(pairmean(x),2.57)) for x in (a,b,d,p)])
    else:print('  widths seconds/points t=2.57',*[r2(interval(x,2.57)) for x in (a,b,d,p)])
    return mean(p)
def stored(n,metric,prev):
    return report(f'{n} {metric}',list(rows(n)),lambda r:r[metric+'_'+prev],lambda r:r[metric])
def extrema(n,*keys):
    return [min(r[k] for r in rows(n) for k in keys), max(r[k] for r in rows(n) for k in keys)]

def memory():
    print('8–9 memory in MB, one and triple pass')
    for n in (19639,30334,52042):
        print(n,'trees',extrema(n,'finalise_peak_rss_mb','finalise_peak_rss_mb_x3'),
              'largest workers',extrema(n,'finalise_worker_peak_mb','finalise_worker_peak_mb_x3'))
        if n==19639:
            assert not any(r['ok'] for r in rows(n))
            assert extrema(n,'finalise_peak_rss_mb','finalise_peak_rss_mb_x3')==[14320,15356]
            continue
        for r in rows(n):
            x1,x3=r['sort_bucket_rows_max'],r['sort_bucket_rows_max_x3']
            y1,y3=r['bucket_worker_rss_mb'],r['bucket_worker_rss_mb_x3']
            aim=780000000/667*x3/r['sort_bucket_rows_x3']
            y=y3*aim/x3 if n==52042 else y1+(y3-y1)*(aim-x1)/(x3-x1)
            assert round(aim)==r['release_bucket_rows']==(1178246 if n==52042 else 1169789)
            assert round(y)==r['release_bucket_worker_rss_mb']
            assert round(6*y+r['parent_rss'])==r['release_finalise_rss_mb']
            assert r['release_claims_workers']==783+493+6*r['workers']
        print(n,'target',round(aim),'modelled worker and tree',extrema(n,'release_bucket_worker_rss_mb'),extrema(n,'release_finalise_rss_mb'))
    assert round(stored(30334,'finalise_eta','8'),1)==-11.2
    rr=list(rows(30334))
    print('9.0 interval matched numerically on the four ETA quantities by 2.57 times SD/√12:',
          *[r2(interval(y,2.57)) for y in ([r['finalise_eta_8'] for r in rr],[r['finalise_eta'] for r in rr],
             [r['finalise_eta']-r['finalise_eta_8'] for r in rr],[100*(r['finalise_eta']/r['finalise_eta_8']-1) for r in rr])])
    for k in ('finalise_cpu_per_mb_8','finalise_cpu_per_mb','release_claims_workers_eta','claims_worker_cpu',
              'finalise_x3_wall','finalise_x3_wall_fit','finalise_cpu','w','out','bucket_worker_rss_mb','bucket_worker_rss_mb_x3',
              'release_bucket_worker_rss_mb','release_finalise_rss_mb','idle','idle_x3'):
        print(k,'mean',round(avg(rr,k),4))
    for cpu in ('9V45','7763'):
        d=[(r['finalise_eta']-r['finalise_eta_8'])/60 for r in rr if r['cpu']==cpu]
        print(cpu,'change in minutes',r2(min(d)),r2(max(d)))
    d=[(r['finalise_eta']-r['finalise_eta_8'])/60 for r in rows(52042)]
    print('full change in minutes',r2(min(d)),r2(max(d)))
def claims_weight(r):
    return ((r['finalise_x3_cpu']-r['out_x3'])-(r['finalise_cpu']-r['out']))/2
def recalibrate(r,main=780e6,sch=ROWS,bytes_s=49500000000*Q/BASE,by_counts=False,by_volume=False):
    scale1,scale2=((44700000000/P,bytes_s/Q) if by_volume else (main/MAIN,sch/SCH))
    ratio=(main+sch)/(MAIN+SCH) if by_counts else (44700000000+bytes_s)/(P+Q)
    f=r['extra_claims']/sum(v for k,v in r.items() if k.startswith('extra_') and not k.startswith(('extra_file_','extra_hash_')))
    # Work that doesn't build claims keeps its existing factor.
    cpu=(r['cpu_total']-r['raw_main']-r['raw_scholar'])*SC+r['raw_main']*scale1+r['raw_scholar']*scale2
    p=r['wall']*cpu/r['cpu_total']
    adjustment=claims_weight(r)*f*(ratio-SC)/4
    return (p,r.get('finalise_eta_9',r['finalise_eta'])+adjustment,p+adjustment+r.get('eta_9',r['eta'])-r.get('pipeline_eta_9',r['pipeline_eta']))
def claims():
    print('10 direct comparison on #128 and reconstructed from #119 (rounded seconds, source weights borrowed from #128)')
    for k in ['pipeline_eta','finalise_eta','eta']:
        stored(37787,k,'9')
    a=list(rows(37787))
    for r in a:
        assert (r['pipeline_claims_rows_main'],r['pipeline_claims_rows_scholar'])==(MAIN,SCH)
        assert (r['pipeline_claims_bytes_main'],r['pipeline_claims_bytes_scholar'])==(P,Q)
        assert abs(r['pipeline_claims_cpu_main']-r['raw_main'])<=.00051
        assert abs(r['pipeline_claims_cpu_scholar']-r['raw_scholar'])<=.00051
    print('max discrepancy vs saved #128 seconds after reconstruction',*[r2(max(abs(recalibrate(r)[i]-r[k]) for r in a)) for i,k in enumerate(['pipeline_eta','finalise_eta','eta'])])
    assert all(max(abs(recalibrate(r)[i]-r[k]) for r in a)<30 for i,k in enumerate(['pipeline_eta','finalise_eta','eta']))
    b=list(rows(81756))
    for k in ('cpu_total','staged','in_claims','normalise_in_schema','normalise_in_schema_claims','write_table','write_table_claims',
              'partition_parquet','merge_group','extra_claims','extra_labels','extra_descriptions','extra_aliases','extra_links','extra_entities'):
        print(k,round(avg(b,k),3))
    for i,k in enumerate(('pipeline_eta','finalise_eta','eta')):
        report('offline '+k,b,lambda r:r[k],lambda r:recalibrate(r)[i])
    for label,params in [('as fitted',{}),('main 774M',dict(main=774e6)),('main 792M',dict(main=792e6)),
                          ('scholar 886M',dict(sch=886e6)),('scholar 1012M',dict(sch=1012e6)),
                          ('48.4GB',dict(bytes_s=484e8)),('finalise by rows',dict(by_counts=True)),('pipeline by bytes',dict(by_volume=True))]:
        p=[round(100*(mean(recalibrate(r,**params)[i]/r[k] for r in b)-1),2) for i,k in enumerate(('pipeline_eta','finalise_eta','eta'))]
        assert -36<p[2]<-33
        print(label,*p)
def starts():
    print('11 sample and models on the same runs')
    for k in ('pipeline_eta','split_eta','eta'):
        stored(39011,k,'10')
    stored(99475,'pipeline_eta','10')
    p=report('offline starts, #128',list(rows(37787)),lambda r:r['pipeline_eta'],
             lambda r:r['pipeline_eta']-r['wall']/r['cpu_total']*(SC*4-2884)*r['measured_start'])
    assert round(p,1)==-14.3
    a=list(rows(39011))
    for k in ('measured_wall','measured_cpu','split_cpu_total','cpu_total','finalise_cpu','pipeline_worker_cpu','pipeline_workers_cpu_scaled_10','release_pipeline_workers_cpu'):
        print(k,'mean',round(avg(a,k),3),'width 2.26',round(interval([r[k] for r in a]),3))
    for k in ('split_source_mb','split_cpu_total','split_wall_total'):
        x=[100*(r[k]/r['orjson_'+k]-1) for r in a]
        print(k,'current vs orjson',r2(avg(a,k)),r2(avg(a,'orjson_'+k)),'change %',r2(mean(x)),r2(interval(x)))
    assert all(r['release_pipeline_workers']==2884 and r['pipeline_workers']==4 for r in a)
    assert all(abs(r['measured_wall']-(r['wall']+r['split_wall_total']+r['finalise_wall']))<.011 for r in a)
if __name__=='__main__':
    memory()
    claims()
    starts()
