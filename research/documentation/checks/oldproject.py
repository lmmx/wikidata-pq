"""Project older observations at another version's weights without changing the observations.
Uses the reduced, sometimes already rounded, values. Deviations are reported in seconds.
"""
from collections import defaultdict
from math import sqrt
from oldmath import rows, avg, mean, interval, report, fmt, claims_weight, SC, BASE, r2

def file_cost(r):
    # 15.1 removes excess entity-scaled CPU for the other tables' per-file stages.
    ob=sum(v for k,v in r.items() if k.startswith('extra_file_') and k!='extra_file_claims')
    claims=r['pipeline_claims_bytes_main']+r['pipeline_claims_bytes_scholar']
    hashed=max(r['extra_hash_claims'],0)*2*(r['finalise_source_mb']*1e6/claims-1)
    add=max(ob-hashed,0)
    cpu=add/(2*2323)
    return cpu, (1-SC)*add/8+cpu*2323*59,add*.75
def files():
    a=list(rows(13409,'after'))
    print('15.1 from #145 after jobs. Use rounded source MB.')
    for k in ('finalise_eta','eta'):
        report(k,a,lambda r:r[k],lambda r:r[k]+file_cost(r)[1])
    ms=[file_cost(r)[0]*1e3 for r in rows(13409)]
    print('ms/file, all runs mean, min, max',r2(mean(ms)),r2(min(ms)),r2(max(ms)))
    for adj in (False,True):
        errs=[abs((r['finalise_x3_wall_fit']+(file_cost(r)[2] if adj else 0))/r['finalise_x3_wall']-1)*100 for r in a]
        print('fit revised' if adj else 'fit original','after arm error %, max/mean',r2(max(errs)),r2(mean(errs)))
        errors=[]
        for arm in ['after','before']:
            for i in range(1,4):
                halves=[r for r in rows(13409,arm) if r['round']==i]
                errors.append(abs(mean(r['finalise_x3_wall_fit']+adj*file_cost(r)[2] for r in halves)/avg(halves,'finalise_x3_wall')-1)*100)
        print('over round means, max %',r2(max(errors)))
    print('validation vs #152: max absolute error (ms/file)',round(max(abs(file_cost(r)[0]*1e3-r['finalise_file_ms']) for r in rows(11915)),4))
    assert all(abs(file_cost(r)[0]*1e3-r['finalise_file_ms'])<.001 for r in rows(11915))
def tables_delta(r):
    deltas=[]
    for t,base in [('labels',642354157),('descriptions',1550918676),('aliases',171954210),('links',98773816)]:
        rows=round(base*1.02)+r['scholar_'+t]*46383002/r['scholar_entities']
        factor=rows/(r['scholar_'+t]+r['main_'+t])
        cpu=max(0,r['extra_'+t]-r['extra_file_'+t])/8
        deltas.append((t,round(rows),round(factor,2),cpu*SC,cpu*factor))
    return deltas
def adjust(r):
    c=sum(r['pipeline_claims_cpu_'+s]*(SC-r['claims_rows_scale_'+s]) for s in ('main','scholar'))
    return c*r['wall']/r['cpu_total']
def tables():
    print('15.2 from #152 after jobs')
    a=list(rows(11915,'after'))
    changes=[tables_delta(r) for r in a]
    for col in zip(*changes):
        print(*col[0][:3],'seconds',*[r2(mean(row[i] for row in col)) for i in [3,4]])
    def delta(r):return sum(x[-1]-x[-2] for x in tables_delta(r))
    report('finalise_eta',a,lambda r:r['finalise_eta'],lambda r:r['finalise_eta']+delta(r))
    assert round(mean(delta(r) for r in a))==-1194
    print('placements moved to entity scale seconds (all, after)',*[r2(mean(adjust(r) for r in rows(11915,arm))) for arm in [None,'after']])
    for with_placement in (False,True):
        for k in ('eta','eta_refs'):
            report(k+(' with placement' if with_placement else ' without placement'),a,
                   lambda r:r[k],lambda r:r[k]+delta(r)+(adjust(r) if with_placement else 0))
    print('max x3 fit discrepancy %',r2(max(abs(r['finalise_x3_wall_fit']/r['finalise_x3_wall']-1)*100 for r in a)))

def corrected(r):
    # From 17.0 to 17.1 the scholarly file bytes replace the post-split bytes.
    # The sample charges no CPU for a claims build in this pipeline.
    before=447e8+495e8*r['pipeline_claims_bytes_scholar']/r['pipeline_claims_source_scholar']
    after=447e8+495e8*r['pipeline_claims_bytes_scholar']/BASE
    sample=sum(r['pipeline_claims_bytes_'+s] for s in ('main','scholar'))
    d=claims_weight(r)*r['finalise_claims_share']*(after-before)/sample/4
    refs=max(r['refs_x3_cpu']-r['refs_cpu'],0)/8
    v=round(max(0,r['refs_wall']-refs)+refs*after/sample)
    fin=round(r['finalise_eta']+d)
    return dict(r,finalise_eta=fin,eta=r['eta']+fin-r['finalise_eta'],refs_eta=v,eta_refs=r['eta']+fin-r['finalise_eta']+v)
def schedule(r,fixed):
    # Treat the push link as a queue with 60 equal service times.
    down=103488697311/14.5e6
    split=r['split_eta']
    supply=min(4,r['split_cpu_total']/r['split_wall_total'])
    pip=min(4,r['cpu_total']/r['wall'])
    work=r['pipeline_eta']*pip
    if fixed:
        end=max(down,split*4/supply,min(split*4/supply*1134/1024,split+work/4))
        capacity=max(0,(end-split)*4)
        free=4
    else:
        end=max(split,down)
        capacity=min(end*pip,4*end-supply*split)
        free=pip
    during=min(work,capacity) if 'overlap_wall' in r else 0
    compute=end+(work-during)/free
    t=0
    cost=r['upload_eta_modelled']/60
    for i in range(1,61):
        need=work*i/60
        at=end*need/during if need<=during else end+(need-during)/free
        t=max(at,t)+cost
    fields=dict(download=down,split_end=end,compute_end=compute,uploads_end=t,upload_backlog=t-compute-cost,
                wall=max(compute,t)+r['finalise_eta']+r['refs_eta'])
    if 'overlap_wall' in r:fields['compute_ratio']=(split+r['pipeline_eta'])*r['overlap_wall']/r['overlap_seq_wall']
    return dict(r,hidden=during/work,**{'release_'+k+'_modelled':round(v) for k,v in fields.items()})
def paired(a,k):
    vals=defaultdict(dict)
    for r in a:vals[r['round'],r['order']][r['arm']]=r[k]
    p=defaultdict(list)
    for (rnd,_),v in vals.items():p[rnd].append(v['after']/v['before'])
    ar=[100*(mean(v)-1) for v in p.values()]
    geo=[100*((sqrt(x*y) if x*y>0 else (x+y)/2)-1) for x,y in p.values()]
    return [r2(x) for x in (mean(ar),mean(geo),interval(geo,4.30))]
def wall():
    a=list(rows(18967))
    print('17.1 from #159, new weights reconstructed from rounded fields')
    projected=[schedule(corrected(r),False) for r in a]
    for arm in ('before','after'):
        b=[r for r in a if r['arm']==arm]
        p=[r for r in projected if r['arm']==arm]
        for k in ('eta','finalise_eta','eta_refs'):
            print(arm,k,fmt(avg(b,k)),fmt(avg(p,k)))
        print('share during',round(avg(p,'hidden'),4))
        for k in ('download','split_end','compute_end','compute_ratio','uploads_end','upload_backlog','wall'):
            col='release_'+k+'_modelled'
            if col in p[0]:print(arm,k,fmt(avg(p,col)))
        print('wall minus eta_refs',fmt(avg(p,'release_wall_modelled')-avg(p,'eta_refs')),
              'width',fmt(interval([r['release_wall_modelled']-r['eta_refs'] for r in p],2.57)))
    assert abs(avg(projected[0:12],'release_wall_modelled')-mean([10*3600+54*60+19,7*3600+42*60+16]))<2
    for k in ('release_wall_modelled','partition_cpu','refs_eta','refs_peak_rss_mb_x3','finalise_cpu','split_cpu_total','device_written_mb'):
        print(k,'arithmetic, geometric, halfwidth',paired(projected,k))
    print('17.2 from #163 before/after. Validate against all recorded #163 (old) and #168 (old, new) schedules.')
    for n in (25557,78464):
        a=list(rows(n))
        for fixed in (False,True):
            p=[schedule(r,fixed) for r in a]
            suffix='_17_1' if n==78464 and not fixed else ''
            for k in ('split_end','compute_end','uploads_end','wall'):
                name='release_'+k+'_modelled'
                if n!=25557 or not fixed:
                    assert all(r[name+suffix]==q[name] for r,q in zip(a,p)),(n,name,fixed,[(r[name+suffix],q[name]) for r,q in zip(a,p)][:3])
                if n==25557:print('new' if fixed else 'old',k,*[fmt(avg([r for r in p if r['arm']==s],name)) for s in ('before','after')])
    b=list(rows(78464))
    print('#168 no-link finalise, numerator, ratio of means, mean ratio',r2(avg(b,'finalise_link_0_wall')),
          r2(avg(b,'finalise_eta')+avg(b,'refs_eta')+300),r2((avg(b,'finalise_eta')+avg(b,'refs_eta')+300)/avg(b,'finalise_link_0_wall')),
          r2(mean((r['finalise_eta']+r['refs_eta']+300)/r['finalise_link_0_wall'] for r in b)))
if __name__=='__main__':
    files()
    tables()
    wall()
