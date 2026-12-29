"""Independent calculations on every v18 arm. Inputs: saved counters, not the original clocks.
The alternative event simulation below is for the shape of these records only.
"""
from store import ROOT,HERE,runs,group,score,ratio
from math import isclose,ceil,sqrt
from statistics import fmean,stdev
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(ROOT/'bench'))
import combine,overlap

BASE={'main':44_700_000_000,'scholar':49_500_000_000}
SAMPLE={'main':51_213_436,'scholar':25_252_181}
ROWS={'main':dict(entities=17000,claims=665335,labels=577282,aliases=175373,descriptions=371582,links=421933),
      'scholar':dict(entities=16220,claims=509777,labels=41378,aliases=458,descriptions=978044,links=24)}
SETS=list(BASE)
N=121_815_642
SC=N/33220
DUMP=103_488_697_311
CPU=4
def stage(r):
    assert len(r['closes'])==1 and r['closes'][0]['chunks']==[0,4]
    assert 'samples' not in r and 'chunks' not in r
    assert r['n']==r['group']==5 and r['per']==8 and r['workers']==CPU
    assert all(r['pipeline_tables'][s][k]['rows']==n for s in SETS for k,n in ROWS[s].items())
    assert r['split_parity_ok'] and r['gz_split_parity_ok'] and r['orjson_split_parity_ok']
    assert r['misfit_claims_json']==r['evolve_claims_json']==0
    assert r['bz2native_files']>0
    assert r['pipeline_claims_build_cpu']==0 and r['release_chunks_per_worker']==32
    assert r['release_pipeline_workers']==sum(4*ceil(n/(4*32)) for n in (12182,10853))
    assert r['release_claims_workers']==30+667+86+30+round(753*46383002/75432640)+6*4
    assert r['sort_buckets']==2 and r['sort_buckets_x3']==4 and r['sort_parts']==1 and r['sort_parts_x3']==4
    assert (r['sort_spilled_share'],r['sort_spilled_share_x3'])==(.0046,.131)
    assert (r['sort_flush_rows'],r['sort_flush_rows_x3'])==(5373,21988)
    assert (r['sort_sources'],r['sort_sources_x3'])==(1,3)
    assert 3*r['sort_bucket_rows']*2==r['sort_bucket_rows_x3']*4
    assert r['sort_bucket_rows']*2==sum(v['claims'] for v in ROWS.values())
    assert r['finalise_files']==r['finalise_keys']==2323
    assert r['release_files']==2323*60
    assert r['release_claims_rows_scholar']==round(BASE['scholar']*509777/SAMPLE['scholar'])
    assert r['release_claims_mb']==round((BASE['main']+BASE['scholar']*r['pipeline_claims_bytes_scholar']/SAMPLE['scholar'])/1e6)
    assert r['pipeline_claims_files_scholar']==SAMPLE['scholar']
    assert abs(r['finalise_file_ms']-(r['finalise_file_stages_cpu']-r['finalise_file_hashed_cpu'])*1000/(2*2323))<.00027
    assert abs(r['release_files_eta']-r['finalise_file_ms']*r['release_files']/1000)<.508
    delta=0
    tolerance=0.5
    for t,rows in [('labels',642354157),('descriptions',1550918676),('aliases',171954210),('links',98773816)]:
        projected=round(1.02*rows)+ROWS['scholar'][t]*46383002/16220
        assert r['release_'+t+'_rows']==round(projected)
        scale=projected/sum(v[t] for v in ROWS.values())
        assert r[t+'_rows_scale']==round(scale,1)
        delta+=r['finalise_'+t+'_bytes_cpu']*(scale-SC)/8
        tolerance+=.0005*abs(scale-SC)/8
    assert abs(r['release_tables_eta']-delta)<tolerance
    assert r['finalise_eta']==r['finalise_eta_15_1']+r['release_tables_eta']
    assert r['split_eta']==round(r['split_cpu_total']*DUMP/r['split_source_mb']/1e6/4)
    for k in ['cpu','wall']:
        for prefix in ['','gz_','orjson_']:
            assert abs(r[prefix+'split_'+k+'_total']-r[prefix+'split_'+k]-r[prefix+'route_'+k])<1e-6
        assert abs(r['compact_'+k]+r['sort_'+k]-r['finalise_'+k])<1e-6
        assert abs(r['split_'+k+'_total']+r['wall' if k=='wall' else 'cpu_total']+r['finalise_'+k]-r['measured_'+k])<1e-6
        assert abs(r['measured_'+k]+r['refs_'+k]-r['measured_'+k+'_refs'])<1e-6
    assert r['eta_refs']==r['eta']+r['refs_eta']
    assert abs(r['eta']-sum(r[k+'_eta'] for k in ('split','pipeline','finalise')))<=1
    assert abs(r['total_wall']-r['wall']-r['finalise_wall'])<1e-6

def phase(r,local=False):
    # Split and pipeline CPU budgets. While they overlap, bound the split by the
    # download's supply, the observed split concurrency and the competing CPU load.
    s=CPU*r['split_eta']
    p=min(CPU,r['cpu_total']/r['wall'])*r['pipeline_eta']
    observed=min(CPU,r['split_cpu_total']/r['split_wall_total'])
    floor=observed*1024/1134
    split_end=max(0 if local else DUMP/14.5e6,s/observed,min(s/floor,(s+p)/CPU))
    capacity=max(0,CPU*split_end-s)
    end=split_end+max(0,p-capacity)/CPU
    during=min(capacity,p)
    supply=[]
    for i in range(60):
        work=(i+1)*p/60
        t=split_end*work/during if work<=during else split_end+(work-during)/CPU
        supply.append((t,i%2))
    return split_end,end,supply

def pushes(supply,split,total):
    queue=supply.copy()
    t=main=0
    while queue:
        t=max(t,queue[0][0])
        i=next((i for i,(ready,sch) in enumerate(queue) if ready<=t and not sch),0) if t>=split else 0
        _,sch=queue.pop(i)
        t+=total/60
        if not sch:main=t
    return main,t

def weights(lb):
    count=lb['counts']
    assert lb['sample']==SAMPLE and count['groups']=={'main':2,'scholar':3}
    assert lb['shape']==dict(tables_at_once=7,committers=2,max_adds=250,max_ops=2000)
    assert lb['overheads']==dict(c0=5.,q=.2)
    main=lambda name:sum(count[name]['main'].values())
    for s in SETS:
        x=30/count['groups'][s]
        assert count['push_weights'][s][0]==x
        assert isclose(count['push_weights'][s][1],x*(71718/31+2)*2/main('group_files'))
        # Max 74 keys at 27 ops/key; the extra labels part changes neither count.
        c=sum(ceil(n/74) for n in [621,594,587,955])+ceil(618/250)+2
        f=622+594+587+955+618+86+1
        assert count['finalise_weights'][s]==[c/main('commits'),f/main('published_files')]

def budgets(lb):
    weights(lb)
    def scaled(kind):
        return {s:{t:b*BASE[s]/SAMPLE[s] for t,b in lb[kind][s].items()} for s in SETS}
    assert lb['pending']==64e9 and lb['cross_run']==32e9 and lb['early'] and not lb['kept']
    return scaled('group'),scaled('published')

def rates(lb,gr,pub,rate,split,supply,u):
    c=lb['counts']
    b=sum(sum(x.values()) for x in gr.values())
    per_set=0
    published=seconds=0
    for s in SETS:
        files={t:n*c['push_weights'][s][1] for t,n in c['group_files'][s].items()}
        times=[150+max(n/rate,files[t]*.025) for t,n in gr[s].items()]
        per_set+=max(sum(times)/len(times),max(times),150+sum(files.values())*.025,sum(gr[s].values())/rate)
        cw,fw=c['finalise_weights'][s]
        times=[5*cw*c['commits'][s][t]+max(n/rate,.025*fw*c['published_files'][s][t]) for t,n in pub[s].items()]
        seconds+=max(sum(times)/2,max(times),sum(pub[s].values())/rate)
        published+=sum(pub[s].values())
    # Work in seconds/byte instead of rate. Each step uses the previous step's
    # link-finish time. The implemented iteration count doesn't prove convergence.
    before=max(1/rate,per_set/(2*b))
    period=before
    for _ in range(20):
        occupied=u*period
        _,end=pushes(supply,split,occupied)
        tail=min(max(end-split,0),occupied)
        period=before+(per_set/b-before)*tail/occupied
    return 1/period,published/seconds

def finish(r,gr,pub,start,link,rate):
    # Discrete events in release seconds, absolute time. The gate of the other
    # set is tested before each ordinary table, against completed transfers.
    tables='claims labels descriptions aliases links entities'.split()
    order=[('main',tables),('scholar',tables+['claims_labels']),('main',['claims_labels'])]
    t=start
    ready={}
    holds={s:[] for s in SETS}
    share=r['finalise_claims_share']
    cost={k:r['finalise_eta']*w/sum(n for g in gr.values() for tab,n in g.items() if (tab=='claims')==k)
          for k,w in [(True,share),(False,1-share)]}
    last_push=link
    for i,(s,names) in enumerate(order):
        if i==1:t=max(t,last_push)
        if i==2:t=max(t,endmain)
        other='scholar' if s=='main' else 'main'
        for name in names:
            if name=='claims_labels':
                t=max(t,ready[s,'claims'],ready[s,'labels'],ready[other,'labels'])+150
            else:
                for target,limit in [(s,64e9),(other,32e9)]:
                    outstanding=0
                    for then,n in reversed(holds[target]):
                        if then<=t:break
                        outstanding+=n
                        if outstanding>limit:
                            t=then
                            break
                t+=gr[s][name]*(1/75e6+cost[name=='claims'])
            n=pub[s][name]
            link=max(t,link)+n/rate
            ready[s,name]=link
            if i==0 and name=='claims':link+=r['refs_eta']
            holds[s].append((link,n))
        if i==0:endmain=link
    return link

def schedule(r):
    # First check the source implementation against the persisted models.
    entry=overlap.release_wall(r)
    assert all(r[k]==v for k,v in entry.items())
    # Then calculate each of the eight scenarios from lower-level counters.
    split,end,jobs=phase(r)
    assert round(split)==r['release_split_end_modelled']
    assert round(end)==r['release_compute_end_modelled']
    _,local,_=phase(r,True)
    assert round(local+r['finalise_eta']+r['refs_eta'])==r['release_local_wall_modelled']
    lb=r['finalise_link_bytes']
    gr,pub=budgets(lb)
    total=sum(sum(x.values()) for x in gr.values())
    assert round(total/1e9,1)==r['release_group_gb_modelled']
    assert round(total/75e6)==r['release_finalise_download_modelled']
    assert round(sum(sum(x.values()) for x in pub.values())/1e9,1)==r['release_published_gb_modelled']
    u=r['upload_eta_modelled']*7e6
    for rate in (7,30,60,120):
        adjusted=rates(lb,gr,pub,rate*1e6,split,jobs,u)
        assert [round(v/1e6,2) for v in adjusted]==[r[f'release_{key}_rate_oh_link_{rate}_modelled'] for key in ['push','finalise']]
        for mode,(push,send) in [('',(rate*1e6,)*2),('_oh',adjusted)]:
            main,uploaded=pushes(jobs,split,u/push)
            start=max(end,main)
            done=finish(r,gr,pub,start,uploaded,send)
            for k,v in [('uploads_end',uploaded),('finalise',done-start),('wall',done)]:
                field=f'release_{k}{mode}_link_{rate}_modelled'
                assert round(v)==r[field],(field,v,r[field])
            if not mode:
                assert round(start)==r[f'release_finalise_start_link_{rate}_modelled']
    return len(entry)

def main(store):
    rows=[]
    for e,p,hs in runs(store):
        if e['bench']!='18.0.0':continue
        pairs=group(hs)
        original=combine.paired([q for h in hs for q in combine.rounds_of(h)])
        rendering=combine.render(original,3,final=True)
        for h in hs:
            for r in h['runs']:
                stage(r)
                fields=schedule(r)
                rows.append(r)
        print(e['commit'][:7],rendering.splitlines()[2])
        if e['commit'].startswith('4b0ce7d'):
            print('metric, before, after, mean round speed, sample s.d., reciprocal change %, mean ratio change %, t half-width')
            for metric in ['wall','total_wall','measured_wall','split_wall_total','finalise_wall','eta','release_local_wall_modelled','release_wall_link_7_modelled']:
                nums=score(pairs,metric)
                xs=[ratio(pair,metric) for pair in pairs]
                assert all(isclose(a,b) for a,b in zip(combine.ratios_of(original,metric),xs,strict=True))
                means=[fmean(r[metric] for h in hs for r in h['runs'] if r['arm']==a) for a in ['before','after']]
                print(metric,*[round(x,6) for x in [*means,*nums,100*(fmean(xs)-1),430*stdev(xs)/sqrt(3)]])
                if metric=='total_wall':assert f"{nums[0]:.2f}×" in rendering
    assert len(rows)==48
    print(len(rows),'stage and counter checks, each with',fields,'replayed release figures,',8*len(rows),'independently reconstructed link schedules')
    print('Rounding residual in serial ETA, seconds',dict(Counter(r['eta']-r['split_eta']-r['pipeline_eta']-r['finalise_eta'] for r in rows)))
    for k in ('misfit_claims_json','pipeline_claims_build_cpu','release_claims_rows_scholar','sort_spilled_share','sort_spilled_share_x3','sort_flush_rows','sort_flush_rows_x3','x3_compact_file_mb','x3_other_key_max_mb','release_claims_workers','claims_workers','claims_workers_x3','release_files','finalise_claims_share','finalise_file_ms','release_files_eta','claims_labels_rows','bz2native_files','release_finalise_rss_mb'):
        v=[r[k] for r in rows]
        print(k,min(v),max(v))

if __name__=='__main__':main(Path(sys.argv[1]))
