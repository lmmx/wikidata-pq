"""Rebuild the fit from saved CPU and process records. The store check
imports no code from the measured package. The second half exercises
specific boundaries of the implementation with synthetic figures.
"""
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import collections,itertools,sys,os,json
from inventory import ROOT
N=121_815_642/33_220

def old_fit(row):
    key='claims'
    all_cost=[]
    own_cost=[]
    own_start=0
    people=0
    peaks=[]
    for suffix in ('','_x3'):
        t=row['timeline']['finalise'+suffix]
        a=t['processes']
        def cost(p):
            seen=sum(k['exits_seen'] for k in p)
            n=sum(k['workers'] for k in p)
            return sum(k['overhead_cpu'] for k in p)*n/seen
        claims=[val for k,val in a.items() if k.endswith(' '+key)]
        all_cost.append(cost(a.values()))
        own_cost.append(cost(claims))
        count=sum(x['workers'] for x in claims)
        own_start+=sum(x['startup_cpu'] for x in claims)
        assert row['claims_workers'+suffix]==count
        people+=count
        hwm=a['_sort_bucket claims']['hwm_mb']
        assert row['bucket_worker_rss_mb'+suffix]==hwm
        peaks.append(hwm)
    avg=sum(own_cost)/people
    assert abs(row['claims_worker_cpu']-avg)<=.000500001
    assert abs(row['claims_worker_startup_cpu']-own_start/people)<=.000500001
    weight=4
    starts=783+493+6*weight
    assert row['release_claims_workers']==starts
    workers=avg*starts/weight
    assert round(workers)==row['release_claims_workers_eta']
    prev=row['finalise_wall']
    # Eliminate the exact sample byte denominator algebraically. The difference
    # between three and one copies represents two additional sample inputs.
    cpu=row['finalise_x3_cpu']-row['finalise_cpu']
    assert round(prev+max(cpu,0)*(N-1)/(2*weight))==row['finalise_eta_8']
    variable=max(cpu-(all_cost[1]-all_cost[0]),0)/(2*weight)
    fixed=prev-variable-own_cost[0]/weight
    assert round(fixed+variable*N+workers)==row['finalise_eta_9']
    # In each file term the first sample has half as many files as the increment.
    # The differential in the output is rounded to milliseconds, and the fixed
    # and fitted durations are rounded to hundredths before and after adjustment.
    each=(row['finalise_file_stages_cpu']-row['finalise_file_hashed_cpu'])/2
    margin=.01000001+.0005*(1-1/weight)
    assert abs(fixed+each/weight-each-row['finalise_fixed'])<=margin
    prediction=fixed+3*variable+own_cost[1]/weight+2*(each-each/weight)
    assert abs(prediction-row['finalise_x3_wall_fit'])<=margin+.0005
    actual=row['finalise_x3_wall']
    assert actual>0
    raw=row['claims_bytes_scale']
    # The ratio stored at one decimal uses unrounded estimated bytes.
    # Refs instead uses the rounded (whole decimal MB) release size.
    projected=44.7e9+49.5e9*row['pipeline_claims_bytes_scholar']/row['pipeline_claims_files_scholar']
    ratio=row['release_claims_mb']*1e6/projected
    refs=max(row['refs_x3_cpu']-row['refs_cpu'],0)/(2*weight)
    base=max(0,row['refs_wall']-refs)
    assert abs(base-row['refs_fixed'])<=.00500001
    assert abs(row['refs_eta']-base-refs*raw*ratio)<=.5000001+.05*refs*ratio
    a,b=row['sort_bucket_rows_max'],row['sort_bucket_rows_max_x3']
    assert (b,row['sort_bucket_rows_x3'],row['release_bucket_rows'])==(882834,881334,1171406)
    x=780_000_000*b/(667*row['sort_bucket_rows_x3'])
    assert round(x)==row['release_bucket_rows']
    p,q=peaks
    # Use the line through the two points in barycentric form.
    val=((b-x)*p+(x-a)*q)/(b-a) if 5*a<=4*b else q*x/b
    assert round(val)==row['release_bucket_worker_rss_mb']
    parent=row['timeline']['finalise_x3']['claims_bucket_sorts']['main_peak_rss_mb']
    assert round(parent+6*val)==row['release_finalise_rss_mb']
    assert row['release_pipeline_workers_cpu']==round(row['pipeline_worker_cpu']*724)
    return abs(row['finalise_x3_wall_fit']/actual-1)*100,people,row['release_tables_eta']

def archive(store):
    measures=[]
    for path in sorted((store/'runs/quick').glob('*.json')):
        jobs=json.loads(path.read_text())
        if isinstance(jobs,list) and jobs[0].get('bench')=='18.0.0':
            for j in jobs:
                for row in j['runs']:measures.append(old_fit(row))
    assert len(measures)==48
    err,n,delta=zip(*measures)
    print('Rebuilt finalise worker charges and counts, overhead-adjusted fit, refs, peak memory and pipeline worker CPU for',len(err),'arm measurements.')
    print('Claims worker records per two passes',sorted(set(n)))
    print('3× absolute fit residual by individual arm, percent, min / mean / max',*[round(x,3) for x in [min(err),fmean(err),max(err)]])
    print('Four-table adjustment, seconds, range',min(delta),max(delta))

def edges(d):
    sys.path.insert(0,str(ROOT/'bench'))
    import pipeline as p
    # Keep rows at the two points straddling the condition 5a <= 4b.
    for rows in (799,800,801,1100):
        model={'_model':{},'sort_bucket_rows_max':rows,'sort_bucket_rows_max_x3':1000,'sort_bucket_rows_x3':900}
        def memory(peak):
            return {'processes':{'_sort_bucket claims':{'workers':0,'exits_seen':0,'hwm_mb':peak}}}
        timelines={'finalise':memory(40),'finalise_x3':memory(60)}
        result=p.release_model(model,timelines)
        x=780000000*1000/(667*900)
        value=40+(x-rows)*20/(1000-rows) if rows<=800 else 60*x/1000
        assert result['release_bucket_worker_rss_mb']==round(value)
        assert 'release_finalise_rss_mb' not in result
    print('Memory projection at 799, 800, 801 and 1100 versus 1000 rows. Exact 20% of second takes line, smaller gap or reversal scales second. Missing parent omits tree.')
    f=d/'sort/buckets/claims/all'
    f.mkdir(parents=True)
    (f/'buckets.json').write_text(json.dumps(dict(rows=[3000,7000],sources=['a'])))
    group={'buckets':[0,1],'rows':[3000,6954],'direct':[0,1]}
    (f/'bucketed.jsonl').write_text(json.dumps(dict(row_groups=[group,dict(buckets=[1],rows=[46],direct=[])])))
    log=d/'events.jsonl'
    os.environ['WIKIDATA_PHASES']=str(log)
    f0=p.flushes()
    assert f0==0
    for other in (False,True):
        with log.open('a') as file:
            file.write(json.dumps({'fn':'sort_by_id._ipc_stream','table':'labels' if other else 'claims'})+'\n')
        shape=p.sort_shape(d/'sort',d/'hub',p.flushes()-f0)
        assert shape['sort_spilled_share']==.0046
        assert shape['sort_flush_rows']==(23 if other else 46)
    print('46 claims rows spilled out of 10,000. One recorded flush gives 46. One more for labels gives 23 with no change in claims.')
if __name__=='__main__':
    archive(Path(sys.argv[1]))
    with TemporaryDirectory() as tmp:edges(Path(tmp))
