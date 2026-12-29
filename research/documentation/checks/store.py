"""Rebuild all 136 records from saved counters, independently of record and combine.
Supply a local, unmodified checkout/export of STORE. Never writes there.
"""
from collections import defaultdict,Counter
from hashlib import sha1
from math import sqrt,isclose
from pathlib import Path
from statistics import fmean,stdev
from tempfile import TemporaryDirectory
import csv,json,sys,shutil,subprocess

STORE='f971eace9367b8917690d111225435b4c65ddea3'
MANIFEST='ae83fc382e62853fb9f09bbef18cac6016d4dfd5988b3da389ed54f22d24ca57'
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]

# Two full-tier heads outside the local ancestry. First parents read directly at
# https://api.github.com/repos/lmmx/wikidata-pq/git/commits/<head>.
OFF_BRANCH={
    'a90c9de7abc2dadcf99b486a9d5c15ab1f89357a':'42795d8d1de8fc02be9b11b97c7dddb9854e4fd4',
    '3861ad323a0fe876b4f21ef4b25211b7202cca20':'4e58c1594bfa3138f0f81f1763eb7cb2dfd045c9',
}
def blob(p):
    body=p.read_bytes()
    return sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()

def runs(store):
    assert blob(store/'records.jsonl')=='66f36b49088c56f2fa21684979ea69397a9e3d02'
    for l in (store/'records.jsonl').read_text().splitlines():
        e=json.loads(l)
        p=store/'runs'/e['tier']/(e['commit']+'.json')
        raw=json.loads(p.read_text())
        yield e,p,raw if isinstance(raw,list) else [raw]

def group(halves):
    if halves[0].get('order') is None:
        return [[h] for h in halves]
    pairs=defaultdict(dict)
    for h in halves:
        pairs[h['round']][h['order']]=h
    result=[[p['forward'],p['reverse']] for _,p in sorted(pairs.items())]
    assert 2*len(result)==len(halves)
    return result

def value(h,arm,k):
    return next(r[k] for r in h['runs'] if r['arm']==arm)

def mean(hs,arm,k):
    return fmean(value(h,arm,k) for h in hs)

def ratio(pair,k='wall',mode='geometric'):
    if mode=='arms':
        return mean(pair,'after',k)/mean(pair,'before',k)
    values=[value(h,'after',k)/value(h,'before',k) for h in pair]
    if mode=='arithmetic' or len(pair)==1 or min(values)<=0:
        return fmean(values)
    return sqrt(values[0]*values[1])

def score(pairs,k='wall',mode='geometric'):
    speeds=[1/ratio(p,k,mode) for p in pairs]
    return (fmean(speeds),stdev(speeds) if len(speeds)>1 else None,100*(1/fmean(speeds)-1))

def duration(hs):
    jobs=[]
    for h in hs:
        d=h.get('durations',{})
        if d.get('setup_s') is None:continue
        parts=[(k,v) for a in d['arms'].values() for k,v in a.items()]
        jobs.append((d['setup_s'],sum(v for k,v in parts if k=='core')+d['parity_s'],
                     sum(v for k,v in parts if k!='core')))
    if not jobs:return
    setup,timed,supp=[round(fmean(a),1) for a in zip(*jobs)]
    return dict(setup_s=setup,timed_s=timed,supplementary_s=supp,total_s=round(setup+timed+supp,1),
                jobs=len(jobs),slowest_job_s=round(max(sum(j) for j in jobs),1))

def compare(store):
    methods,sizes,cpus,tiers=Counter(),Counter(),Counter(),Counter()
    halves,not_ratio,hardware,durations,nonparent=0,0,0,0,0
    checks=Counter()
    verified={}
    for p in [store/'records.jsonl',store/'RECORDS.md']:
        verified[str(p.relative_to(store))]=[blob(p)]+['—']*8
    for e,p,hs in runs(store):
        id=e['commit']
        v=tuple(map(int,e['bench'].split('.')))
        pairs=group(hs)
        assert len(pairs)==e['rounds']
        assert all(len(h['runs'])==2 and {r['arm'] for r in h['runs']}=={'before','after'} for h in hs)
        assert all(h['data_sha256sums']==MANIFEST and not h.get('before_cached') for h in hs)
        assert all(h['arms']['before']['sha']==e['previous'] and h['arms']['after']['sha']==id for h in hs),id
        if v>=(2,0,0):
            assert all(h['runs'][0]['arm']==('after' if h['order']=='reverse' else 'before') for h in hs),id
        assert all(h['workload']|{'tier':h['workload'].get('tier','quick')}==e['workload'] for h in hs),id
        assert e['parity_ok']==all(h['parity_ok'] for h in hs)
        assert e['packages']==hs[0]['arms']['after']['packages'],id
        assert [pr[0]['machine']['cpu'] for pr in pairs]==e.get('cpus',[e.get('cpu')]),id
        hardware+=any(pr[0]['machine']['cpu']!=pr[-1]['machine']['cpu'] for pr in pairs)
        cpus.update(h['machine']['cpu'] for h in hs)
        for h in hs:
            for k,val in h.items():
                if k.endswith('parity_ok') and val is not None:
                    checks[k]+=1
                    assert val
            sizes.update((e['tier'],r['n'],r['group']) for r in h['runs'])
        for a,side in [('before','previous'),('after','new')]:
            for key in ['wall','peak_sum_rss_mb','cpu_total','device_written_mb']:
                assert isclose(e[key+'_'+side],mean(hs,a,key),abs_tol=1e-10),(id,key)
        mode='arms' if v<(5,1,0) else 'arithmetic' if v<(17,1,0) else 'geometric'
        s,sd,change=score(pairs,mode=mode)
        assert (round(s,4),round(sd,4) if sd else None,round(change,2))==(e['speed'],e['speed_sd'],e['wall_change_pct']),(id,s,sd,change,e['speed'],e['speed_sd'],e['wall_change_pct'])
        assert duration(hs)==e.get('bench_duration'),(id,duration(hs),e.get('bench_duration'))
        durations+=bool(e.get('bench_duration'))
        not_ratio+=round(e['wall_previous']/e['wall_new'],4)!=e['speed']
        methods[mode]+=1
        tiers[e['tier']]+=1
        halves+=len(hs)
        parent=OFF_BRANCH.get(id) or subprocess.check_output(['git','rev-parse',id+'^'],cwd=ROOT,text=True).strip()
        nonparent+=parent!=e['previous']
        verified[str(p.relative_to(store))]=[blob(p),e['bench'],e['previous'],parent==e['previous'],len(hs),mode,
                                             f'{s:.4f}',f'{sd:.4f}' if sd else '',f'{change:.2f}']
        if id[:7] in {'c69dcac','6090f4f','4b0ce7d'}:
            print(id[:7],e['date'],e['tier'],s,sd,change,'URL',e['run'])
            for key in ('wall','total_wall','measured_wall','close_cpu','partition_cpu','peak_sum_rss_mb'):
                if key not in hs[0]['runs'][0]:continue
                b,a=mean(hs,'before',key),mean(hs,'after',key)
                print(key,format(b,'.5f'),format(a,'.5f'),'ratio of means',format(b/a,'.5f'),'change',format((a/b-1)*100,'.3f'),'%','mean paired after/before',fmean(ratio(pr,key,mode) for pr in pairs),'inverse',1/fmean(ratio(pr,key,mode) for pr in pairs),'as score',score(pairs,key,mode)[:2])
    assert len(verified)==138 and halves==783
    print('Pinned',STORE,'manifest',MANIFEST)
    print('Verified all rows against',halves,'raw jobs.',dict(tiers),dict(methods))
    print('Summary speeds differ from ratio of means to 4 decimal places',not_ratio)
    print('Rows with at least one pair on different CPU models',hardware)
    print('Before differs from first parent',nonparent,'durations checked',durations)
    print('Job-level flags (true, remaining absent or null)',dict(checks))
    print('Actual (tier, parts, group) frequencies by arm',dict(sizes))
    print('CPU counts by job',dict(cpus))
    with TemporaryDirectory() as t:
        p=Path(t)
        shutil.copyfile(store/'records.jsonl',p/'records.jsonl')
        subprocess.run([sys.executable,ROOT/'bench/record.py',p,'--view'],check=True)
        assert (p/'RECORDS.md').read_bytes()==(store/'RECORDS.md').read_bytes()
        print('Rebuilt RECORDS.md byte-for-byte in a temporary copy.')
    target=HERE/'evidence/store.tsv'
    import io
    output=io.StringIO()
    row=csv.writer(output,delimiter='\t',lineterminator='\n').writerow
    row(['path','git_blob','bench','before','first_parent','jobs','combine_halves','speed','sample_sd','wall_change_pct'])
    for p,info in sorted(verified.items()):
        row([p,*info])
    if target.exists():assert target.read_text()==output.getvalue()
    else:target.write_text(output.getvalue())

if __name__=='__main__':compare(Path(sys.argv[1]).resolve())
