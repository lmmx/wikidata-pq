"""Test reports and selection without running Actions, posting comments or changing a checkout."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
import json, os, sys, subprocess
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'bench'))
import parity,tiers,ab,combine,latency,version
sys.path.insert(0,str(ROOT/'scripts'))
import bench_history as dashboard
import pyarrow as pa,pyarrow.parquet as pq
def stage(root,kind,name,ids,tag=b'a'):
    path=root/('staging/group-1' if kind=='group' else 'final')/'labels/en'/name
    path.parent.mkdir(exist_ok=True,parents=True)
    data=pa.table({'id':ids,'value':[s.lower() for s in ids]})
    pq.write_table(data.replace_schema_metadata({b'source':tag}),path)
def side(root,name,value):
    p=root/'audit'/'labels'/'original.parquet'
    p.parent.mkdir(exist_ok=True,parents=True)
    pq.write_table(pa.table({'path':['/tmp/a/results/labels/en/one.parquet'],'num_rows':[3],'file_size':[value],'language':[name]}),p)
with TemporaryDirectory() as tmp:
    t=Path(tmp)
    stage(t,'group','a.parquet',['Q2','Q10','Q4'])
    stage(t,'final','one.parquet',['Q10','Q2'])
    stage(t,'final','two.parquet',['Q4'])
    side(t,'en',10)
    a=parity.fingerprint(t)
    def result():return parity.compare(a,parity.fingerprint(t))
    assert result()['ok']
    stage(t,'group','a.parquet',['Q10','Q2','Q4'])
    r=result()
    print('Reorder staging only:',r['keys_reordered'],'pass',r['ok'])
    assert r['keys_reordered']==['labels/en'] and r['ok']
    stage(t,'final','two.parquet',['Q4'],tag=b'b')
    assert result()['ok']
    print('Change metadata on second final file: pass. Polars reads both, schema hash comes from first.')
    stage(t,'final','one.parquet',['Q10','Q2'],tag=b'b')
    assert not result()['ok']
    stage(t,'final','one.parquet',['Q2','Q10'])
    assert result()['published_differing']==['labels/en'] and not result()['ok']
    stage(t,'final','one.parquet',['Q10','Q2'])
    side(t,'en',18)
    assert result()['ok'] and result()['sidecar_columns_differing']=={'labels.file_size':1}
    side(t,'fr',18)
    assert not result()['ok']
    print('Changed schema metadata on first final file, reordered final rows and changed language rejected. file_size change accepted.')
    for changed,expected in [
        (['src/wikidata/dump.py'],['split_gz','misfit','evolve']),
        (['src/wikidata/main.py'],['overlap']),
        (['src/wikidata/compact.py'],[]),
        (['bench/dumpslice.py'],['split_gz','misfit']),
        (['src/wikidata/config.py'],['split_gz','overlap']),
        (['reshape/src/claims_arrow.rs'],['split_gz','misfit','evolve']),
        (['bench/combine.py'],[])]:
        with patch.object(tiers,'changed_paths',return_value=changed):
            selected=tiers.select(t,t,'pr',[],'')
            assert selected['inline']==['bz2native'] and selected['deferred']==expected
            print(changed[0],'PR extra sections',expected)
    for labels,body in [([], 'description\n BENCH: FULL\n'),(['bench:full'],'')]:
        s=tiers.select(t,t,'pr',labels,body)
        assert len(s['deferred'])==4 and s['forced']
    assert len(tiers.select(t,t,'full',[],'')['inline'])==5
    (t/'old').mkdir()
    for p,v in [(t,'a'),(t/'old','b')]:
        (p/'uv.lock').write_text('[[package]]\nname="polars-genson"\nversion="0"\nchecksum="'+v+'"\n')
    with patch.object(tiers,'changed_paths',return_value=['uv.lock']):
        s=tiers.select(t/'old',t,'pr',[],'')
        assert s['deferred']==['misfit','evolve']
    print('PR forced via label and separate body line. Lock entry differing in checksum alone activates misfit and evolve.')
    assert version.compatible('17.0.0','17.23.0') and not version.compatible('18.0.0','17.23.0')
    # Same mean paired ratio of reciprocals? Only if noiseless.
    assert combine.geometric(2,.5)==1
    def make(order,b,a):
        return {'round':1,'order':order,'runs':[dict(arm='before',wall=b),dict(arm='after',wall=a)]}
    h=[make('forward',1,2),make('reverse',2,1)]
    assert dashboard.paired(h,'wall')==[1.25] and dashboard.paired(h[:1],'wall')==[]
    print('Ratios 2 and 0.5. Comment geometric 1.0, dashboard arithmetic 1.25. A missing reverse gives no paired point.')
    assert not combine.noise([0.]) and combine.noise([-.01,.01,.02]) and combine.interval([0.])==0
    # Do not run gh. Exercise the latency definition on a local feed.
    run=dict(id=12,created_at="2026-01-01T00:00:00Z",run_started_at="2026-01-01T00:01:00Z")
    jobs=[dict(name=f'round ({n}, {side})',steps=[dict(name='Comment: PR tier',conclusion='success',completed_at=f'2026-01-01T00:0{n+6}:00Z')]) for n in [1,2,3] for side in ['forward','reverse']]
    with patch.object(latency,'gh',side_effect=lambda *args:json.dumps([dict(jobs=jobs)])):
        assert latency.run_latency('test',run,6)==480
        jobs[0]['steps'][0]['conclusion']='failure'
        assert latency.run_latency('test',run,6) is None
    print('Last successful PR-tier step at +480 s. One failed step removes this latency.')
    report=dict(arms={'before':{},'after':{}},suite=dict(ran=[]),runs=[{}],parity={'after':dict(ok=True)})
    ab.checks(report)
    assert ab.passed(report) and report['gz_split_parity_ok'] is None
    report['runs'][0]['split_parity_ok']=False
    ab.checks(report)
    assert not ab.passed(report)
    print('Unrun gz supplementary check absent. Split parity false fails status.')
