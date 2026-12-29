"""Independent order, file, stability and role checks. Never access the Hub."""
import os, contextlib, io, tempfile, random, itertools
from pathlib import Path
from dataclasses import replace
from release import config,pl
from wikidata import sort_by_id as s, claims_labels as cl, claims_refs as cr, compact, parallel
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
T=config.Table

def reject(fn,reason,*args):
    try: fn(*args)
    except RuntimeError as e: assert reason in str(e),str(e)
    else: raise AssertionError(reason)

def order():
    ids=['Q2','Q10','Q2','Q11','Q12345670','Q12345679']
    t=pa.table({'id':ids,'value':list('abcdef')})
    assert pl.DataFrame({'id':ids}).select(s.cell('id')).to_series().to_list()[-2:]==['Q123456']*2
    assert s._sorted([t],'id','example')['value'].to_pylist()==list('bdefac')
    for idx,reason in [([1,3,4,5,2,0],'stable'),([1,3,4,5,0,0],'permutation'),([0,2,1,3,4,5],'not sorted')]:
        i=pa.array(idx,pa.uint64())
        reject(s._check_sort,reason,'test',t,i,t.take(i),'id')
    print('stable Q10 Q11 Q12345670 Q12345679 Q2 Q2, tie reversal, duplication and numeric ordering rejected')
    f=Path('one.parquet')
    pq.write_table(t,f)
    reject(s._check_written,'differs','changed',[f],t.set_column(1,'value',pa.array(list('zbcdef'))),t.schema)
    n=8*1024**3
    assert s.plan_rows(T.LABEL,50,n).in_memory and not s.plan_rows(T.LABEL,50,n+1).in_memory
    assert s.plan_rows(T.LABEL,50,n+1).buckets==5
    assert s._direct({0:99,1:1})==[0] and s._direct({0:50,1:50})==[0,1]
    assert s._direct(dict.fromkeys(range(20),1))==[]
    with patch.object(compact,'COMPACT_FILE_BYTES',10):
        paths=list(map(Path,['a','b','c']))
        assert compact._runs(paths,dict(a=6,b=5,c=5))==[paths[:1],paths[1:]]
        assert compact._runs(paths,dict(a=6,b=5,c=5),{'c':1})==[[p] for p in paths]
    print("payload readback mismatch caught, 8 GiB boundary, direct/spill and compaction cuts passed")
    rng=random.Random(19)
    for i in range(120):
        ids=rng.choices(['Q2','Q10','Q11','Q12345670','Q12345679','P31','Q9'],k=rng.randint(1,70))
        t=pa.table({'id':ids,'value':list(range(len(ids)))})
        assert s._sorted([t],'id','sample').to_pylist()==sorted(t.to_pylist(),key=lambda r:r['id'])
    print("120 deterministic samples matched Python stable sort")
    # Two input files with both ties across files and rows spread over many buckets.
    ids=[f'Q{i}' for i in range(1,41)]*4
    rng.shuffle(ids)
    ids+=['Q2']*20
    t=pa.table({'id':ids,'value':[str(i) for i in range(len(ids))]})
    want=sorted(t.to_pylist(),key=lambda r:r['id'])
    paths=[Path(f'chunks-{i:05d}-{i:05d}.parquet') for i in range(2)]
    for i,p in enumerate(paths):
        pq.write_table(t.slice(i*90,90),p,row_group_size=30,compression='gzip' if i else 'snappy')
    plan=s.plan_key(T.LABEL,paths)
    for key,fun,how in [('mem',s.sort_in_memory,replace(plan,parts=2)),('disk',s.sort_bucketed,replace(plan,parts=2,in_memory=False,buckets=8))]:
        files=fun(T.LABEL,key,paths,how)
        out=[s._out_dir(T.LABEL)/key/e['name'] for e in files]
        assert len(out)==2
        actual=[]
        for p in out:
            md=pq.read_metadata(p)
            assert all(g.sorting_columns[0].column_index==0 for g in (md.row_group(i) for i in range(md.num_row_groups)))
            actual+=pl.read_parquet(p).to_dicts()
        assert actual==want
        if key=='disk':
            assert any(any(g['direct'] for g in rec['row_groups']) for rec in s._read_jsonl(s._bucket_dir(T.LABEL,key)/'bucketed.jsonl'))
            assert any(any(len(g['direct'])<len(g['buckets']) for g in rec['row_groups']) for rec in s._read_jsonl(s._bucket_dir(T.LABEL,key)/'bucketed.jsonl'))
            old=out[0].read_bytes()
            out[0].write_bytes(old[:-1]+bytes([old[-1]^1]))
            rebuilt=fun(T.LABEL,key,paths,how)
            assert rebuilt==files and out[0].read_bytes()==old
    print("180 rows, two input codecs, forced two parts in memory and via buckets including direct and spill, damaged part rebuilt")

def labels():
    base='http://www.wikidata.org/entity/'
    values=pl.DataFrame({'property':['P31','P31','P9'],'datavalue':[dict(id='Q5',unit='1'),dict(id='P31',unit=base+'Q2'),dict(id=None,unit=None)]})
    refs=cr._snak_refs(values.lazy()).unique().collect()
    assert refs.height==5 and '1' not in refs['ref'].to_list()
    refs.write_parquet('refs.parquet')
    dirs=[Path('first'),Path('other')]
    for p,ids in zip(dirs,[['P31','Q5'],['Q2']]):
        p.mkdir()
        pl.DataFrame({'id':ids,'language':['en']*len(ids),'value':ids}).write_parquet(p/'x.parquet')
    rows=cl._language_rows(Path('refs.parquet'),dirs)
    assert rows['ref'].to_list()==['P31','P31','Q5',base+'Q2']
    assert rows['field'].to_list()==['labels','property-labels','labels','unit-labels']
    a=cl._build_rows(rows,'en',Path('a.parquet'),10000,10000)
    b=cl._build_rows(rows,'en',Path('b.parquet'),1,10000)
    assert a['files'] and not b['files']
    assert pl.read_parquet(s._out_dir(T.CLAIMS_LABELS)/'en'/a['files'][0]['name']).equals(pl.read_parquet('b.parquet'))
    print("role collision preserved, unit 1 excluded, P9 missing English label omitted, other-set unit joined, direct == fallback rows")

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp),patch.object(parallel,'FINALISE_WORKERS',2):
        try:
            order()
            labels()
        finally: parallel.shutdown_shared()
