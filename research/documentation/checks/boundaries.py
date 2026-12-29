"""Minimal counterexamples to tempting generalisations. Offline."""
from release import dump, config, item, line, pl, Bz2Decoder
from wikidata import sort_by_id as s, state, claims_refs
from wikidata.partitioning import prepare_for_partition
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
import bz2, contextlib, tempfile, io, sys, os
from unittest.mock import patch
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'scripts'))

def expect(error, fn, *args):
    try:fn(*args)
    except error:return
    raise AssertionError(fn)

def api():
    expect(ValueError,Bz2Decoder,0)
    expect(ValueError,Bz2Decoder,1,None,'lbzip2')
    data=b'[\n{"id":"Q2"},\n{"id":"Q3"}\n]\n'
    decoder=Bz2Decoder(1)
    try:
        expect(ValueError,decoder.lines,0)
        expect(ValueError,decoder.readinto,b'123')
        decoder.write(bz2.compress(data))
        decoder.close()
        lines=decoder.lines(3)
        assert list(lines)==[b'{"id":"Q2"}',b'{"id":"Q3"}']
        n=lines.nbytes
        lines.release()
        assert len(lines)==2 and lines.nbytes==n and decoder.lines(1) is None
    finally: decoder.join()
    print('native: threads 0, lbzip2 backend, count 0 and read-only destination rejected. Two lines then None')
    d=Path('state')
    for i,step in enumerate((state.Step.PROCESS,state.Step.INIT)):
        state.update_state(Path(f'chunk_{i}.parquet'),step,d)
    assert state.get_next_chunk(d)==0 and state.get_next_chunk(d,state.Step.PULL)==1
    print('get_next_chunk default returns PROCESS before later INIT')
    ids=['Q1','Q2']
    for t,n in [(config.Table.ENTITIES,2),(config.Table.CLAIMS,0)]:
        p=Path(t.value+'.parquet')
        pl.DataFrame({'id':ids,'datatype':[None,None]}).write_parquet(p)
        assert prepare_for_partition(p,t).collect().height==n
    print('nullable input to prepare_for_partition: 2 entities, 0 claims. Main bypasses the helper for both')

def assumptions():
    p=s.plan_rows(config.Table.CLAIMS,5,800,file_bytes=10)
    assert p.parts==4 and p.part_rows()==[2,2,1,-1],p
    assert p.pack([1,1,100,1])==[[0,1],[2],[3]]
    print('5 rows, artificial 10-byte file target: 4 parts, counts',p.part_rows())
    print('4 requested parts, bucket rows 1,1,100,1 yield',p.pack([1,1,100,1]))
    src,refs=Path('claims'),Path('refs')
    src.mkdir()
    refs.mkdir()
    pq.write_table(pa.table({'property':['P31']}),src/'part.parquet')
    def add(name,v):
        tab=pa.table({'field':['property-labels'],'ref':[v]}).replace_schema_metadata({claims_refs.ROWS_KEY:b'1'})
        pq.write_table(tab,refs/name)
    add('stray.parquet','P99')
    assert claims_refs.sidecar_refs(refs,src)['ref'].to_list()==['P99']
    add('right.parquet','P31')
    assert claims_refs.sidecar_refs(refs,src) is None
    print('stray sidecar for 1 row substitutes P99 for P31. Both together cause fallback')

def accounting():
    before=dict(os.environ)
    with patch.object(sys,'argv',['hub_audit.py',config.RELEASE]):
        import hub_audit as audit
    os.environ.clear()
    os.environ.update(before)
    d=dump.dump_path(config.RELEASE)
    d.parent.mkdir(parents=True)
    d.write_bytes(bz2.compress(b'[\n'+b',\n'.join([line(item(1)),line(item(2,True))])+b'\n]\n'))
    with contextlib.redirect_stdout(io.StringIO()):dump.split(workers=1)
    with patch.object(audit,'ROOT',Path('.')):
        assert audit.routed()=={'main':0,'scholar':0}
    assert dump.split_manifest()['rows'].sum()==1
    import json
    sch=Path(f'releases/{config.RELEASE}-scholar/data/manifest.jsonl')
    assert json.loads(sch.read_text())['rows']==1
    print('hub_audit.routed: main 0, scholar 0. Actual numbered manifests: main 1, scholar 1')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        api()
        assumptions()
        accounting()
