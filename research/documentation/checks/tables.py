"""Check actual files with a second reader and a Python list oracle."""
import contextlib,io,os,tempfile,sys,json,bz2
from pathlib import Path
from unittest.mock import patch
from release import item,line,main,dump,config,Group,pl
from wikidata import schema_evolution as se
from wikidata.push import core
from wikidata.pool import first_group,closable
from wikidata.partitioning import fused
import pyarrow.parquet as pq
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'scripts'))
import bench_workers,release_eta

def check():
    rows=[item(2),item(10),item(3,True),item(4)]
    rows[0]['labels']['de']=dict(language='de',value='zwei')
    rows[0]['aliases']['en']+=[dict(language='en',value='other')]
    rows[1]['labels']={}
    d=dump.dump_path(config.RELEASE)
    d.parent.mkdir(parents=True)
    d.write_bytes(bz2.compress(b'[\n'+b',\n'.join(map(line,rows))+b'\n]\n'))
    with patch.object(dump,'CHUNK_ENTITIES',2):
        dump.split(workers=1)
    m=dump.split_manifest().to_dicts()
    main._init_new(m,config.STATE_DIR)
    sample=bench_workers.sample_chunks(config.WORK_DIR,1)
    trial=Path("trial")
    bench_workers.setup_trial(trial,config.WORK_DIR,sample)
    other=trial/'releases/bench/data'
    assert (other/'chunk_0.parquet').exists()
    if m[0]['claims_bytes'] is not None:
        assert not (other/'claims/chunk_0.parquet').exists()
        print("trial misses a required claims file")
        assert m[0]['bytes']<m[0]['size']
    for e in m:
        i=e['chunk']
        dump.check_chunk(i,config.STATE_DIR)
        main.process_and_partition(i,config.ROOT_DATA_DIR,config.OUTPUT_DIR,config.REPO_ID,config.STATE_DIR)
    stats=pq.read_table(config.AUDIT_DIR/'labels/chunk_0.parquet').to_pylist()
    assert sorted(s['language'] for s in stats)==['de','en']
    if m[0]['terms']:
        assert len({s['path'] for s in stats})==1
    else: assert all(not Path(s['path']).exists() for s in stats)
    group=Group(0,1,1)
    core.merge_group(group,config.AUDIT_DIR,config.STAGING_DIR)
    def table(t,k='all'):
        return pq.read_table(config.STAGING_DIR/t/k/(group.name+'.parquet')).to_pylist()
    assert [r['id'] for r in table("labels",'en')]==['Q2','Q4']
    assert [r['id'] for r in table('entities')]==['Q2','Q10','Q4']
    assert all(r['datatype'] is None for r in table('entities'))
    assert [r['id'] for r in table("aliases",'en')]==['Q2','Q2','Q10','Q4']
    assert [r['statement_id'] for r in table('claims')]==[x['id']+'$demo' for x in (rows[0],rows[1],rows[3])]
    assert not list((config.STAGING_DIR/'claims_labels').glob('*/*.parquet'))
    return {str(f.relative_to(config.STAGING_DIR)):pq.read_table(f).to_pylist() for f in config.STAGING_DIR.glob('*/*/*.parquet')}

def run(text):
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp),contextlib.redirect_stdout(io.StringIO()) as out:
        with contextlib.ExitStack() as stack:
            if text:
                for mod,key in [(dump.claims_build,'SPLIT_CLAIMS'),(dump.entities_build,'SPLIT_ENTITIES'),(fused,'SPLIT_TERMS')]:
                    stack.enter_context(patch.object(mod,key,'json'))
            result=check()
            if not text: assert 'trial misses' in out.getvalue()
            return result

def algebra():
    base=pl.Struct({'id':pl.String,'nil':pl.Null})
    def add(schema,**kw):
        ds,errors=se.diff(schema,pl.Struct(kw),base)
        assert ds and not errors
        return se.apply(schema,ds)
    assert add(add(base,z=pl.String),a=pl.Int64)!=add(add(base,a=pl.Int64),z=pl.String)
    a,z=[se.diff(base,pl.Struct(d),base)[0] for d in (dict(a=pl.Int64),dict(z=pl.String))]
    assert se.apply(base,z+a)==se.apply(base,a+z)
    print("changing the base between additions loses canonical order")
    assert se.diff(base,pl.Struct({'nil':pl.Int64}),base)[1]
    assert add(add(base,new=pl.Null),new=pl.Int64)==add(base,new=pl.Int64)
    assert se.diff(base,pl.Struct({'id':pl.Int64}),base)[1]
    print('schema additions commute in example, stored Null and changed id type refused, fresh Null can acquire a type')

if __name__=='__main__':
    a,b=run(False),run(True)
    assert a==b and a
    print(len(a),'group files read by PyArrow, default == all-json for every row and ordering')
    print('two keys in one built file, no per-key file on text path, trial missing built file confirmed')
    print('entity with null datatype kept, missing English label omitted, two aliases preserved')
    assert closable({0,2},{1})==[0] and first_group([0,1,2],lambda cs:sum([6,5,8][c] for c in cs)>=10)==[0,1]
    algebra()
