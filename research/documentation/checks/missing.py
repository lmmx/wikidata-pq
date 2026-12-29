"""Which nulls does a language map lose? Exercise through the actual group sink."""
from pathlib import Path
import tempfile,os,json,contextlib,bz2,io
import polars as pl
from wikidata.config import RELEASE,Table
from wikidata.process import normalise_map_direct
from wikidata.partitioning import prepare_for_partition
from wikidata.push.core import _sink_batch
def run(root):
    for j,entry in enumerate([None,{'en':None},{'en':['a',None,'b']},{'en':[]},{'en':['a','b']},{}]):
        p=root/str(j)
        src=p/'src/chunk_0.parquet'
        out=p/'aliases/chunk_0.parquet'
        df=pl.DataFrame({'id':['Q2','Q3'],'aliases':[json.dumps({'en':['other']}),json.dumps(entry)]})
        df.write_parquet(src,mkdir=True)
        print('release',bool(RELEASE),'Q3',entry)
        normalise_map_direct(src,out,key='aliases',lists=True)
        rows=prepare_for_partition(out,Table.ALIAS).collect().rows()
        en=[[],[None],['a',None,'b'],[None],['a','b'],[]][j]
        assert rows==[('Q2','en','other')]+[('Q3','en',x) for x in en]
        print('prepared',rows)
        _sink_batch(Table.ALIAS,[out],p/'sink','group.parquet',False)
        for f in sorted((p/'sink').glob('*/*.parquet')):
            assert f.parent.name=='en' and pl.read_parquet(f).rows()==rows
            print('key',f.parent.name,pl.read_parquet(f).rows())
def release(root):
    from seed import item,line
    from wikidata import dump,config,main
    from wikidata.push.core import merge_group
    from wikidata.push.groups import Group
    import pyarrow.parquet as pq
    with contextlib.chdir(root),contextlib.redirect_stdout(io.StringIO()):
        entities=[item(i) for i in range(1,5)]
        entities[0]['aliases']['en'][0]['value']='one'
        entities[1]['aliases']={'en':[]}
        entities[2]['aliases']={}
        entities[3]['aliases']={'en':[dict(language='en',value='')]}
        path=dump.dump_path(RELEASE)
        path.parent.mkdir(parents=True)
        path.write_bytes(bz2.compress(b'[\n'+b',\n'.join(map(line,entities))+b'\n]\n'))
        dump.split(workers=1)
        m=dump.split_manifest().to_dicts()
        main._init_new(m,config.STATE_DIR)
        dump.check_chunk(0,config.STATE_DIR)
        main.process_and_partition(0,config.ROOT_DATA_DIR,config.OUTPUT_DIR,config.REPO_ID,config.STATE_DIR)
        g=Group(0,0,0)
        merge_group(g,config.AUDIT_DIR,config.STAGING_DIR)
        f=config.STAGING_DIR/'aliases/en'/(g.name+'.parquet')
        records=pq.read_table(f).to_pylist()
        from wikidata import sort_by_id as s
        plan=s.plan_key(Table.ALIAS,[f])
        files=s.sort_in_memory(Table.ALIAS,'en',[f],plan)
        assert len(files)==1
        part=pq.read_table(s._out_dir(Table.ALIAS)/'en'/files[0]['name'])
        assert part.to_pylist()==records
        from wikidata import card_stats
        counts=card_stats._coverage(Table.ALIAS,{'en':[s._out_dir(Table.ALIAS)/'en'/files[0]['name']]})
        assert counts['Q']=={'any':3,'en':3,'mul':0,'mul_no_en':0}
        assert sum(bool(r['value']) for r in records)==1
    print('alias Q coverage',counts['Q'],'nonempty values',1)
    print('dump split, terms built?',bool(m[0]['terms']),'group and sorted part read by Arrow',records)
    assert not m[0]['terms']
    assert [(r['id'],r['value']) for r in records]==[('Q1','one'),('Q2',None),('Q4','')]
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
        if RELEASE:release(Path(tmp))
