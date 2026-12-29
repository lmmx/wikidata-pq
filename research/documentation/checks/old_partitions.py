"""Run the optional checks with all the files they ask for. No real results/ touched."""
from pathlib import Path
import subprocess,os,sys,tempfile
import polars as pl
from inventory import ROOT
NAME='chunk_0-00400-of-00546.parquet'
def run(cwd,mode,*,all_null=False):
    env={k:v for k,v in os.environ.items() if not k.startswith('WIKIDATA_')}
    if mode=='dump':env['WIKIDATA_RELEASE']='20990101'
    result=subprocess.run([sys.executable,str(ROOT/'scripts/test_partitioning.py')],
        env=env,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
    if all_null:
        assert result.returncode!=0 and 'FileNotFoundError:' in result.stdout and "/claims'" in result.stdout,result.stdout[-600:]
        return
    assert result.returncode==0,result.stdout[-1000:]
    assert 'All tables processed successfully' in result.stdout
    return result.stdout
def test(root,mode,cats):
    def store(table,df):
        path=root/'results'/table/NAME
        df.write_parquet(path,mkdir=True)
    absent=run(root,mode)
    assert absent.count('file not found')==6+(mode=='dump')
    print(mode,'without the optional files',absent.count('file not found'),'skips, success message')
    for t in ('labels','descriptions','aliases','links'):
        name=t if t!='links' else 'sitelinks'
        val=['A','Another'] if t=='aliases' else 'A'
        key='en'
        if t=='links':
            val={'site':'enwiki','title':'One'}
            if mode=='dump':val['badges']=['Q1']
            key='enwiki'
        store(t,pl.DataFrame({'id':['Q1'],name:[[{ 'key':key,'value':val}]]}))
    for t in ['claims','claims_labels']+(['entities'] if mode=='dump' else []):
        frame=pl.read_parquet(cats/mode/t/'*/*.parquet')
        store(t,frame)
    claims=root/'results'/'claims'/NAME
    frame=pl.read_parquet(claims)
    assert frame.height>0 and frame.drop_nulls().is_empty()
    run(root,mode,all_null=True)
    # main.partition_chunk calls this helper for claims in either mode.
    from wikidata.partitioning import place_unsplit
    actual_input=root/'input'/NAME
    frame.write_parquet(actual_input,mkdir=True)
    place_unsplit(actual_input,dst_dir=root/'output',log_dir=root/'audit')
    placed=root/'output/all'/NAME
    assert placed.samefile(actual_input) and pl.read_parquet(placed).equals(frame)
    assert pl.read_parquet(root/'audit'/NAME)['num_rows'].sum()==frame.height
    print(mode,'place_unsplit retained',frame.height,'rows, same inode, audit total agrees')
    # Add a synthetic statement with *all* outer columns filled. Leave a
    # second, ordinary nullable statement in the same file to observe the drop.
    complete=frame.filter(pl.col('qualifiers').is_not_null() & pl.col('datavalue').is_not_null()).head(1)
    if mode=='dump':complete=complete.with_columns(hash=pl.lit('fixture'))
    else:complete=complete.with_columns(pl.lit([],dtype=frame.schema['references']).alias('references'))
    inp=pl.concat([frame.head(1),complete])
    assert inp.drop_nulls().height==1
    store('claims',inp)
    actual=run(root,mode)
    subset=actual.split('CLAIMS\n',1)[1].split('CLAIMS_LABELS',1)[0]
    assert 'Sample rows: 1' in subset and 'Rows: 1' in subset
    print(mode,frame.height,'ordinary rows would leave no claims directory, one filled row plus one ordinary gives',1)
    print(mode,*[s for s in actual.splitlines() if ' OK' in s])
    assert 'file not found' not in actual and 'Sidecar not found' not in actual
    assert actual.count(' OK')==6+(mode=='dump')
if __name__=='__main__':
    for mode in ('legacy','dump'):
        with tempfile.TemporaryDirectory() as temp:test(Path(temp),mode,Path(sys.argv[1]).resolve())
