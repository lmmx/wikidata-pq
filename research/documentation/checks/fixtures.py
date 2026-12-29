"""Generate small, artificial source chunks for the repository's offline tests."""
from release import dump,item,line
from pathlib import Path
import sys

def make(n):
    x=item(n,n%3==0)
    keys=['en','de','fr','it','ru','es','pt','ja'][:4+n%5]
    for name in ('labels','descriptions','aliases'):
        x[name]={k:dict(language=k,value=f'{name} {n} {k}') for k in keys}
    x['aliases']={k:[v] for k,v in x['aliases'].items()}
    x['sitelinks']={k+'wiki':dict(site=k+'wiki',title=f'Page {n}',badges=[]) for k in keys}
    return line(x)

if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=False)
    for i in range(2):
        frame,*_=dump.reshape([make(1+3000*i+j) for j in range(3000)])
        frame.write_parquet(dest/f'chunk_{i}.parquet')
    # Also supply eight row groups of fully typed, artificial claims for the
    # repository's sort and finalise tests. Vary id width and values, add ties.
    from release import main,config,snak
    import bz2,contextlib,tempfile,pyarrow.parquet as pq
    folder=(dest.parent/'claims').resolve()
    folder.mkdir()
    data=[]
    for i in range(1,1201):
        row=item(i)
        row['claims']['P31'][0]['mainsnak']=snak(10+i%70)
        data.append(line(row))
    with tempfile.TemporaryDirectory() as inner,contextlib.chdir(inner):
        path=dump.dump_path(config.RELEASE)
        path.parent.mkdir(parents=True)
        path.write_bytes(bz2.compress(b'[\n'+b',\n'.join(data)+b'\n]\n'))
        dump.split(workers=1)
        t=pq.read_table(config.ROOT_DATA_DIR/'claims/chunk_0.parquet')
        import pyarrow as pa
        for j in range(4):
            # Repeated ids preserve a nontrivial payload order across files.
            ids=[f'Q{j*500000+1000000+k//2}' for k in range(16000)]
            if j==1:
                ids[123]='P31'
            t2=t.take(pa.array([k%len(t) for k in range(len(ids))]))
            t2=t2.set_column(0,t.schema.field(0),pa.array(ids,type=t.schema.field(0).type))
            assert t2.column_names[0]=='id'
            # Inflate a payload to force >4 MiB decoded per bucket. This is a
            # sort fixture, not a Wikibase statement-id format example.
            k=t2.schema.get_field_index('statement_id')
            t2=t2.set_column(k,t2.schema.field(k),pa.array(['x'*1500+str(n%100) for n in range(len(ids))],type=t2.schema.field(k).type))
            pq.write_table(t2,folder/f'part-{j}.parquet',row_group_size=8000)
