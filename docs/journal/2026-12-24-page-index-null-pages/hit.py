import sys,os; sys.path[:0]=['/home/user/wikidata-pq/scripts','/home/user/wikidata-pq/src']; os.environ['WIKIDATA_RELEASE']='20261214'
import check_page_index as c, pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path
from wikidata import compact
tag=sys.argv[1]
for s,W,starts in (('claims',149634,(238,7201,134289)),('scholar-claims',85940,(733894,740606))):
    f=next(Path(f'/tmp/w/pub600/permutans__wikidata-{s}').rglob('*.parquet')); pf=pq.ParquetFile(f)
    for k in starts:
        lo=hi=0; use=[]
        for g in range(pf.metadata.num_row_groups):
            hi=lo+pf.metadata.row_group(g).num_rows
            if hi>k and lo<k+W: use.append((g,lo))
            lo=hi
        t=pf.read_row_groups([g for g,_ in use]).slice(k-use[0][1],W); assert t.num_rows==W
        o=Path(f'/tmp/w/hit-{tag}-{s}-{k}.parquet'); compact._write_file_parallel(o,t.schema,t.to_batches(),W); r=c.check_file(o,levels=True)
        assert pq.read_table(o).equals(t)
        print(r.created_by,s,k,'wrong',[(w.column,w.page,w.values,w.rows) for w in r.wrong],'offset index only',r.n['chunks_offset_index_only'])
