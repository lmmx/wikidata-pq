"""same.py DIR_A DIR_B: every Parquet file under A against B's: the names, the rows, and each column chunk's bytes."""
import sys,pyarrow.parquet as pq; from pathlib import Path; from collections import Counter
A,B=map(Path,sys.argv[1:3]); g=lambda r:{p.relative_to(r):p for p in r.rglob('*.parquet')} if r.is_dir() else {Path('f'):r}
a,b=g(A),g(B); n=Counter(only=len(a.keys()^b.keys()))
def chunks(p):
    m=pq.ParquetFile(p).metadata; d=p.read_bytes()
    for i in range(m.num_row_groups):
        for j in range(m.num_columns):
            c=m.row_group(i).column(j); s=c.data_page_offset if c.dictionary_page_offset is None else min(c.dictionary_page_offset,c.data_page_offset); yield d[s:s+c.total_compressed_size]
for k in a.keys()&b.keys():
    x,y=list(chunks(a[k])),list(chunks(b[k])); n['files']+=1; n['identical files']+=a[k].read_bytes()==b[k].read_bytes(); n['chunks']+=len(x)
    n['chunks differing']+=sum(u!=v for u,v in zip(x,y))+abs(len(x)-len(y)); n['bytes A']+=a[k].stat().st_size; n['bytes B']+=b[k].stat().st_size
print(dict(n))
