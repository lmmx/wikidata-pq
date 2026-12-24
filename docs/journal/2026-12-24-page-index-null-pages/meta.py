"""meta.py A B: every file's Arrow schema with its metadata, row groups, sorting columns and chunk statistics, A's against B's."""
import sys,pyarrow.parquet as pq; from pathlib import Path
A,B=map(Path,sys.argv[1:3]); n=bad=0
def d(p):
    f=pq.ParquetFile(p); m=f.metadata; s=f.schema_arrow
    st=lambda c:c.statistics and (c.statistics.has_min_max and (str(c.statistics.min),str(c.statistics.max)),c.statistics.null_count)
    return s.serialize().to_pybytes(),[(g.num_rows,str(g.sorting_columns),[(c.path_in_schema,st(c)) for c in map(g.column,range(g.num_columns))]) for g in map(m.row_group,range(m.num_row_groups))]
for p in A.rglob('*.parquet'):
    n+=1; bad+=d(p)!=d(B/p.relative_to(A))
print('files',n,'differing in schema, row groups or statistics',bad)
