"""lists.py OUT: 400,000 rows of [null, i], id = i, in one row group of several pages."""
import sys,pyarrow as pa,pq_glue
n=400_000
t=pa.table({"id":pa.array(range(n),pa.int64()),"xs":pa.array([[None,i] for i in range(n)],pa.list_(pa.int64())),
 "ys":pa.array([[{"a":None},{"a":f"v{i:07d}"}] for i in range(n)],pa.list_(pa.struct([("a",pa.string())])))})
pq_glue.write_parquet(t,sys.argv[1],engine="parallel",row_group_size=n)
