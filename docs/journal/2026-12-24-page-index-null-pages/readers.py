import sys,pyarrow as pa,pyarrow.parquet as pq,pyarrow.dataset as ds,polars as pl,duckdb,datafusion
f=sys.argv[1]; k=250_000; s="v0250000"
print("pyarrow",pa.__version__,pq.read_table(f).num_rows,"sum of values",__import__("pyarrow.compute").compute.sum(pq.read_table(f,columns=["xs"])["xs"].combine_chunks().flatten()).as_py())
print("pyarrow id filter + list", pq.read_table(f,filters=[("id","=",k)]).to_pylist())
print("polars",pl.__version__, pl.scan_parquet(f).filter(pl.col("xs").list.contains(k)).collect().height, pl.scan_parquet(f).filter(pl.col("id")==k).collect().rows())
c=duckdb.connect()
for q in (f"select count(*) from '{f}' where list_contains(xs,{k})", f"select * from '{f}' where id={k}", f"select count(*) from (select unnest(xs) x from '{f}') where x={k}", f"select count(*) from (select unnest(ys) y from '{f}') where y.a='{s}'"): print("duckdb",duckdb.__version__,c.execute(q).fetchall())
from datafusion import SessionContext,SessionConfig
x=SessionContext(SessionConfig().set("datafusion.execution.parquet.pushdown_filters","true").set("datafusion.execution.parquet.enable_page_index","true"))
x.register_parquet("t",f)
for q in (f"select count(*) c from t where array_has(xs,{k})","select count(*) c from t where xs is not null",f"select * from t where id={k}",f"select count(*) c from (select unnest(xs) x from t) where x={k}"): print("datafusion",datafusion.__version__,x.sql(q).to_pylist())
