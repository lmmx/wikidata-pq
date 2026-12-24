"""minimal.py OUTDIR: lists [null, value] a row, so nulls == rows, written by the installed pq_glue."""
import sys,pyarrow as pa,pq_glue
from pathlib import Path
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
R=1000
def w(name,lists,**k):
    t=pa.table({"id":pa.array([f"Q{i}" for i in range(len(lists))],pa.large_string()),"xs":pa.array(lists,pa.large_list(pa.int64()))})
    pq_glue.write_parquet(t,str(out/name),engine="parallel",**k)
w("hidden.parquet",[[None,7]]*R)                      # nulls == rows, values held
w("control.parquet",[[7,7]]*R)                        # no nulls
w("empty.parquet",[[None,None]]*R)                    # no values, nulls != rows
w("plain_null.parquet",[None]*R)                      # truly all null, nulls == rows
