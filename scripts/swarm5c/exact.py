"""Two stand-in Hubs compared exactly (no hashes): the same files; each file's Arrow schema (metadata too),
rows a row group, sorting columns, page indexes; and every row group's values, by pyarrow. Then where bytes
differ, why: each column chunk's dictionary (kept or not), pages and bytes."""
import sys, json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
A,B=map(Path,sys.argv[1:3])
def files(r): return {str(p.relative_to(r)):p for p in r.rglob("*.parquet")}
def one(rel):
    a,b=A/rel,B/rel; out=Counter(files=1); bad=[]
    if a.read_bytes()==b.read_bytes(): out["same_bytes"]+=1; out['rows']+=pq.read_metadata(a).num_rows; return rel,out,bad,{}
    out["other_bytes"]+=1
    fa,fb=pq.ParquetFile(a),pq.ParquetFile(b); ma,mb=fa.metadata,fb.metadata
    if not fa.schema_arrow.equals(fb.schema_arrow,check_metadata=True): bad.append("schema")
    if not ma.schema.equals(mb.schema): bad.append("parquet schema")
    for k in ("num_rows","num_row_groups","created_by","format_version","metadata"):
        if getattr(ma,k)!=getattr(mb,k): bad.append(k)
    dic=Counter()
    if ma.num_row_groups==mb.num_row_groups:
        for g in range(ma.num_row_groups):
            ra,rb=ma.row_group(g),mb.row_group(g)
            if ra.num_rows!=rb.num_rows: bad.append(f"rg {g} rows {ra.num_rows} {rb.num_rows}"); continue
            if ra.sorting_columns!=rb.sorting_columns: bad.append("sorting")
            for c in range(ra.num_columns):
                ca,cb=ra.column(c),rb.column(c); out["chunks"]+=1
                if (ca.has_column_index,ca.has_offset_index)!=(cb.has_column_index,cb.has_offset_index): bad.append("page index")
                if (ca.statistics and ca.statistics.to_dict())!=(cb.statistics and cb.statistics.to_dict()): bad.append(f"stats {ca.path_in_schema}")
                da,db=ca.has_dictionary_page,cb.has_dictionary_page
                same=(ca.total_compressed_size,ca.total_uncompressed_size)==(cb.total_compressed_size,cb.total_uncompressed_size)
                if da!=db: out["chunks_dictionary_differs"]+=1; dic[f"{ca.path_in_schema} rg{g} {da}->{db}"]+=1
                elif not same: out["chunks_same_dictionary_other_size"]+=1; dic[f"size {ca.path_in_schema} rg{g}"]+=1
            if not fa.read_row_group(g).equals(fb.read_row_group(g)): bad.append(f"rg {g} values")
        out["rows"]+=ma.num_rows
    else: bad.append("row groups")
    out["bytes_a"]+=a.stat().st_size; out["bytes_b"]+=b.stat().st_size
    return rel,out,bad,dict(dic)
if __name__=="__main__":
    fa,fb=files(A),files(B); print("files",len(fa),len(fb),"same names",set(fa)==set(fb)); tot=Counter(); nb=0
    with ProcessPoolExecutor(3) as p:
        for rel,out,bad,dic in p.map(one,sorted(set(fa)&set(fb)),chunksize=8):
            tot+=out
            if bad: nb+=1; print("BAD",rel,bad[:6])
            if out["other_bytes"]: print("other bytes",rel,{k:out[k] for k in out if k!='files'},list(dic.items())[:6])
    print(dict(tot),"files differing in content:",nb)
