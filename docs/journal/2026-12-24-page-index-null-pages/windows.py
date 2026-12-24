"""windows.py SET: over every starting row of the published claims, the share of row groups (at the file's
size) that hold a list leaf with as many nulls as rows, and values: what parquet-rs before 60.2.0
marks null if the leaf is one page. Exact, from the Arrow data."""
import sys,numpy as np,pyarrow as pa,pyarrow.parquet as pq
from collections import Counter
from pathlib import Path
s=sys.argv[1]; f=next(Path(f'/tmp/w/pub600/permutans__wikidata-{s}').rglob('*.parquet')); pf=pq.ParquetFile(f); m=pf.metadata; N=m.num_rows
W=Counter(m.row_group(i).num_rows for i in range(m.num_row_groups)).most_common(1)[0][0]
seen={}; hit=np.zeros(N-W+1,bool); per={}
def valid(a): return np.ones(len(a),bool) if a.null_count==0 else a.is_valid().to_numpy(zero_copy_only=False)
def walk(a,row,dead,path,under):
    ok=valid(a); d=dead if ok.all() else dead+np.bincount(row[~ok],minlength=N)
    t=a.type
    if pa.types.is_struct(t):
        r=row[ok]; keep=pa.array(ok)
        for i in range(t.num_fields):
            c=a.field(i); walk(c if ok.all() else c.filter(keep),r,d,path+(t.field(i).name,),under)
    elif pa.types.is_large_list(t) or pa.types.is_list(t):
        n=np.where(ok,np.diff(a.offsets.to_numpy()),0); e=ok&(n==0)
        d=d+np.bincount(row[e],minlength=N); walk(a.flatten(),np.repeat(row,n),d,path,True)
    elif under:
        v=np.bincount(row[ok],minlength=N); D=np.concatenate(([0],np.cumsum(d-1))); V=np.concatenate(([0],np.cumsum(v)))
        assert (d+v>=1).all()
        h=(D[W:]==D[:-W])&(V[W:]>V[:-W]); per['.'.join(path)]=int(h.sum()); hit[:]|=h
for name in ("references","qualifiers"):
    a=pf.read(columns=[name])[name].combine_chunks(); 
    if isinstance(a,pa.ChunkedArray): a=pa.concat_arrays(a.chunks)
    walk(a,np.arange(N),np.zeros(N,np.int64),(name,),False); del a
print(s,'rows',N,'row group',W,'row groups',m.num_row_groups); print('share of starting rows hit, any leaf: %.4g (%d of %d)'%(hit.mean(),hit.sum(),len(hit)))
print('leaves with any hit',sum(x>0 for x in per.values()),'of',len(per)); print(sorted(per.items(),key=lambda x:-x[1])[:8]); print('first hits',np.flatnonzero(hit)[:5])
