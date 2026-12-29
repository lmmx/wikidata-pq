"""Compare four examples, the fallback reader, and a simple scan over dictionaries."""
import sys, collections, inspect
from pathlib import Path
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"scripts"))
from wikidata.claims_labels import file_refs, _refs_leaves
import refs_bench as bench

def snaks(x):
    yield "statement",x
    for group in x.get("qualifiers") or []:
        for s in group.get("value") or []:
            yield "qualifier",s
    for ref in x.get("references") or []:
        for group in ref.get("snaks") or []:
            for s in group.get("value") or []:
                yield "reference",s

def scan(path):
    refs=set()
    counts=collections.Counter()
    url="http://www.wikidata.org/entity/"
    for x in pq.ParquetFile(path).read().to_pylist():
        for name,s in snaks(x):
            counts[name]+=1
            v=s.get("datavalue") or {}
            if p:=s.get("property"):refs.add(("property-labels",p,p))
            if i:=v.get("id"):refs.add(("labels",i,i))
            if (u:=v.get("unit")) and u.startswith(url):
                refs.add(("unit-labels",u,u[len(url):]))
    return counts, refs


def main(path):
    counts, expected=scan(path)
    print("scanned",dict(counts),"distinct",len(expected),"by field",
          dict(sorted(collections.Counter(t[0] for t in expected).items())))
    for i, (name, method) in bench.METHODS.items():
        frame,_=method(path)
        rows=frame.select("field","ref","id").rows()
        assert len(rows)==len(expected) and set(rows)==expected
        print(i,name,len(rows))
    assert set(file_refs(path).select("field","ref","id").rows())==expected
    f=pq.ParquetFile(path)
    leaves=_refs_leaves(f)
    assert len(leaves)==9 and f.read(columns=leaves).num_columns==4
    assert inspect.signature(pl.read_parquet).parameters["memory_map"].default
    for fn in [lambda:pq.read_table(path,columns=leaves),
               lambda:pl.read_parquet(path,columns=leaves,use_pyarrow=True)]:
        try:fn()
        except pa.ArrowInvalid as exc:
            assert "No match for FieldRef.Nested" in str(exc)
        else:raise AssertionError("update reader status")
    print("file_refs agrees; ParquetFile selects 9 leaves, read_table and Polars with use_pyarrow fail")
    return counts


if __name__=="__main__":
    print(pl.__version__,pa.__version__)
    root=Path(sys.argv[1])
    seen=collections.Counter()
    for s in ["dump","scholar"]:
        print(s)
        seen.update(main(root/s/"claims/all/part-0-of-1.parquet"))
    assert min(seen[k] for k in ("statement","qualifier","reference"))>0
