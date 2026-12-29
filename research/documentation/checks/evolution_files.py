"""Read retained outputs from test_schema_evolution.py with no package imports."""
import ast,collections,hashlib,json,sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

TAG=b"wikidata.schema_version"
FIELDS={"aa_note","zz_flag","newkey"}


def shape(schema):
    out=set()
    if "zz_flag" in schema.names:
        assert schema.field("zz_flag").type in (pa.large_string(),pa.string())
        out.add("zz_flag")
    if "aa_note" in schema.names:
        record=schema.field("aa_note").type
        assert record.names==["n","text"]
        out.add("aa_note")
    dt=schema.field("references").type.value_type
    v=dt.field("snaks").type.value_type.field("value").type.value_type.field("datavalue").type
    if "newkey" in v.names:
        assert v.field("newkey").type==pa.int64()
        out.add("newkey")
    return out


def injected(t):
    hits=collections.defaultdict(list)
    # Read a few columns in small batches. Locate each injected value independently.
    for b in t.iter_batches(batch_size=500,columns=["id","zz_flag","aa_note","references"]):
        for r in b.to_pylist():
            if r["zz_flag"] is not None:
                assert r["zz_flag"]=="injected"
                hits["zz_flag"].append(r["id"])
            if r["aa_note"] is not None:
                assert r["aa_note"]=={"text":"note","n":7}
                hits["aa_note"].append(r["id"])
            for ref in r["references"] or []:
                for g in ref.get("snaks") or []:
                    for sn in g.get("value") or []:
                        if (sn.get("datavalue") or {}).get("newkey") is not None:
                            assert sn["datavalue"]["newkey"]==4242
                            hits["newkey"].append(r["id"])
    return hits


def hashes(path):
    out={}
    for f in path.rglob("*.parquet"):
        if ".cache" in f.parts:continue
        with f.open("rb") as src:out[f.relative_to(path).as_posix()]=hashlib.file_digest(src,"sha256").hexdigest()
    return out


def inspect(d,oracle,expected):
    logfile=d/"releases/20261012/schema/claims.json"
    log=json.loads(logfile.read_text()) if logfile.exists() else dict(versions=[],pending=[],frozen={})
    order=[set()]
    for v in log["versions"]:
        assert v["version"]==len(order)
        order.append(order[-1]|{c["path"][-1] for c in v["changes"]})
    assert not log["pending"]
    plain=d.name=="fits"
    assert order[-1]==(set() if plain else FIELDS)
    seen=collections.defaultdict(list)
    both={}
    for name,middle,release in [("main","","20261012"),("scholar","scholar-","20261012-scholar")]:
        report=json.loads((d/(name+".json")).read_text())
        build,=list((d/"fakehub").glob(f"*__wikidata-{middle}claims/build-20261012/all"))
        versions={}
        counts=[]
        for f in sorted(build.glob("*.parquet")):
            pf=pq.ParquetFile(f)
            schema=pf.schema_arrow
            v=int((schema.metadata or {}).get(TAG,b"0"))
            assert v<len(order) and shape(schema)==order[v]
            versions[f.name]=v
            counts.append(pf.metadata.num_rows)
        assert versions==report["versions"]
        out=d/"releases"/release/"hub"
        both[name]=hashes(out)
        assert both[name]==report["published"]
        assert {k.split("/")[0] for k in both[name]}=={"labels","descriptions","aliases","claims","entities","links"}
        if oracle is not None:
            assert both[name]==oracle[name]
        sorted_rows=0
        for f in sorted((out/"claims/all").glob("*.parquet")):
            pf=pq.ParquetFile(f)
            schema=pf.schema_arrow
            v=log["frozen"].get(name,0)
            assert shape(schema)==order[v] and TAG not in (schema.metadata or {})
            sorted_rows+=pf.metadata.num_rows
            if d.name=="evolved":
                for k,items in injected(pf).items():seen[k].extend(items)
        assert sorted_rows==sum(counts)
        print(d.name,name,"local files",len(both[name]),"group versions",list(versions.values()),
              "frozen",v,"final tag absent, claims rows",sorted_rows)
    if d.name=="evolved":
        assert {k:sorted(v) for k,v in seen.items()}=={k:sorted(v) for k,v in expected.items()}
        print("all injected fields checked by id and value",sorted((k,len(v)) for k,v in seen.items()))
    return both


if __name__=="__main__":
    folder,=Path(sys.argv[1]).glob("tmp*")
    lines=Path(sys.argv[2]).read_text().splitlines()
    expected=ast.literal_eval(next(row for row in lines if row.startswith("injected: ")).split(": ",1)[1])
    print("PyArrow",pa.__version__)
    inspect(folder/"fits",None,expected)
    ref=inspect(folder/"native",None,expected)
    for case in ["evolved","strict",*(d.name for d in sorted(folder.glob("overlapped-*")))]:
        inspect(folder/case,ref,expected)
    print("all injection scenarios agree on relative paths and SHA-256 across both sets")
