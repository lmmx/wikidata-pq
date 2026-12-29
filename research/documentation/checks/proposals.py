"""Exercise real text-path discovery, log order and retries on synthetic local chunks."""
import contextlib, io, json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
for k in list(os.environ):
    if k.startswith("WIKIDATA_"): del os.environ[k]
os.environ.update(HF_HUB_OFFLINE="1",WIKIDATA_RELEASE="20261012")
import polars as pl
import pyarrow.parquet as pq
from wikidata import dump, process, release_schema as rs, schema_evolution as se
from seed import item,line

def fresh(path):
    assert rs.CLAIMS_AVRO
    return rs.ReleaseSchema("claims",rs.claims_schema,rs.CLAIMS_AVRO,rs._claims_write_schema,directory=path/"schema")


@contextlib.contextmanager
def case(name,mode):
    path=Path(name)
    path.mkdir()
    obj=fresh(path)
    with patch.object(rs,"CLAIMS",obj),patch.object(rs,"MODE",mode):
        yield obj


def table(s,changes,i=0):
    v=item(i+1)
    v["claims"]["P31"][0]["mainsnak"].update(changes)
    frame,*_=dump.reshape([line(v)])
    d=s.dir.parent
    f=d/f"chunk_{i}.parquet"
    frame.write_parquet(f)
    with contextlib.redirect_stdout(io.StringIO()):
        assert rs.CLAIMS is s
        path=process.normalise_claims_direct(f,d/f"out-{i}.parquet",d/f"lookup-{i}.parquet",d/f"q-{i}.parquet",1)
    pf=pq.ParquetFile(path)
    assert pf.schema_arrow.equals(pq.read_schema(path),check_metadata=True)
    raw=pf.read()
    assert not raw.schema.metadata
    assert not pf.metadata.metadata.get(rs.VERSION_KEY)
    return raw,pf.schema_arrow


@contextlib.contextmanager
def problem(kind,msg):
    try:yield
    except kind as ex:
        assert msg in str(ex),(type(ex),str(ex)[:400])
    else:raise AssertionError(f"did not see {kind}: {msg}")


def offer(s,changes,i=0):
    with problem(rs.SchemaHalt,"proposed"):
        table(s,changes,i)


def boolean():
    # Ordinary additions work. Vary the type, holding the entire entity fixed.
    for i,value in enumerate(("yes", 1, 0.25, None)):
        with case(f"good-{i}","auto") as s:
            out,on_disk=table(s,{"audit_probe":value})
            assert out.num_rows==1 and out.to_pylist()[0]["audit_probe"]==value
            assert rs.version_of(on_disk)==s.latest()==1
            assert (s.dir/"claims.avsc").read_text().strip()==s.avro(1)
    print("true text path kept String, Int64, Float64 and Null fields in four fresh version-1 files")
    print("schema_arrow and read_schema have the tag. ParquetFile.read().schema and plain footer keys do not")
    for mode in ("auto","strict"):
        with case("boolean-"+mode,mode) as s:
            changes={"audit_probe":True}
            if mode=="strict":
                offer(s,changes)
                assert s.latest()==0 and s.log()["pending"][0]["changes"][0]["dtype"]=="Boolean"
                with problem(ValueError,"Boolean, with no Avro type"):s.accept()
            else:
                with problem(ValueError,"Boolean, with no Avro type"):table(s,changes)
            v=json.loads(s.path.read_text())
            assert len(v["versions"])==1 and not v["pending"]
            assert v["versions"][0]["changes"][0]["dtype"]=="Boolean"
            assert not (s.dir/"claims.avsc").exists()
            assert not list(s.dir.parent.glob("out-*"))
            other=fresh(s.dir.parent)
            with patch.object(rs,"CLAIMS",other):
                assert other.latest()==1
                with problem(ValueError,"Boolean, with no Avro type"):other.avro(1)
                # No dependency on the boolean being present on the retry.
                with problem(ValueError,"Boolean, with no Avro type"):table(other,{},i=2)
            print(mode,"new Boolean: version 1 on disk, no pending changes or avsc, "
                  "no output, fresh reader fails deriving v1 even for a normal text part")
    with case("old-avro","auto") as s:
        table(s,{"ordinary":"old"})
        previous=(s.dir/"claims.avsc").read_text()
        with problem(ValueError,"Boolean, with no Avro type"):table(s,{"audit_probe":False},1)
        assert s.latest()==2 and (s.dir/"claims.avsc").read_text()==previous
        print("second-version failure leaves version-1 Avro beside version-2 log")

def strict():
    expected=[]
    for order in ("az","za"):
        with case("two-fields-"+order,"strict") as s:
            for i,k in enumerate(order):
                offer(s,{k:"new"},i)
            with problem(rs.SchemaHalt,"pending"):s.frozen()
            assert not s.log()["frozen"]
            assert len(s.log()["pending"])==2 and s.accept()==1
            out,_=table(s,{"a":"first","z":"last"},3)
            assert out.to_pylist()[0]["z"]=="last" and out.to_pylist()[0]["a"]=="first"
            expected.append(s.schema(1))
        x=lambda k:{"audit_probe":{"mainsnak":{k:k}}}
        # A synthetic record under the new field. The name mainsnak makes
        # genson infer a record rather than a map for these two inputs.
        with case("together-"+order,"strict") as s:
            offer(s,{"audit_probe":None})
            assert s.accept()==1
            for i,k in enumerate(order,1):offer(s,x(k),i)
            before=s.path.read_bytes()
            assert len(s.log()["pending"])==2
            saved=[]
            real=se.merge_changes
            def seen(changes):
                result=real(changes)
                saved.append(([(c["op"],c["path"][-1]) for c in changes],
                              [(c["op"],c["path"][-1]) for c in result]))
                return result
            with patch.object(se,"merge_changes",seen),problem(ValueError,"no struct at mainsnak"):
                s.accept()
            assert saved==[([("type","audit_probe"),("add",order[1])],
                            [("add",order[1]),("type","audit_probe")])]
            assert s.path.read_bytes()==before and s.latest()==1
            print(order,"accept together",saved[0],"no struct at mainsnak, same pending log")
        with case("one-at-a-time-"+order,"strict") as s:
            offer(s,{"audit_probe":None})
            assert s.accept()==1
            for i,k in enumerate(order,1):
                offer(s,x(k),i)
                assert s.accept()==i+1
            out,on_disk=table(s,{"audit_probe":{"mainsnak":{"z":"z","a":"a"}}},3)
            assert out.to_pylist()[0]["audit_probe"]["mainsnak"]=={"a":"a","z":"z"}
            assert rs.version_of(on_disk)==3
            print(order,"separate discovery with acceptance after each, version 3 includes both fields")
    assert expected[0]==expected[1]
    print("two independent String additions together: equal canonical schema in either order")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        boolean()
        strict()
