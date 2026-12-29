"""No service imports for file listings or CLI version switches. Temporary files only."""
import contextlib, csv, inspect, io, json, os, re, runpy, shutil, subprocess, sys, tempfile
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1", UV_OFFLINE="1")
for k in list(os.environ):
    if k.startswith("WIKIDATA_"):
        del os.environ[k]
import polars as pl
import polars_genson as pg

ROOT=Path(__file__).resolve().parents[3]
M=ROOT/"misc"
S=ROOT/"scripts"
DATA=Path("data/huggingface_hub/philippesaade/wikidata/data")
NAME="chunk_0-00004-of-00546.parquet"


def saved_listing():
    # Supply plain records instead of importing the Hub module.
    old=S/"source_size/old"
    with (old/"full_file_sizes.csv").open() as f:
        records=[NS(path="data/"+r["filename"],size=int(r["size"])) for r in csv.DictReader(f)]
    for case in ("old","single"):
        if case=="single":
            with (S/"source_size/chunk_totals.csv").open() as f:
                records=[NS(path=f'data/chunk_{r["chunk_index"]}.parquet',size=int(r["size_bytes"]))
                         for r in csv.DictReader(f)]
        def listing(**kw):
            assert kw==dict(repo_id="philippesaade/wikidata",path_in_repo="data",repo_type="dataset")
            return records+[NS(path="data/subdir"),NS(path="data/README",size=1)]
        fake=NS(HfApi=lambda:NS(list_repo_tree=listing))
        with patch.dict(sys.modules,{"huggingface_hub":fake}), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(S/"calculate_chunk_sizes.py"))
        out=Path("source_size")
        details=pl.read_csv(out/"full_file_sizes.csv")
        totals=pl.read_csv(out/"chunk_totals.csv")
        if case=="old":
            for table,name in [(details,"full_file_sizes.csv"),(totals,"chunk_totals.csv")]:
                saved=pl.read_csv(old/name)
                assert table.equals(saved)
            print("split filenames",details.height,"rows,",totals.height,"totals, CSV values all recovered")
        else:
            assert totals.height==len(records)==7449
            assert totals["chunk_index"].dtype==pl.String
            assert totals["chunk_index"][:3].to_list()==["0.parquet","1.parquet","10.parquet"]
            assert set(totals["file_count"].to_list())=={1}
            print("single filenames",totals.columns,"first keys",totals["chunk_index"][:3].to_list(),
                  "vs recorded",pl.read_csv(S/"source_size/chunk_totals.csv").columns)


def rows():
    for i in range(8):
        p="P31" if i%2==0 else "P279"
        v="Q5" if i%2==0 else "Q6"
        label="human" if i%2==0 else "six"
        snak={"property":p,"property-labels":{"en":p,"de":"D"+p},"datatype":"wikibase-item",
              "datavalue":{"id":v,"labels":{"en":label,"de":"D"+label}}}
        yield {"id":f"Q{i+10}","claims":json.dumps({p:[{"mainsnak":snak,"rank":"normal"}]})}


def tools():
    from importlib.metadata import version
    print("version",version("polars-genson"))
    assert "extract_invariants" in inspect.signature(pg.normalise_from_parquet).parameters
    DATA.mkdir(parents=True)
    pl.DataFrame(rows()).write_parquet(DATA/NAME)
    Path("misc").mkdir()
    Path("src").symlink_to(ROOT/"src")
    for p in M.glob("bench_*.py"):
        shutil.copyfile(p,"misc/"+p.name)
    def run(name, *args):
        cp=subprocess.run([sys.executable,"misc/bench_"+name+".py",*args],text=True,capture_output=True,
                          timeout=60)
        assert cp.returncode==0,(cp.stdout,cp.stderr[-400:])
        return cp.stdout
    # Actual small workers in isolated directories. No experiments on real processes.
    output=run("extract_invariants","--keep","kept")
    print(*(line for line in output.splitlines() if "dtype" in line or "FAILED" in line),sep="\n")
    full, extract, lookup = (pl.read_parquet("kept/"+s+".parquet") for s in ("full","extract","lookup"))
    print("extract test",full.shape,extract.shape,lookup.shape,
          "lookup counts",sorted(lookup.group_by("field").len().rows()))
    assert full.height==extract.height==8 and lookup.height==4
    assert sorted(lookup.group_by("field").len().rows())==[("labels",2),("property-labels",2)]
    assert "dtype matches (full minus label fields): False" in output
    print("parsed",full.schema["claims"],extract.schema["claims"])
    def strip_labels(dtype):
        if isinstance(dtype,pl.Struct):
            return pl.Struct({f.name:strip_labels(f.dtype) for f in dtype.fields
                              if f.name not in {"labels","property-labels","unit-labels"}})
        if isinstance(dtype,pl.List):
            return pl.List(strip_labels(dtype.inner))
        if isinstance(dtype,pl.Map):
            return pl.Map(dtype.key,strip_labels(dtype.value))
        return dtype
    assert strip_labels(full.schema["claims"])==extract.schema["claims"]
    lookup_rows={(f,k):json.loads(v) for f,k,v in lookup.select("field","key","value").rows()}
    def restore(look):
        rows=extract.to_dicts()
        for row in rows:
            for values in row["claims"]["claims"].values():
                for s in values:
                    m=s["mainsnak"]
                    m["property-labels"]=look["property-labels",m["property"]]
                    d=m["datavalue"]
                    d["labels"]=look["labels",d["id"]]
        return rows
    assert restore(lookup_rows)==full.to_dicts()
    assert restore(lookup_rows | {("labels","Q5"):{"en":"changed"}})!=full.to_dicts()
    print("Map-aware subtraction and lookup restoration both pass, one changed value detected")
    result=run("claims_step","--keep","decoded","chunk_0-00004")
    print("claims_step", "failed" if "FAILED" in result else "finished")
    assert "FAILED" not in result,result[-500:]
    decoded=pl.read_parquet(Path("decoded")/NAME)
    print("old decoded fields",decoded.columns,"rows",len(decoded))
    assert decoded.columns==["claims"] and len(decoded)==8
    # Preserve the documented shape but observe a broken worker on a bad column.
    pl.DataFrame({"id":["Q4"]}).write_parquet(DATA/NAME)
    for name in ["claims_step","extract_invariants"]:
        output=run(name,"chunk_0-00004")
        assert "FAILED" in output
        print(name,"parent exit 0 after reported worker failure")
    entries=[]
    def capture(argv,**kw):
        assert argv[0:2]==["uv","run"]
        entries.append(argv[argv.index("polars")+2])
        return NS(returncode=1,stdout="",stderr="offline test")
    with patch.object(subprocess,"run",capture),patch.object(sys,"argv",["versions"]),contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path("misc/bench_genson_versions.py")
    print("recorded, never launched",entries)
    assert entries==["polars-genson=="+v for v in ("0.7.4","0.7.5","0.7.6")]


def minimiser(tmp):
    mod=runpy.run_path(str(M/"ddmin_schema.py"))
    frame=pl.DataFrame({"claims":list(map(str,range(8)))})
    # Failure needs either the first row or both rows 4 and 5.
    counts=set()
    def stub(argv,**kw):
        assert argv[0]=="genson-cli"
        counts.add(argv[argv.index("--max-builders")+1])
        indices=set(map(int, Path(argv[-1]).read_text().splitlines()))
        schema={"properties":{"P1":{}}} if 0 in indices or {4,5}<=indices else {"additionalProperties":{}}
        return NS(stdout=json.dumps({"properties":{"claims":schema}}),returncode=0)
    with patch.object(subprocess,"run",stub),patch.object(tempfile,"tempdir",tmp),contextlib.redirect_stdout(io.StringIO()):
        failure=mod["ddmin_range"](frame,0,8)
        subset=mod["ddmin_subset"](frame,list(range(8)))
        assert not mod["test_range"](frame,0,1)
    assert failure==(4,6) and subset==[4,5] and counts=={"100","1000"}
    print("monotone failing range",failure,"subset",subset,"also fails [0], CLI builder limits",sorted(counts))
    def check(out):
        with patch.object(subprocess,"run",return_value=NS(stdout=out,returncode=1)),patch.object(tempfile,"tempdir",tmp):
            return mod["test_range"](frame,0,1)
    assert check('{"another":{"additionalProperties":true}}') and not check('')
    print("unrelated additionalProperties accepted, invalid output treated as reproducing a failure")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        saved_listing()
        tools()
        minimiser(tmp)
