"""Local inputs only. Replace the older pull and redirect hard-coded paths to scratch."""
import contextlib, importlib, io, os, runpy, shutil, sys, tempfile
from pathlib import Path
from unittest.mock import patch

for k in list(os.environ):
    if k.startswith("WIKIDATA_"):del os.environ[k]
os.environ["HF_HUB_OFFLINE"]="1"
import polars as pl
from wikidata import config as c
from wikidata import pull
from wikidata.pull import _hf_dl_subdir
proc=importlib.import_module("wikidata.process")
ROOT=Path(__file__).resolve().parents[3]
S=ROOT/"scripts"
D=S/"debugging"
from archival_tools import rows

def report(fn):
    with contextlib.redirect_stdout(io.StringIO()) as file:
        fn()
    return file.getvalue()

def eta():
    mod=runpy.run_path(str(S/"eta.py"))
    run=mod["main"]
    folder=Path("survey")
    folder.mkdir()
    run.__globals__["AUDIT_DIR"]=folder
    assert "No audit" in report(run)
    def mark(tbl,num,t):
        f=folder/tbl/f"chunk_{num}.parquet"
        f.parent.mkdir(exist_ok=True)
        f.touch()
        os.utime(f,(t,t))
    mark("a",0,10)
    mark("b",0,100)
    mark("a",2,1800)
    mark("b",2,3610)
    # No chunk 1. There are incomplete later tables for chunk 0.
    mark("c",0,4000)
    got=report(run)
    print(got.strip().replace("\n"," / "))
    s=pl.read_csv(S/"source_size/chunk_totals.csv")["size_gb"]
    assert f"{s[:3].sum():.1f} GB / {s.sum():.1f} GB" in got
    assert "1.00 h" in got and f"{s[3:].sum()/s[:3].sum():.1f} h remaining" in got
    for f in folder.glob("*/chunk_0.parquet"):f.unlink()
    try:run()
    except ValueError:pass
    else:raise AssertionError
    mark("a","0-00000-of-00546",10)
    try:run()
    except AttributeError:pass
    else:raise AssertionError
    print("legacy eta counts the missing middle chunk. No 0 => ValueError; hyphen suffix => AttributeError")


def profiles():
    p=runpy.run_path(str(S/"profile_chunk.py"))["main"]
    p.__globals__["REAL_DATA_DIR"]=Path("sources").resolve()
    real=_hf_dl_subdir(Path("sources"),repo_id=c.REPO_ID)/"data"
    real.mkdir(parents=True)
    calls=[]
    def substitute(**kw):
        calls.append(kw)
        for k in ["data_dir","state_dir","output_dir"]:
            path=kw[k]
            assert path.is_dir() and path!=Path("sources").resolve()
        src=next(kw["data_dir"].rglob("*.parquet"))
        assert src.read_bytes()==b"sample" and not src.samefile(real/src.name)
        src.unlink()
    p.__globals__["process"]=substitute
    with patch.object(sys,"argv",["profile"]):
        assert "188" in report(p) and not calls
        (real/"chunk_188.parquet").write_bytes(b"sample")
        report(p)
        assert len(calls)==1 and calls[0]["chunk_idx"]==188
    assert (real/"chunk_188.parquet").read_bytes()==b"sample"
    print("top-level profile default 188; copied input, scratch state/output; process takes quarantine root from config")
    q=runpy.run_path(str(D/"profile_chunk.py"))["main"]
    seen=[]
    def copy_in(**kw):
        seen.append(kw["chunk_idx"])
        path=_hf_dl_subdir(kw["root_data_dir"],repo_id=kw["repo_id"])/"data/chunk_3.parquet"
        path.parent.mkdir(parents=True)
        pl.DataFrame({"id":["Q3"],"labels":['{"en":"a"}']}).write_parquet(path)
    q.__globals__["pull_chunk"]=copy_in
    try:report(q)
    except AttributeError as err:
        assert "'NoneType'" in str(err) and "'lazy'" in str(err),err
    else:raise AssertionError
    assert seen==[3] and Path("misc/profile_chunk/results/labels/chunk_3.parquet").is_file()
    print("debugging profile asks for 3, then .lazy() on None after writing labels")
    src=Path("single.parquet")
    out=Path("descriptions.parquet")
    pl.DataFrame({"id":["Q3"],"descriptions":['{"en":"a"}']}).write_parquet(src)
    def call():
        return proc.normalise_map_direct(src,out,key="descriptions")
    with contextlib.redirect_stdout(io.StringIO()):
        assert call() is None and out.is_file()
    try:proc.normalise_map_direct(src,out,key="aliases",lor=True)
    except TypeError as err:assert "lor" in str(err)
    else:raise AssertionError
    print("map writer returns None; debug_aliases lor=True rejected")


def bisector():
    p=Path("data/huggingface_hub/philippesaade/wikidata/data/chunk_2.parquet")
    p.parent.mkdir(parents=True)
    pl.DataFrame(rows()).write_parquet(p)
    with contextlib.redirect_stdout(io.StringIO()):
        v=runpy.run_path(str(D/"bisect_lookup.py"))
    assert Path("lookup_chunk_2.parquet").exists() and v["lk"].height==4 and not v["bad"]
    bisect=v["bisect"]
    bisect.__globals__["ok"]=lambda idx:not ({0,3}<=set(idx))
    bisect([0,1,2,3])
    assert not v["bad"]
    bisect.__globals__["ok"]=lambda idx:3 not in idx
    bisect([0,1,2,3])
    assert v["bad"]==[3]
    print("bisect_lookup synthetic 4 rows ok; injected pair fault missed; singleton 3 found")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp),\
         patch.object(pull,"pull_chunk",side_effect=AssertionError("no real pull")):
        eta()
        profiles()
        bisector()
