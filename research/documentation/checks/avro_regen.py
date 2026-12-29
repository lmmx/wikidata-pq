"""Check the old completion and run the script in a disposable copy of the pinned source.

Argument is the directory of 11 pinned bench-data chunks. Has no network steps.
"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parents[3]
BASE="d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72"
FILES=Path("src/wikidata/schemas")
SOURCE=Path("scripts/avro_schemas.py")


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def extensions(old,new,where=""):
    # Require every name and existing Avro type to survive exactly at its position.
    if isinstance(old,dict):
        assert old.keys()==new.keys(),where
        for k,x in old.items():
            if k=="fields":
                assert len(x)<=len(new[k])
                for i,f in enumerate(x):
                    yield from extensions(f,new[k][i],where+"."+f["name"])
                for f in new[k][len(x):]:
                    assert isinstance(f["type"],list) and f["type"][0]=="null"
                    name=where+"."+f["name"]
                    yield name
                    if len(f["type"])==2 and isinstance(f["type"][1],dict):
                        child=f["type"][1]
                        if child["type"]=="record":
                            yield from extensions({**child,"fields":[]},child,name)
            else:
                yield from extensions(x,new[k],where+dict(values="{}",items="[]").get(k,""))
    elif isinstance(old,list):
        for a,b in zip(old,new,strict=True):yield from extensions(a,b,where)
    else:
        assert old==new,(where,old,new)


def command(root,*inputs,fail=False):
    assert root.resolve()!=ROOT and (root/FILES).resolve().is_relative_to(root)
    env={k:v for k,v in os.environ.items() if not k.startswith("WIKIDATA_")}
    env.update(WIKIDATA_RELEASE="20261012",HF_HUB_OFFLINE="1",UV_OFFLINE="1",PYTHONPATH=str(root/"src"))
    # Prove the resolved destination, not just the script's location.
    pre='from wikidata.process import SCHEMAS_DIR; print(SCHEMAS_DIR.resolve())'
    assert Path(subprocess.check_output([sys.executable,"-c",pre],cwd=root,env=env,text=True).strip())==(root/FILES)
    cp=subprocess.run([sys.executable,SOURCE,*inputs],cwd=root,env=env,text=True,capture_output=True,timeout=300)
    if fail:
        assert cp.returncode and "descriptions" in cp.stderr,cp.stderr[-500:]
    else:
        assert cp.returncode==0,cp.stderr[-500:]
    return cp.stdout


def main(data):
    files=sorted(data.glob("*.parquet"))
    assert len(files)==11
    pairs={fn.strip("*"):h for h,fn in (l.split() for l in (data/"SHA256SUMS").read_text().splitlines())}
    for f in files:
        with f.open("rb") as stream:assert hashlib.file_digest(stream,"sha256").hexdigest()==pairs[f.name]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp).resolve()
        archive=git("archive",BASE,"src",str(SOURCE))
        subprocess.run(["tar","-xf","-"],cwd=path,input=archive,check=True)
        d=path/FILES
        before={p.name:p.read_bytes() for p in d.glob("*.avsc")}
        name="claims.avsc"
        old=git("show","3b90a63:"+str(FILES/name))
        added=list(extensions(json.loads(old),json.loads(before[name])))
        print("3b90a63 to review base, appended nullable fields",len(added))
        assert len(added)==11 and len(set(added))==11
        print(*added,sep="\n")
        (d/name).write_bytes(old)
        command(path,"--complete")
        assert (d/name).read_bytes()==before[name]
        command(path,"--complete")
        assert (d/name).read_bytes()==before[name]
        print("old schema completes to base bytes; second completion unchanged")
        partial=path/"short.parquet"
        pl.read_parquet(files[0],columns=["id","claims","labels"],n_rows=100).write_parquet(partial)
        for p in d.glob("*.avsc"):p.write_bytes(before[p.name]+b"   ")
        command(path,partial,fail=True)
        changed={p.name for p in d.glob("*.avsc") if p.read_bytes()!=before[p.name]+b"   "}
        assert changed=={"claims.avsc","labels.avsc"},changed
        print("missing descriptions: replaced",sorted(changed),"before failure")
        if "--small" in sys.argv:return
        # Remove the stand-ins so they cannot be used for inference.
        for p in d.glob("*.avsc"):p.unlink()
        command(path,*files)
        assert before=={p.name:p.read_bytes() for p in d.glob("*.avsc")}
        print("regenerated from all 11 chunks in filename order, exact matches")
        for n,value in sorted(before.items()):print(n,len(value),hashlib.sha256(value).hexdigest())


if __name__=="__main__":main(Path(sys.argv[1]).resolve())
