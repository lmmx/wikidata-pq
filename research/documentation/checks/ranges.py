"""Larger-than-tail Parquet, with a coded exact match after three groups of identical names."""
from pathlib import Path
import sys, os, tempfile, random, subprocess, base64
os.environ['POLARS_MAX_THREADS']='2'
import polars as pl
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'sae'))
from publish import write
rng=random.Random(23)
def rows():
    for j in range(4096):
        label='Signal' if j<2048 else 'Tail'
        yield dict(key=label.lower(),label=label,alias=None,id=f'Q{10000+j}',
                   description=base64.b64encode(rng.randbytes(768)).decode(),
                   wikipedias=4096-j,coded=j==1536)
with tempfile.TemporaryDirectory() as d:
    name=Path(d)/'names.parquet'
    write(pl.DataFrame(rows(),schema_overrides={'alias':pl.String,'wikipedias':pl.UInt16}),name,512,{'key':'DELTA_BYTE_ARRAY'})
    assert name.stat().st_size>3_000_000
    subprocess.run(['node',Path(__file__).with_suffix('.mjs'),name,Path(sys.argv[1]).resolve()],check=True)
