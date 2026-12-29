"""Run from the isolated demos.py copy. No model, server, browser, Hub or external requests."""
import contextlib, io, sys, os, json, re, shlex, hashlib, tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from inventory import ROOT,HERE

def no_network(event,args):
    if event in ('socket.getaddrinfo','socket.connect','socket.bind'):
        raise AssertionError(event)
sys.addaudithook(no_network)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
from embedding_atlas import cli
import duckdb
import pyarrow.parquet as pq
import pyarrow as pa
from click.testing import CliRunner
assert cli.__version__=='0.24.0' and duckdb.__version__=='1.5.5'
p,=[p for p in tomllib.loads((ROOT/'uv.lock').read_text())['package'] if p['name']=='embedding-atlas']
assert p['version']==cli.__version__
wheel=Path(sys.argv[1])
assert 'sha256:'+hashlib.sha256(wheel.read_bytes()).hexdigest()==p['wheels'][0]['hash']
print('Atlas',cli.__version__,p['wheels'][0]['hash'],'DuckDB',duckdb.__version__)
duckdb.sql('SET threads=2')
examples=re.findall(r'^```sh\n(.*?)^```$',(HERE/'drafts/demos/README.md').read_text(),re.M|re.S)
files=sorted(Path('demos').glob('*_view.sh'))
assert len(examples)==2 and len(files)==3
assert sorted(examples[1].splitlines())==['uv run --frozen --group emb bash '+str(p) for p in files]
runner=CliRunner()
for f in files:
    lines=[line for line in f.read_text().splitlines() if not line.startswith('#')]
    exe,*args=shlex.split('\n'.join(lines).replace('\\\n',' '))
    assert exe=='embedding-atlas'
    with cli.main.make_context(exe,args.copy()) as ctx:
        opts=ctx.params
        assert opts['text']=='text' and opts['umap_random_state']==0
        assert opts['host']=='localhost' and opts['enable_projection']
    # Load the actual exported file and run the driver's actual SQL.
    with contextlib.redirect_stdout(io.StringIO()):
        result=cli.load_datasets(opts['inputs'],query=opts['query'])
    feature=opts['features']
    assert feature in result and 'text' in result
    core='core' in f.name
    assert len(result)==int(not core)
    if 'formulas' in f.name:
        assert result.field[0]==result.fields[0][0]
    if core:
        # Two rows, on opposite sides of the threshold. Same display name.
        path,=opts['inputs']
        original=pq.read_table(path)
        r=original.to_pylist()[0]
        control=pa.Table.from_pylist([r|dict(n_outlets=k,id='Q'+str(k)) for k in (4,5)],schema=original.schema)
        pq.write_table(control,path)
        with contextlib.redirect_stdout(io.StringIO()):
            alt=cli.load_datasets(opts['inputs'],query=opts['query'])
        assert alt['id'].tolist()==['Q5'] and list(alt.outlet_list.iloc[0])==['Outlet']
        print('same single displayed outlet, 4 vs 5 property ids → Q5 only')
    with TemporaryDirectory() as d:
        out=Path(d)/'local'
        r=runner.invoke(cli.main,args+['--disable-projection','--export-application',str(out)])
        if r.exception:raise r.exception
        assert (out/'index.html').exists()
        meta=json.loads((out/'data/metadata.json').read_text())
        assert feature in json.dumps(meta)
        print(f.name,'query rows on original fixture',len(result),'features',feature,'offline static export OK')
    if core:pq.write_table(original,path)
