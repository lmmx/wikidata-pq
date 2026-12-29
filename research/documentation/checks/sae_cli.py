"""Use the scratch copy from sae_run.py --draft. No trained weights except the synthetic model."""
from pathlib import Path
import argparse,ast,contextlib,io,os,runpy,sys,shlex,tempfile,json,math
from unittest.mock import patch
from inventory import HERE,ROOT
import pyarrow.parquet as pq
import polars as pl
import numpy as np
root=Path(sys.argv[1]).resolve()
assert ROOT not in root.parents
sys.path.insert(0,str(root/'sae'))
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='2')
import torch

class Parsed(Exception):pass
def parse_examples():
    parse=argparse.ArgumentParser.parse_args
    for module in ('id_sets','train','export','neighbours','publish'):
        script=root/'sae'/(module+'.py')
        doc=ast.get_docstring(ast.parse(script.read_text()),clean=False)
        commands=[shlex.split(s.strip()) for s in doc.splitlines() if s.strip().startswith(('python sae/','uv run --group sae'))]
        def checkpoint(parser,*args,**kw):
            if parser.description!=doc.splitlines()[0]:
                return parse(parser,*args,**kw)
            text=parser.format_help()
            assert doc.splitlines()[0][:25] in ' '.join(text.split())
            cases=[]
            for words in commands:
                k=words.index('python')
                assert words[k+1]=='sae/'+module+'.py'
                parsed=parse(parser,words[k+2:])
                cases.append(vars(parsed))
            if module=='train':
                assert (cases[0]['alpha'],cases[0]['samples'],cases[0]['k'])==(.75,200e6,8)
                assert cases[1]['samples']==300e6 and cases[1]['alpha']==1
            if module=='publish':assert 'times slower' not in text and cases[0]['postings']==0
            assert cases
            print(module,'help and parser cases',len(cases))
            raise Parsed
        with patch.object(argparse.ArgumentParser,'parse_args',checkpoint):
            try:runpy.run_path(str(script),run_name='__main__')
            except Parsed:pass
            else:raise AssertionError(module)

def execute(script,*args):
    path=root/'sae'/f'{script}.py'
    with patch.object(sys,'argv',[str(path),*map(str,args)]),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        runpy.run_path(str(path),run_name='__main__')

def actual(base):
    F=root/'sae/output/fixture'
    I=root/'sae/output/releases/20990101'
    data=root/'releases/20990101/hub'
    D=base/'empty'
    D.mkdir()
    common=['--data',data,'--properties',I/'id_properties.parquet']
    model=F/'sae/trainer_0/ae.pt'
    execute('export',*common,'--out',D,'--model',model,'--sets',I/'id_sets.parquet',
            '--no-items','--device','cpu','--top',1)
    assert not (D/'codes.parquet').exists()
    frame=pl.read_parquet(D/'features.parquet')
    assert frame.height==64 and frame['examples'].null_count()==64
    print('--no-items without codes still writes feature rows, null examples')
    out=base/'limit'
    execute('publish',*common,'--sae',F,'--out',out,'--postings','1')
    posts=pq.read_table(out/'postings.parquet').to_pylist()
    best={r['feature']:r['strongest'][0] for r in pq.read_table(F/'publish/features.parquet').to_pylist() if r['strongest']}
    assert len(posts)==len(best)
    assert {p['feature']:'Q'+str(p['id']) for p in posts}==best
    print('--postings 1 retained the first strongest Q id of each of',len(best),'features')
    # Toy negative control. An empty held pool can leave a model despite final failure.
    small=base/'small.parquet'
    pq.write_table(pq.read_table(I/'id_sets.parquet').slice(0,10),small)
    assert not np.any(np.random.default_rng(0).random(10)<.01)
    def train(steps,folder):
        execute('train','--sets',small,'--properties',I/'id_properties.parquet','--out',base/folder,
            '--device','cpu','--batch','32','--samples',str(32*steps),'--k','4','--show','0','--groups','8','8','16','32')
    for steps in 10,1251:
        try:train(steps,'tiny')
        except AssertionError as exc:assert 'decay_start' in str(exc),exc
        else:raise AssertionError('expected short schedule failure')
    print('10 and 1,251 steps rejected before training. 1,252 clears the schedule guard.')
    try:train(1252,'short')
    except RuntimeError as exc:
        assert 'multinomial' in str(exc) or 'probability' in str(exc) or 'category' in str(exc),exc
        assert (base/'short/trainer_0/ae.pt').exists()
        print('10 sets, seed 0, no held-out set. Model written, held sample then fails:',str(exc))
    else:raise AssertionError('expected empty held pool failure')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        parse_examples()
        actual(Path(tmp))
