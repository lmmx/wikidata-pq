"""Exercise Markdown examples through local mirrors. No network, no Hub calls.
Run with optional datasets/Polars reader environment AFTER catalog.py, in the same scratch dir.
"""
import ast, os, sys, re, io, contextlib, inspect,json
from pathlib import Path
from unittest.mock import patch
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_DATASETS_DISABLE_PROGRESS_BARS='1')
import polars as pl
import pyarrow.parquet as pq
import datasets, huggingface_hub as hf, yaml
HERE=Path(__file__).resolve().parents[1]
WORK=Path(sys.argv[1]).resolve()
DRAFTS=HERE/'drafts'
real_scan,real_load=pl.scan_parquet,datasets.load_dataset
def blocks(text):
    return re.findall(r'^\x60\x60\x60python\n(.*?)^\x60\x60\x60',text,re.S|re.M)
def resolve(repo,revision):
    m=re.fullmatch(r'permutans/wikidata-(scholar-)?([a-z_]+)',repo)
    assert m,(repo,revision)
    md='legacy' if revision=='20260507' else 'scholar' if m[1] else 'dump'
    assert revision in ('20990101','20260507','20260928') and (md!='legacy' or not m[1])
    p=WORK/md/m[2]
    assert p.is_dir(),str(p)
    return p
def scan(uri,*args,**kw):
    if isinstance(uri,str) and uri.startswith('hf://'):
        match=re.fullmatch(r'hf://datasets/([^@]+)@(\d{8})/([^/]+)/\*\.parquet',uri)
        assert match,uri
        p=resolve(match[1],match[2])
        uri=str(p/match[3]/'*.parquet')
        assert list((p/match[3]).glob('*.parquet')),uri
    return real_scan(uri,*args,**kw)
def load(path,name=None,**kw):
    inspect.signature(real_load).bind(path,name,**kw)
    p=resolve(path,kw.pop('revision'))
    assert kw.get('split')=='train'
    if expected:
        assert p==expected,(p,expected)
    return real_load(str(p),name,cache_dir=str(WORK/'reader-cache'),**kw)
def listing(self,repo_id,**kw):
    assert kw['repo_type']=='dataset'
    p=resolve(repo_id,kw['revision'])
    return [str(f.relative_to(p)) for f in p.rglob('*') if f.is_file()]
def execute(code):
    ns={}
    out=[]
    with patch.object(pl,'scan_parquet',side_effect=scan),patch.object(datasets,'load_dataset',side_effect=load),patch.object(hf.HfApi,'list_repo_files',listing),patch('builtins.print',side_effect=lambda *a,**kw:out.append(a)):
        exec(compile(code,'proposed fence','exec'),ns)
    return ns,out
def cards():
    global expected
    for mode in ['legacy','dump','scholar']:
        total=configs=0
        for path in sorted((WORK/mode).glob('*/README.md')):
            expected=path.parent
            t=expected.name
            text=path.read_text()
            metadata=yaml.safe_load(text.split('---')[1])
            patterns={x['config_name']:x['data_files'] for x in metadata['configs']}
            keys={f.parent.name for f in expected.glob('*/*.parquet')}
            assert patterns.keys()==keys|{'all'} and patterns['all']=='*/*.parquet'
            assert all(isinstance(k,str) and list(expected.glob(v)) for k,v in patterns.items())
            configs+=len(patterns)
            assert [x['config_name'] for x in metadata['configs'] if x.get('default')]==['enwiki' if t=='links' else 'all' if t in ('claims','entities') else 'en']
            schema=set(pq.read_schema(next(expected.glob('*/*.parquet'))).names)
            described=set(re.findall(r'^\| \x60([a-z_\-]+)\x60 \|',text.split('## Schema')[1].split('\n##')[0],re.M))
            assert schema==described,(path,schema,described)
            for code in blocks(text):
                ns,out=execute(code)
                assert out,code
                val=out[-1][0]
                if 'from datasets' in code:
                    assert isinstance(val,dict) and set(val)==schema,(t,val)
                else:
                    assert isinstance(val,pl.DataFrame) and val.height>0,(t,code)
                if 'counts' in ns:assert (1,2) in val.select('groups','snaks').rows()
                if 'result' in ns:
                    assert val.filter(pl.col('property')=='P31').height==1
                    if mode!='legacy': assert val.filter(pl.col('property')=='P450')['label'][0] is None
                if 'langs' in ns:assert val.height==1 and val['language'][0]=='en'
                total+=1
        expected=None
        print(mode,total,'executed card examples,',configs,'config patterns and all top-level schema fields checked')
def original():
    baseline=(HERE.parents[1]/'docs/dataset_cards')
    for sub,count in [('',6),('dump',7),('scholar',7)]:
        paths=list((baseline/sub).glob('*.md'))
        assert len(paths)==count
        wrong=[]
        for p in paths:
            for block in blocks(p.read_text()):
                ast.parse(block)
                if 'revision=' in block and 'load_dataset(' in block:
                    repo=re.search(r'load_dataset\("permutans/wikidata-(?:scholar-)?(\w+)"',block)
                    if repo and repo[1]!=p.stem:wrong.append(p.stem)
        print(sub or 'legacy','original cross-table pin examples',','.join(sorted(wrong)) or 'none')
if __name__=='__main__':
    expected=None
    print('datasets',datasets.__version__,'polars',pl.__version__,'huggingface_hub',hf.__version__)
    original()
    cards()
