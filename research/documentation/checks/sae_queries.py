"""Execute the original and draft queries on Parquet written by publish.py."""
from pathlib import Path
import sys,os,contextlib,tempfile,io,math,re,yaml
from collections import defaultdict
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import duckdb,pyarrow as pa,pyarrow.parquet as pq
HERE=Path(__file__).resolve().parents[1]
p=Path('sae/dataset_card.md')
old=(HERE.parents[1]/p).read_text()
new=(HERE/'drafts'/p).read_text()
folder=Path(sys.argv[1]).resolve()/'sae/output/fixture/publish'
con=duckdb.connect(config=dict(threads=2,enable_external_access=True))
print('DuckDB',duckdb.__version__,'PyArrow',pa.__version__)
def fences(text,lang='sql'):
    return re.findall(r'^\x60{3}'+lang+r'\n(.*?)^\x60{3}',text,re.M|re.S)
def from_python(code):
    g={}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code,g)
    g['con'].close()
    return g['rows']
with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
    Path('v0').symlink_to(folder)
    assert yaml.safe_load(new.split('---')[1])['configs']==yaml.safe_load(old.split('---')[1])['configs']
    for cfg in yaml.safe_load(new.split('---')[1])['configs']:
        assert Path(cfg['data_files']).is_file()
    for f in folder.glob('*.parquet'):
        body=new.split('## Schema')[1].split('## Queries')[0]
        if f.stem in ('members','classes'):
            part='\n'.join(line for line in body.splitlines() if line.startswith('| '+f.stem+' |'))
        else:part=body.split('### '+f.stem+'\n')[1].split('\n### ')[0]
        assert all('\x60'+k+'\x60' in part for k in pq.read_schema(f).names),f.name
    print('Six front-matter configs and seven writer field lists checked')
    a,b,_=fences(old)[0].replace('hf://datasets/permutans/wikidata-id-matryoshka-sae-features/','').split(';')
    assert con.execute(a).fetchall()
    try:con.execute(b).fetchall()
    except duckdb.Error as e:
        assert 'BYTE_STREAM_SPLIT' in str(e)
        print('original postings query rejected:',str(e))
    else:raise AssertionError('recheck native integer support')
    features,full=fences(new)
    approx=fences(new,'python')[0]
    item={r['id']:r for r in pq.read_table(folder/'items.parquet').to_pylist() if r['id'].startswith('Q') and r['norm']>0}
    act={i:{f:w/r['norm'] for f,w in zip(r['features'],r['weights'])} for i,r in item.items()}
    quant=defaultdict(dict)
    for r in pq.read_table(folder/'postings.parquet').to_pylist():
        quant['Q'+str(r['id'])][r['feature']]=r['unit16']/65535
    for q in ('Q846780',max(act,key=lambda x:len(act[x]))):
        def fill(sql):return sql.replace('846780',q[1:])
        assert len(con.execute(fill(features)).fetchall())==len(act[q])
        rows=con.execute(fill(full)).fetchall()
        scores={k:sum(act[q].get(f,0)*w for f,w in c.items()) for k,c in act.items() if k!=q and c.keys()&act[q].keys()}
        by=sorted(scores,key=lambda k:(-scores[k],k))[:20]
        assert [k for k,v in rows]==by and all(abs(v-scores[k])<1e-7 for k,v in rows)
        for limit in (8,None):
            seed=sorted(act[q],key=lambda f:(-act[q][f],f))[:limit]
            rows=from_python(fill(approx if limit else approx.replace('LIMIT 8','')))
            want={k:sum(act[q][f]*c.get(f,0) for f in seed) for k,c in quant.items() if k!=q and c.keys()&set(seed)}
            assert [k for k,v in rows]==sorted(want,key=lambda k:(-want[k],int(k[1:])))[:20]
            assert all(abs(want[k]-v)<1e-7 for k,v in rows)
            diff=max(abs(want[k]-scores[k]) for k in want)
            if limit is None:assert diff<math.sqrt(len(seed))/65535
            print(q,len(act[q]),'features, postings terms',len(seed),'eligible',len(want),'max absolute change from full',round(diff,6))
    print('Full SQL and registered Arrow postings agree with independent joins on all printed neighbours')
