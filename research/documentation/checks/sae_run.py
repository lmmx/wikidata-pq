"""Train a small CPU model from artificial statements. No upload. Use an empty external directory."""
from pathlib import Path
import os, sys, shutil, random, subprocess, json, itertools
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
HERE=Path(__file__).resolve().parents[1]
BASE=HERE.parents[1]
root=Path(sys.argv[1]).resolve()
assert BASE not in root.parents and root!=BASE and not root.exists()
root.mkdir()
(src:=root/'sae').mkdir()
for p in (BASE/'sae').iterdir():
    if p.suffix in ('.py','.sh','.json','.md') and p.name not in ('upload.sh','default.sh'):shutil.copy(p,src)
(root/'demos').mkdir()
shutil.copy(BASE/'demos/classes.py',root/'demos')
draft='--draft' in sys.argv
if draft:
    from propose import help_text
    for p,s in help_text(['help_sae','help_demos']).edits.items():
        if (root/p).exists():(root/p).write_text(s)
    print('Proposed help in scratch. Count minibatch draws with a delegating observer.')
os.chdir(root)
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='2')
for var in ('DATA','RUN','RELEASE','dir'):
    os.environ.pop(var,None)
os.environ.update(PYTHON=sys.executable,RELEASE='20990101',RUN='fixture')
data=root/'releases/20990101/hub'
identifiers=[f'P{i}' for i in range(1000,1014)]+['P2812','P4215']
def save(table,key,rows):
    d=data/table/key
    d.mkdir(exist_ok=True,parents=True)
    pl.DataFrame(rows,infer_schema_length=None).sort('id',maintain_order=True).write_parquet(d/'part-0-of-1.parquet')
rows=[]
def add(i,p,target=None,dt='external-id',rank='normal'):
    rows.append(dict(id=i,property=p,datavalue={'id':target},datatype=dt,rank=rank,snaktype='novalue' if i=='Q2' and p=='P4215' else 'value'))
rng=random.Random(42)
qids=[f'Q{i}' for i in range(1,1901)]+['Q846780','P31']
for i in qids:
    props=rng.sample(identifiers,rng.randint(2,9))
    if i=='Q846780':props=['P2812','P4215','P1001','P1002','P1003']
    if i=='Q2':props=['P2812','P4215']
    for p in props:add(i,p)
    if i=='Q2':
        add(i,'P2812')
        add(i,'P1011',rank='deprecated')
    if i=='Q3':add(i,'P279','Q9001','wikibase-item')
    else:
        add(i,'P31','Q9001','wikibase-item')
        if i=='Q4':
            add(i,'P279','Q9001','wikibase-item')
            add(i,'P279','Q9998','wikibase-item')
add('Q9001','P279','Q9002','wikibase-item')
add('Q9002','P279','Q9001','wikibase-item')
add('Q9001','P279','Q9003','wikibase-item','deprecated')
add('Q19444','P1001')
add('Q19444','P7777')
save('claims','all',rows)
names={'Q846780':'Signal example','Q3':'Three','Q9001':'Test class','Q9002':'Second class','Q19444':'Thin case'}
for lang in ('en','mul','de','it'):
    use=qids+identifiers+['Q9001','Q9002','Q19444']
    save('labels',lang,[dict(id=i,language=lang,value=names.get(i,'Name '+i)+(f' {lang}' if lang!='en' else '')) for i in use if i!='Q6' and (i!='Q7' or lang in ('it','de')) and (i!='Q8' or lang=='it')])
save('descriptions','en',[dict(id=i,language='en',value='test subject') for i in use])
save('aliases','en',[dict(id='Q846780',language='en',value=v) for v in ['Spectral','spectral','signal example','Discrete']])
save('links','enwiki',[dict(id=i,site='enwiki',title='page') for i in qids])
def invoke(name,args=(),fail=None,**kw):
    with open(root/(name+('-negative' if fail else '')+'.log'),'w') as f:
        p=subprocess.run(['bash','sae/'+name+'.sh',*args],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,**kw),timeout=240)
    if fail:
        assert p.returncode!=0 and fail in Path(name+'-negative.log').read_text()
        print('rejected',name,fail,flush=True)
    elif p.returncode:raise RuntimeError((name,p.returncode,Path(name+'.log').read_text()[-1250:]))
    else:print(name,'ok',flush=True)
invoke('id_sets')
inputs=src/'output/releases/20990101'
kept=pl.read_parquet(inputs/'id_properties.parquet')
assert set(kept['property'])==set(identifiers)
assert pl.read_parquet(inputs/'id_sets.parquet')['items'].sum()==len(qids)
# The order of equally valid map/reduce results varies between runs.
# Fix the input order before training so the seeded mask tests the same sets.
f=inputs/'id_sets.parquet'
t=pq.read_table(f)
pq.write_table(pa.Table.from_pylist(sorted(t.to_pylist(),key=lambda r:r['set']),schema=t.schema),f)
print('Fixed held-out mask input by sorting synthetic sets before training',flush=True)
invoke('train',['--groups','8','8','16','32','--k','4','--samples','52000','--batch','32','--show','5','--device','cpu'],
       PYTHON=sys.executable+(' '+str(HERE/'checks/train_observe.py') if draft else ''))
if draft:
    counted=json.loads((root/'draws.json').read_text())
    assert counted=={'training':1626,'held':25},counted
    print('1625 updates requested. Counted 1626 batch draws before termination and 25 on the held-out pool.')
out=src/'output/fixture'
assert (out/'release').read_text().strip()=='20990101'
assert json.loads((out/'sae/run.json').read_text())['groups']==[8,8,16,32]
invoke('train',fail='already has a model')
invoke('export',fail='was trained on release',RELEASE='20991231')
del os.environ['RELEASE']
invoke('export',['--device','cpu','--top','3'])
invoke('neighbours',['Q846780','--top','10'])
invoke('publish')
print('Small CLI run, 16 inputs, 64 features, 1625 CPU training steps. Artificial data, no comparison with v0/v1.')
