"""Independent reconstruction from an audit-generated CPU state. No pretrained files."""
from pathlib import Path
from collections import Counter,defaultdict
from math import sqrt,log,isclose
import sys, os, json, subprocess,tempfile,re
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',POLARS_MAX_THREADS='2')
import polars as pl
import pyarrow.parquet as pq
import torch
import numpy as np
root=Path(sys.argv[1]).resolve()
d=root/'sae/output/fixture'
folder=d/'publish'
files={f.stem:pq.read_table(f).to_pylist() for f in folder.glob('*.parquet')}
print('CPU-only functional test',torch.__version__,'Polars',pl.__version__)
assert len(files)==7
for name,rows in sorted(files.items()):
    print(name,len(rows),','.join(rows[0]))
for name in ['items','features','names','classes','members','postings']:
    pf=pq.ParquetFile(folder/(name+'.parquet'))
    assert all(pf.metadata.row_group(0).column(i).compression=='ZSTD' for i in range(pf.metadata.num_columns))
raw=pq.read_table(root/'releases/20990101/hub/claims/all/part-0-of-1.parquet').to_pylist()
pairs=defaultdict(set)
for r in raw:
    if r['rank']!='deprecated' and r['datatype']=='external-id':
        pairs[r['id']].add(r['property'])
counts=Counter(p for s in pairs.values() for p in s)
keep=sorted((p for p,n in counts.items() if n>=50),key=lambda p:(-counts[p],p))
assert [r['property'] for r in files['id_properties']]==keep
sets={id:tuple(sorted(keep.index(p) for p in ps if p in keep)) for id,ps in pairs.items()}
sets={id:s for id,s in sets.items() if len(s)>=2}
assert Counter(sets.values())==Counter({tuple(r['set']):r['items'] for r in pq.read_table(root/'sae/output/releases/20990101/id_sets.parquet').to_pylist()})
assert set(sets['Q2'])=={keep.index(p) for p in ('P2812','P4215')}
print(len(sets),'eligible subjects,',len(set(sets.values())),'sets. Retains novalue external-id, collapses repeated property and omits deprecated.')
state=torch.load(folder/'model/ae.pt',map_location='cpu',weights_only=True)
a=lambda key:state[key].cpu().numpy()
X=np.zeros((len(sets),len(keep)),dtype=np.float32)
for i,keys in enumerate(sets.values()):X[i,list(keys)]=1.
act=(X-a('b_dec'))@a('W_enc')+a('b_enc')
act=np.maximum(act,0)
act[act<=a('threshold')]=0.
codes={id:dict(zip(np.flatnonzero(row).tolist(),row[row>0].tolist())) for id,row in zip(sets,act) if (row>0).any()}
freq=Counter(f for c in codes.values() for f in c)
assert len(codes)==len(files['items'])
assert [r['id'] for r in files['items']]==sorted(codes)
features={r['feature']:r for r in files['features']}
labels=[r['name'] or r['property'] for r in files['id_properties']]
for f,r in features.items():
    assert r['items']==freq[f]
    assert r['sets']==len(set(sets[i] for i,c in codes.items() if f in c))
    order=np.argsort(-a('W_dec')[f])[:10]
    assert [labels[j] for j in order]==r['properties'] and r['label']==', '.join(r['properties'][:3])
    assert np.allclose(a('W_dec')[f,order],r['weights'])
    if r['group']==0 or not freq[f]:
        assert r['parent'] is None
    else:
        eligible=[k for k,v in features.items() if v['group']<r['group']]
        co=Counter(k for c in codes.values() if f in c for k in c)
        p=max(eligible,key=lambda k:co[k])
        assert r['parent']==p and isclose(r['parent_share'],co[p]/freq[f],abs_tol=1e-6)
    assert r['children']==sum(v['parent']==f for v in features.values())
    assert (r['idf'] is None if not freq[f] else isclose(r['idf'],log(len(codes)/freq[f])))
weights={k:{f:x*log(len(codes)/freq[f]) for f,x in row.items()} for k,row in codes.items()}
norm={k:sqrt(sum(w*w for w in c.values())) for k,c in weights.items()}
for row in files['items']:
    k=row['id']
    assert row['weights']==sorted(row['weights'],reverse=True)
    assert set(row['features'])==set(codes[k])
    assert np.allclose([codes[k][i] for i in row['features']],row['activations'],atol=1e-6)
    assert np.allclose([weights[k][i] for i in row['features']],row['weights'],atol=1e-6)
    assert isclose(norm[k],row['norm'],abs_tol=1e-5)
expected=sorted((f,int(k[1:])) for k,c in codes.items() if k.startswith('Q') for f in c)
assert [(r['feature'],r['id']) for r in files['postings']]==expected
for r in files['postings']:
    f=r['feature']; k=f"Q{r['id']}"
    assert abs(weights[k][f]/norm[k]-r['unit16']/65535)<0.51/65535
print('Numpy reproduces all surviving codes, parents and activations. Counts, decoder names, weights, norms and',len(expected),'quantised postings checked.')
assert 'P31' in codes and len([r for r in files['members'] if r['id'] is None])==1
assert {r['class'] for r in files['classes']}=={9001,9002}
assert {r['class'] for r in files['members']}-{9001}=={9998}
assert [r['subclass'] for r in files['members'] if r['class']==9001 and r['id']==4]==[False]
items={r['id']:r for r in files['items']}
assert items['Q3']['is_class'] and not items['Q4']['is_class'] and items['Q6']['label'] is None
assert items['Q7']['label'].endswith(' de') and items['Q8']['label'].endswith(' it')
assert [r['key'] for r in files['names'] if r['id']=='Q846780']==['discrete','signal example','spectral']
print('P31 gets code and contributes null member id. P279-only kind, P31 precedence, cycle and orphan membership tested. Label fallback and alias keys verified.')
seed='Q846780'
top=set(sorted(weights[seed],key=weights[seed].get,reverse=True)[:8])
def cosine(i):
    return sum(w*weights[seed].get(f,0) for f,w in weights[i].items())/(norm[i]*norm[seed])
candidates=[k for k in codes if k!=seed and set(codes[k])&top]
truth=sorted(candidates,key=lambda k:(-cosine(k),k))[:10]
text=(d/'neighbours_Q846780.stdout').read_text()
assert f'{len(candidates):,} candidates' in text
found={t[0]:float(t[2]) for l in text.splitlines() if re.match(r'^│ [PQ]\d+',l) for t in [[v.strip() for v in l.strip('│').split('┆')]]}
# One-coordinate candidates can tie mathematically while round-off changes their order.
cut=cosine(truth[-1])
assert len(found)==len(truth)
assert {k for k in candidates if cosine(k)>cut+1e-6}<=found.keys()
assert all(k in candidates and cosine(k)>=cut-1e-6 for k in found)
print('Within 1e-6 of last retained cosine:',sum(abs(cosine(k)-cut)<=1e-6 for k in candidates))
assert all(abs(cosine(k)-v)<=.000501 for k,v in found.items())
print('Independent full-vector cosine for',len(candidates),'candidates agrees with all ten CLI neighbours at printed precision.')
# Same subject and statements, but its two statements are now in different files.
with tempfile.TemporaryDirectory() as tmp:
    dst=Path(tmp)
    for cross in (True,False):
        data=dst/str(cross)
        inp=data/'claims/all'
        inp.mkdir(parents=True)
        pieces=[['P1'],['P2']] if cross else [['P1','P2']]
        for i,chunk in enumerate(pieces):
            pl.DataFrame({'id':['Q10']*len(chunk),'property':chunk,'datatype':'external-id','rank':'normal'}).write_parquet(inp/f'{i}.parquet')
        # Add one control row to make sure neither path is empty.
        pl.DataFrame({'id':['Q2','Q2'],'property':['P1','P2'],'datatype':'external-id','rank':'normal'}).write_parquet(inp/'z.parquet')
        subprocess.run([sys.executable,root/'sae/id_sets.py','--min-items','1','--data',data,'--out',data],capture_output=True,check=True)
        count=pl.read_parquet(data/'id_sets.parquet')['items'].sum()
        assert count==1 if cross else count==2
print('Two subjects with two properties each. A file cut inside Q10 reduces retained count from 2 to 1.')
