"""Check the benchmark input, routing rule and reader claims from source rows.
Supply the bench-data directory pinned by .github/workflows/bench.yml. No measurements.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import sys, re
import polars as pl
import pyarrow.parquet as pq
import orjson
from wikidata import scholarly
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'bench'))
from ab import TIERS
from pipeline import pool_starts
from release import RELEASE_CHUNKS
D=Path(sys.argv[1]).resolve()
pin=re.search(r'DATA_COMMIT: ([0-9a-f]{40})',(root/'.github/workflows/bench.yml').read_text())[1]
assert pin=='e8c97e1d2b5f66c296e1b880deb66d31b4aeb006'
print('inputs',pin,'SHA256SUMS',sha256((D/'SHA256SUMS').read_bytes()).hexdigest(),flush=True)
totals={}
aliases,seen={},set()
print('file, bytes, rows, statements, P31 hits, P31-classified scholarly, Q42 stats separately')
for l in (D/'SHA256SUMS').read_text().splitlines():
    sha,filename=l.split()
    path=D/filename
    assert sha256(path.read_bytes()).hexdigest()==sha,filename
    t=pq.ParquetFile(path)
    assert set(t.schema_arrow.names)=={'id','claims','entity','aliases','sitelinks','labels','descriptions'}
    c=Counter()
    for batch in t.iter_batches(batch_size=160):
        rows=batch.to_pylist()
        claimed=pl.from_arrow(batch).select(scholarly.is_scholarly(pl.col('claims'))).to_series().to_list()
        for r,pred in zip(rows,claimed):
            assert r['id'] not in seen
            seen.add(r['id'])
            claims=orjson.loads(r['claims'])
            fields={key:orjson.loads(r[key]) for key in ('labels','aliases','descriptions','sitelinks')}
            ids={x['mainsnak']['datavalue']['id'] for x in claims.get('P31',[]) if isinstance(x['mainsnak'].get('datavalue'),dict) and 'id' in x['mainsnak']['datavalue']}
            is_scholarly=bool(ids&scholarly.SCHOLARLY_CLASSES.keys())
            assert is_scholarly==pred==filename.startswith('s'),(filename,r['id'])
            c.update(rows=1,claims=sum(map(len,claims.values())),p31=int(bool(ids)),scholar=int(is_scholarly))
            for k,v in fields.items():
                c[k]+=sum(map(len,v.values())) if k=='aliases' else len(v)
            for ss in claims.values():
                for st in ss:
                    sn=st['mainsnak']
                    if sn.get('datatype') is None:c['no datatype']+=1
                    if sn.get('snaktype')!='value':c['nonvalue']+=1
            if r['id']=='Q42':
                statements=[st for ss in claims.values() for st in ss]
                keep=lambda sn:sn.get('datatype')!='monolingualtext' or sn.get('datavalue',{}).get('language') in ('en','mul')
                count=sum(keep(st['mainsnak']) for st in statements)
                print('Q42 source statements',len(statements),'after en/mul text rule',count,'alias language counts',{k:len(v) for k,v in fields['aliases'].items()})
                print('Q42 P31 P106 P569 P27 P2048 P1477',[(p,len(claims[p])) for p in ('P31','P106','P569','P27','P2048','P1477')])
                aliases=fields['aliases']
                assert len(aliases)==25 and len(aliases['mul'])==3 and 'en' not in aliases
                assert fields['labels']['mul']=='Douglas Adams' and 'en' not in fields['labels'] and 'en' in fields['descriptions']
                assert filename=='c0.parquet' and len(statements)==count==354
                assert len(claims['P106'])==8 and 'Q36180' in [s['mainsnak']['datavalue']['id'] for s in claims['P106']]
                assert ids=={'Q5'}
                print('Q42 no English label or aliases, mul label',fields['labels']['mul'],'English description',fields['descriptions']['en'])
    assert c['rows']==t.metadata.num_rows
    c['bytes']=path.stat().st_size
    totals[path.stem]=c
    print(filename,*[c[k] for k in ('bytes','rows','claims','p31','scholar')],flush=True)
assert len(totals)==11 and len(seen)==60000 and aliases
for name,opt in TIERS.items():
    files=[totals[k] for k in opt['files']]
    total=sum(files,Counter())
    main=total['rows']-total['scholar']
    pattern=[0]*main+[1]*total['scholar']
    assert opt['files']==sorted(opt['files'])
    nmain=[p.count(0) for i in range(0,len(pattern),10000) if (p:=pattern[i:i+10000]).count(0)]
    nsch=[p.count(1) for i in range(0,len(pattern),10000) if (p:=pattern[i:i+10000]).count(1)]
    cycles=max(1,opt['chunks']//len(files))
    n=(len(nmain)+len(nsch))*cycles
    group=-(-opt['group']*n//opt['chunks'])
    print(name,dict(total),'main',nmain,'scholar',nsch,'cycles',cycles,'pipeline parts',n,'nominal group',group)
    if name=='quick':
        assert main==17000 and total['rows']==33220 and n==5 and group==5
        print('Statements/entity',round(total['claims']/total['rows'],2),'c0',round(totals['c0']['claims']/totals['c0']['rows'],2))
    else:assert total['rows']==60000 and n==42 and group==14
for per in [8,32]:
    a={k:pool_starts(v,4,per) for k,v in RELEASE_CHUNKS.items()}
    print('Pool model, four workers, per',per,a,'total',sum(a.values()))
