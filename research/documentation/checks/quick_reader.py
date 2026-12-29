"""Run the proposed item query against the seven outputs of bench/pipeline.py.
Give the directory <job>.keep/final for c0, r50, s30, s90, with only one cycle.
This harness mixes main and scholar inputs. It is not a release.
"""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re,sys
import polars as pl
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parents[1]
folder=Path(sys.argv[1]).resolve()
counts,parts=Counter(),Counter()
checked=0
for p in sorted(folder.glob('*/*/*.parquet')):
    t=p.parent.parent.name
    f=pq.ParquetFile(p)
    counts[t]+=f.metadata.num_rows
    parts[t]+=1
    key='ref' if t=='claims_labels' else 'id'
    rows=f.read(columns=[key],use_threads=False).column(0).combine_chunks()
    # The compact first pass of this fixture publishes one part per folder.
    assert len(list(p.parent.glob('*.parquet')))==1
    series=pl.from_arrow(rows)
    assert series.is_sorted() and not series.null_count(),p
    checked+=len(series)
assert counts==dict(entities=33220,labels=618660,descriptions=1349626,aliases=175831,
                    links=421957,claims=1175112,claims_labels=199569)
print('Merged quick workload, local first pass. Files',sum(parts.values()),'rows',checked)
for t in sorted(counts):print(t,parts[t],counts[t])
markdown=(HERE/'drafts/README.md').read_text()
one=re.findall(r'\x60{3}python\n(.*?)\x60{3}',markdown,re.S)[2]
ns={}
# The network branch of the example is disabled by the replacement.
assert one.count('local = None')==1
with redirect_stdout(StringIO()):
    exec(one.replace('local = None',f'local = Path({str(folder)!r})'),ns)
s=ns['statements']
assert s.height==ns['claims'].height==s['statement_id'].n_unique()==354
assert ns['label'].to_dicts()==[{'id':'Q42','language':'mul','value':'Douglas Adams'}]
assert ns['aliases']['language'].to_list()==['mul']*3
assert ns['description']['language'].to_list()==['en']
assert ns['wikipedia']['title'].to_list()==['Douglas Adams']
assert s.filter(pl.col('property')=='P106').height==8
p=s.filter(pl.col('property')=='P31')
assert p.select('property_name','target','target_name').row(0)==(None,'Q5',None)
assert s.filter(pl.col('property')=='P2048')['unit'].to_list()==['http://www.wikidata.org/entity/Q11573']
ent=ns['scan']('entities',['all'])
assert ent.filter(pl.col('id').is_in(['P31','Q5'])).collect().is_empty()
print('Douglas Adams, mul, three aliases',ns['aliases']['value'].to_list())
print('Q42 statements and distinct ids',s.height,s['statement_id'].n_unique(),'P106',8)
print('P31 and Q5 absent as entities in this slice; left join',p.select('property','property_name','target','target_name').row(0))
print('Inner property-name join retains',ns['claims'].join(ns['name']('property-labels','property'),on='property').height)
print('Labels available for property, target, unit',s.height-s['property_name'].null_count(),s.height-s['target_name'].null_count(),s.height-s['unit_name'].null_count())
