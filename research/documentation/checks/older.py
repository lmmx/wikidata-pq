"""Offline. Exercise the older schema directly, independently of file discovery and decoding."""
from pathlib import Path
import os
for name in list(os.environ):
    if name.startswith('WIKIDATA_'):
        del os.environ[name]
os.environ['HF_HUB_OFFLINE']='1'
import polars as pl
import pyarrow as pa
from wikidata.claims_schema import claims_schema
from wikidata.claims_numeric import canonical_coordinates
from wikidata.claims_refs import sidecar_dir, write_refs
from wikidata.partitioning.claims import statements

snak={'property':'P31','datatype':'wikibase-item','datavalue':{'id':'Q5'}}
for refs in [None,[],[[{'key':'P31','value':[snak]}]]]:
    claim={'key':'P31','value':[{'mainsnak':snak,'rank':'normal','references':refs}]}
    source=pl.DataFrame({'claims':[[claim]]},schema=claims_schema).with_columns(id=pl.lit('Q42')).select('id','claims').to_arrow()
    try:
        canonical_coordinates(source)
    except AttributeError as e:
        assert 'LargeListArray' in str(e) and 'field' in str(e)
        print('references',repr(refs),type(e).__name__,str(e))
    else:
        raise AssertionError('recheck historical conversion')
    rows=statements(source)
    assert rows.num_rows==1 and rows.to_pylist()[0]['datavalue']['id']=='Q5'
    path=Path('no-sidecar.parquet')
    assert sidecar_dir(path) is None
    try:
        write_refs(rows,path)
    except pa.ArrowNotImplementedError as e:
        assert 'struct_field' in str(e)
        print('independent write_refs check',type(e).__name__,str(e).split(' with input types')[0][:96])
    else:
        raise AssertionError('recheck historical write_refs')
