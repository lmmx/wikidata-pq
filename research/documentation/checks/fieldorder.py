"""Test the 17.5, 17.8, 18.0 notes on the pinned sample and one original line."""
from collections import Counter
from pathlib import Path
import hashlib, orjson, sys, types
import pyarrow.parquet as pq
from versions import ROOT, source
from wikidata import dump
sys.path.insert(0,str(ROOT/'bench'))
import dumpslice as current

def snaks(c):
    for ss in c.values():
        for s in ss:
            yield 'main',s['mainsnak']
            for qs in s.get('qualifiers',{}).values():
                for q in qs:yield 'qual',q
            for r in s.get('references',[]):
                for vs in r.get('snaks',{}).values():
                    for v in vs:yield 'ref',v

def verify(data):
    earlier=types.ModuleType('before')
    exec(compile(source('5822398^','bench/dumpslice.py'),'before','exec'),earlier.__dict__)
    original=(ROOT/'bench/testdata/Q52734216.json').read_bytes().strip()
    row=dict(zip(dump.COLUMNS,dump.entity_row(orjson.loads(original),[0],{'entity':set(),'sitelink':set()})))
    assert current.entity_line(row)==original
    assert earlier.entity_line(row)!=original
    assert orjson.loads(earlier.entity_line(row))==orjson.loads(original)
    print('Q52734216 before and after: same decoded object, only after reproduces the exact line')
    totals=Counter()
    for file,shard in [('c0',0),('r50',3),('s30',2),('s90',7)]:
        counts=Counter()
        for block in pq.ParquetFile(data/(file+'.parquet')).iter_batches(batch_size=100):
            for r in block.to_pylist():
                assert int(hashlib.sha1(r['id'].encode()).hexdigest()[:8],16)%8==dump.shard_of(r['id'])==shard
                before,after=earlier.orjson_line(r),current.orjson_line(r)
                a=orjson.loads(after)
                assert orjson.loads(before)==a
                counts['rows']+=1
                counts['different']+=int(before!=after)
                for kind,s in snaks(a['claims']):
                    if 'datavalue' in s and 'datatype' in s:
                        assert list(s).index('datavalue')<list(s).index('datatype')
                        counts['both']+=1
                    if s.get('datavalue',{}).get('type')=='globecoordinate':
                        for key in ('latitude','longitude','precision'):
                            if type(s['datavalue']['value'].get(key)) is int:
                                counts[kind+'_'+key]+=1
        totals+=counts
        print(file,'shard',shard,dict(counts),flush=True)
    print('whole quick input',dict(totals))
    assert totals['rows']==33220 and totals['main_precision']==80
    # The float substitution assumes a sentinel never appears as literal cell data.
    sentinel=orjson.dumps({'v':'\0F123\0'})
    actual=orjson.loads(current.dump_escaped(sentinel))
    print('constructed NUL F123 NUL label after re-escaping',actual)
    assert actual=={'v':123}
    new=orjson.loads(original)
    new['labels']['en']={'language':'en','value':'\0F123\0'}
    row=dict(zip(dump.COLUMNS,dump.entity_row(new,[0],{'entity':set(),'sitelink':set()})))
    assert orjson.loads(current.entity_line(row))['labels']['en']['value']==123
    print('same counterexample through the actual row and slice builder')
if __name__=='__main__':verify(Path(sys.argv[1]))
