"""Exercise the real instrumentation on controlled clock readings.
No waiting, process launch or import hooks. No claims about actual CPU rates.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json,io,os
from inventory import ROOT
sys.path.insert(0,str(ROOT/'bench'))
import phases as ph

def wrappers(root):
    assert set(ph.CLOCKS)=={'wikidata.dump','wikidata.claims_build','wikidata.claims_refs'}
    log=io.StringIO()
    reads=lambda *v:iter(v).__next__
    with (patch.object(ph,'_out',log),patch.dict(ph.CLOCKS,{'wikidata.dump':reads(2,3)}),
          patch.object(ph.time,'process_time',new=reads(10,13)),
          patch.object(ph.time,'perf_counter',new=reads(100,101,102,104)),
          patch.object(ph.time,'time',new=reads(1,2,3,5))):
        child=ph._wrap('wikidata.compact','b',lambda:None)
        ph._wrap('wikidata.dump','a',lambda table:child())('claims')
    c,p=map(json.loads,log.getvalue().splitlines())
    assert c['fn']=='compact.b' and c['depth']==1 and c['wall']==1 and c['self']==3
    assert p['fn']=='dump.a' and p['depth']==0 and p['wall']==4 and p['self']==-2
    assert all('cpu' not in r for r in (p,c))
    print('Controlled nested calls. Thread clock 1, nested process clock 3, self -2. Outer wall 4, inner wall 1.')
    assert ph.tables_of([p,c])=={'claims':1}
    file=root/'phases.jsonl'
    entries=[{'marker':'a','t':2.5},c,p,{'marker':'b','t':4.0}]
    file.write_text(''.join(json.dumps(r)+'\n' for r in entries))
    span={'here':('a','b')}
    assert ph.summarise(file,span)['here']=={'compact.b':3}
    assert ph.table_cpu(file,span)['here']=={'other':3}
    assert ph.summarise(file,{'missing':('a','c')})=={}
    print('A child from 2 to 3 counted in full between 2.5 and 4. The enclosing named call ending at 5 fell outside. Its child received other.')
    # table_cpu groups only by PID. The fake child could have run in a
    # second thread at depth zero. The same time interval need not imply nesting.
    assert ph.tables_of([p,dict(c,depth=0)])=={'claims':1}
    assert ph.tables_of([p,dict(c,pid=p['pid']+1)])=={'claims':-2,'other':3}
    print('Changing depth alone leaves attribution unchanged. Changing process prevents inheritance.')
    with (patch.object(ph,'_out',io.StringIO()) as stream,
          patch.object(ph.time,'process_time',new=reads(4,4,5.25))):
        try:ph._wrap('wikidata.compact','fails',lambda:1/0)()
        except ZeroDivisionError:pass
        else:raise AssertionError()
        e=json.loads(stream.getvalue())
        assert e['depth']==0 and e['self']==e['cpu']==1.25 and e['pcpu0']==4
    print('A raising call still wrote an entry, including cumulative CPU for the outer process-timed call.')

def actual(store):
    found=[]
    for path in sorted((store/'runs/quick').glob('*.json')):
        data=json.loads(path.read_bytes())
        if isinstance(data,dict) or data[0].get('bench')!='18.0.0':continue
        for j in data:
            for r in j['runs']:
                groups=r['phases']
                assert all(v>=0 for values in groups.values() for v in values.values())
                found.append(sum(map(len,groups.values())))
    assert len(found)==48
    print('No negative aggregate observed among',sum(found),'function/span entries across 48 bench 18 arm measurements.')
if __name__=='__main__':
    with TemporaryDirectory() as tmp:wrappers(Path(tmp))
    actual(Path(sys.argv[1]))
