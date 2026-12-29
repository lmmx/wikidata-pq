"""Dashboard definition boundaries. None of these fixtures is performance data."""
import json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
from statistics import stdev
from math import sqrt
from store import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
import bench_history as bh
def half(b,a,order='forward',round=1):
    return dict(machine={'cpu':'test'},order=order,round=round,
                arms={'before':{'sha':'A'},'after':{'sha':'B'}},
                runs=[dict(arm='before',wall=b),dict(arm='after',wall=a)])
base=dict(bench='11.0.0',source='ledger',run='test')
def points(pair,backfill=False):
    answer=lambda *args: 'B\0date\0sample (#2)\nA\0date\0sample (#1)\n' if args[0]=='log' else 'B'
    data=[(dict(base,source='backfill',reference='after') if backfill else base,pair)]
    with patch.object(bh,'git',side_effect=answer):
        g=bh.build(data,'B')
    return next(f for f in g['figures'] if f['key']=='wall')['changes']
if __name__=='__main__':
    pair=[half(2,1),half(1,2,'reverse')]
    assert bh.paired(pair,'wall')==[1.25]
    assert points(pair)[0]['m']==25 and points(pair,True)[0]['m']==-20
    print('1/2 then 2/1: arithmetic paired +25%, backfill -20% against reference, geometric pairing would give 0%')
    assert points([pair[0]])==[]
    assert points([half(0,1),half(1,3,'reverse')])==[]
    assert points([half(1,0),half(1,0,'reverse')])==[]
    x=points([half(1,0),half(1,1,'reverse')])[0]
    assert (x['m'],x['e'],x['n'])==(-50,0,1)
    print('unmatched, zero baseline, both zero after -> missing. One zero after -> mean -50% in the one complete round, zero width')
    assert bh.summary([5])==dict(m=5,e=0,n=1)
    assert bh.interval(list(range(15)))==2.26*stdev(range(15))/sqrt(15)
    print('one run reports zero uncertainty width, n=15 uses the n=10 multiplier 2.26')
    row={'phases':{'finalise':{'one':10,'both':5},'finalise_x3':{'both':12,'three':3}}}
    z=bh.phase_values(row)['per_byte']
    assert z=={'one':-10,'both':7,'three':3}
    print('finalise phase deltas when a timer is missing from one leg',sorted(z.items()))
    with tempfile.TemporaryDirectory() as scratch:
        scratch=Path(scratch)
        (scratch/'records.jsonl').write_text(json.dumps(dict(base,tier='quick',commit='A'))+'\n')
        assert bh.load_store(scratch,'none')==[]
        print('one quick row without the raw job file -> no point')
        rec=dict(pair[0],bench='11.0.0',workload={'tier':'quick'},parity_ok=False)
        f=scratch/'one.json'
        f.write_text(json.dumps(rec))
        with patch.object(bh,'BACKFILL',scratch):
            try:bh.add_backfill('123',[f])
            except SystemExit as e:assert 'parity' in str(e)
            else:raise AssertionError('kept parity failure')
            f.write_text(json.dumps(dict(rec,parity_ok=True)))
            valid=json.loads(bh.add_backfill('124',[f]).read_text())
            assert len(valid['halves'])==1
            print('backfill import rejects parity failure, permits one unpaired half if parity is true')
