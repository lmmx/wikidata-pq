"""The emulated-link residual is the complement of a wall difference ratio.
Recalculate from each saved pair of stage clocks. Include out-of-range values.
"""
from store import runs,blob,HERE
from fractions import Fraction
from pathlib import Path
import csv,sys
def residual(baseline,elapsed,up,down):
    return 1-(elapsed-baseline)/(up+down)
def main(records):
    seen={7:[],60:[]}
    verified={r['path']:r['git_blob'] for r in csv.DictReader((HERE/'evidence/store.tsv').open(),delimiter='\t')}
    for e,p,jobs in runs(records):
        assert blob(p)==verified[str(p.relative_to(records))]
        for j in jobs:
            for a in j['runs']:
                for rate in seen:
                    prefix='finalise_link_'+str(rate)+'_'
                    if (s:=a.get(prefix+'hidden')) is None:continue
                    x=[a['finalise_link_0_wall'],*(a[prefix+k] for k in ['wall','up_s','down_s'])]
                    y=residual(*(Fraction(str(z)) for z in x))
                    assert abs(y-Fraction(str(s)))<=Fraction(1,2000)
                    assert round(residual(*x),3)==s
                    seen[rate].append((s,str(e['commit'])[:9],j['round'],j['order'],a['arm'],x))
    for rate,records in seen.items():
        low=min(records)
        print(rate,'MB/s',len(records),'measurements, below 0',sum(i[0]<0 for i in records),
              'above 1',sum(i[0]>1 for i in records),'max',max(records)[0])
        print('Minimum',low[0],*low[1:5],'undelayed, delayed, up, down',*low[-1])
        assert low[1]=='8eb5b6a74'
    assert residual(5,11,8,4)==.5
    assert residual(5,4,8,4)>1
    print('12 summed busy seconds. Add six to wall, residual 50%. Save one, residual >100% (constructed).')
if __name__=='__main__':main(Path(sys.argv[1]))
