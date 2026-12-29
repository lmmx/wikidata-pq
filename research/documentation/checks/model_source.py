"""Read the model literals against their attribution, including runner variety."""
from full_archive import get,sys,Path,report,seconds
from statistics import fmean,median
from collections import Counter
sha='8f7720b543af7cbaf0b063114551abccc8b46619'
a=get(Path(sys.argv[1])/'runs'/'quick'/(sha+'.json'))
assert len(a)==6 and all(j['bench']=='17.12.0' and j['arms']['after']['sha']==sha for j in a)
print(sha,'v17.12.0',Counter((j['machine']['cpu'],j['machine']['cores']) for j in a))
assert len({j['machine']['cpu'] for j in a})==3
arms=[next(r for r in j['runs'] if r['arm']=='after') for j in a]
for stage in seconds:
    counts=[r[stage+'_eta'] for r in arms]
    literal=report.CI_MODEL[stage+'_s']
    print(stage,counts,'after mean',round(fmean(counts),2),'median',median(counts),'report constant',literal)
    assert literal==seconds[stage]
    assert (round(fmean(counts)/60)*60==literal)==(stage=='split')
print('No inference of a different aggregation method or runner selection in the original research.')
