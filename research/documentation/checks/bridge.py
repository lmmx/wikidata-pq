"""Is the snapshot in the performance guide the same comparison as the dashboard's?"""
from pathlib import Path
from math import sqrt
from statistics import fmean,stdev,geometric_mean
import json,sys
from store import ROOT,runs,group
def measurements(legs,method):
    rounds=[100*(method([a/b for b,a in pair])-1) for pair in legs]
    return [round(fmean([j[i] for pair in legs for j in pair]),3) for i in (0,1)]+[
        round(fmean(rounds),4),round(4.30*stdev(rounds)/sqrt(3),4)]
def durations(store):
    from decimal import Decimal as D, ROUND_HALF_UP
    e,p,js=next((e,p,j) for e,p,j in runs(store) if e["tier"]=="quick" and e["commit"].startswith("fa959e4"))
    guide=(ROOT/"research/documentation/drafts/docs/guide/bench-history.md").read_text()
    lines=[l for l in guide.splitlines() if l.startswith("├")]
    assert len(lines)==2 and len(js)==6
    for side,line in zip(("before","after"),lines,strict=True):
        trials=[row for a in js for row in a["runs"] if row["arm"]==side]
        ms=[sum(D(str(row[f])) for row in trials)/6 for f in ("split_wall_total","wall","finalise_wall","measured_wall")]
        rounded=[v.quantize(D("0.01"),rounding=ROUND_HALF_UP) for v in ms]
        cuts=[i for i,c in enumerate(line) if c in "├┼┤"]
        assert cuts==[0,round(ms[0]),round(ms[0]+ms[1]),round(ms[-1])]
        assert abs(sum(ms[:3])-ms[-1])<D("0.00001") and line.endswith(str(rounded[-1]))
        assert all(str(v) in guide for v in rounded[:2])
        print("#134",side,"split pipeline finalise total",*rounded,"cuts",cuts)
def main(store,data,draft):
    durations(store)
    before,after='6fa08ca','4b0ce7d'
    r,p,files=next((e,p,j) for e,p,j in runs(store) if e['tier']=='quick' and e['commit'].startswith(after))
    assert r['previous'].startswith(before)
    journal=[json.loads(x) for x in (ROOT/'docs/journal/2026-12-28-group-merger-on-ci/ci-rounds.jsonl').read_text().splitlines()]
    j=[[(x['figures']['before']['measured_wall'],x['figures']['after']['measured_wall']) for x in journal if x['round'].startswith(str(i))] for i in range(1,4)]
    a=[[[next(x['measured_wall'] for x in file['runs'] if x['arm']==side) for side in ('before','after')]
         for file in pair] for pair in group(files)]
    print('journal before, after, geometric change, interval half-width',measurements(j,geometric_mean))
    print('master',before,after,r['run'])
    print('master job inputs',a)
    print('master before, after, geometric change, interval half-width',measurements(a,geometric_mean))
    print('master before, after, arithmetic change, interval half-width',measurements(a,fmean))
    z=json.loads(data.read_text())
    b=json.loads(draft.read_text())
    for u in (z,b):u.pop('generated')
    diff=[]
    for f,g in zip(z['figures'],b['figures']):
        if f.pop('label')!=g.pop('label'):diff.append(f['key'])
    assert z==b and len(diff)==6
    print('regenerated after proposed copy: same data, label changes only',','.join(diff))
    f=next(row for row in z['figures'] if row['key']=='measured_wall')
    k=next(row for row in f['changes'] if z['commits'][row['c']]['sha']==r['commit'])
    assert k['m']==round(measurements(a,fmean)[2],2)
    assert k['e']==round(measurements(a,fmean)[3],1)
    windows=next((ROOT/'bench/full/results').glob('*095900*/result.json'))
    d=json.loads(windows.read_text())['dump']['source']
    assert d['bytes']==103488697311 and '/20261019/' in d['url']
    print('dump reference',d['bytes'],d['url'],d['last_modified'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
