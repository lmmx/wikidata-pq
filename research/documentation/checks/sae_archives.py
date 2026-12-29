"""Reconcile printed totals, levels, run settings and neighbours. No model or weights required."""
import re,math,json
from pathlib import Path
S=Path(__file__).resolve().parents[3]/'sae'
def n(s):return int(s.strip().replace(',',''))
def rows(s):
    return [[v.strip() for v in l[1:-1].split('┆')] for l in s.splitlines() if l.startswith('│')]
def tables(s):return [rows(x) for x in re.findall(r'^╞.*?\n(.*?)^└',s,re.S|re.M)]
sets=(S/'output/id_sets.stdout').read_text()
sizes,tops,props,sets_top=tables(sets)
size_tot=sum(n(r[1]) for r in sizes)
items=sum(n(r[2]) for r in sizes)
entries=sum(n(r[1])*n(r[0]) for r in sizes)
assert (size_tot,items,entries)==(4007832,31907221,56320531)
assert [n(s) for s in re.findall(r'([\d,]+) items have an external ID',sets)]==[53585955]
assert n(sets_top[0][0])==4567864 and math.isclose(4567864/items,0.143,abs_tol=0.0005)
assert all(abs(100*n(r[2])/items-float(r[3]))<=.0051 for r in sizes)
assert all(abs(100*n(r[1])/items-float(r[2]))<=.051 for r in tops)
assert n(props[0][-1])==8119117 and '8,119,117 items have' in (S.parent/'demos/output/knowledge_graph.stdout').read_text()
print('sum over printed set-size rows',len(sizes),'bins,',size_tot,'sets,',entries,'entries,',items,'kept subjects counted by file')
print('SIMBAD + Gaia fraction',round(4567864/items,6),'subject share retained',round(items/53585955,6))
runs=json.loads((S/'runs.json').read_text())
assert [r['run'] for r in runs]==['v0','v1']
for r in runs:
    folder=S/'output'/r['run']
    train,export,pub=[(folder/(k+'.stdout')).read_text() for k in ('train','export','publish')]
    steps=math.ceil(r['samples']/4096)
    logged=[(int(s),float(l),float(v)) for s,l,v in re.findall(r'Step (\d+): L0 = ([\d.]+), frac_variance_explained = ([\d.]+)',train)]
    assert [x[0] for x in logged]==list(range(0,steps,2000))
    assert all(x[1]==r['k'] for x in logged)
    assert len(re.findall(r'^ *\d+ \(group 0\)',train,re.M))==r['groups'][0]
    group=tables(export)[0]
    assert [n(t[1]) for t in group]==r['groups']
    assert sum(r['groups'])==4096
    live=sum(n(t[2]) for t in group)
    nc=n(re.search(r'codes.parquet: ([\d,]+)',export)[1])
    assert nc==n(re.search(r'items.parquet: ([\d,]+)',pub)[1])
    posts=n(re.search(r'postings.parquet: ([\d,]+)',pub)[1])
    sets_zero=n(re.search(r'([\d,]+) sets with none',export)[1])
    match=re.search(r'names.parquet: ([\d,]+) labelled .*?, ([\d,]+) of them coded, and ([\d,]+) aliases',pub)
    names=n(match[1])+n(match[3])
    mb=sum(float(v.replace(',','')) for v in re.findall(r': ([\d,.]+) MB$',pub,re.M))
    print(r['run'],'alpha',r['alpha'],'approximate steps from 4096 batches',steps,'last training point',logged[-1])
    print(next(x for x in train.splitlines() if x.startswith('Held out:')))
    print('live',live,'zero sets',sets_zero,'codes',nc,'gap to kept',items-nc,'postings',posts,'names with aliases',names,'labelled codes',n(match[2]),'sum of rounded MB',round(mb,1))
    files=list(folder.glob('neighbours_*.stdout'))
    assert len(files)==8
    for p in sorted(files):
        log=p.read_text()
        i=p.stem.split('_')[1]
        nf=n(re.search(r'\('+i+r'\): (\d+) features',log)[1])
        hdr=re.search(r'([\d,]+) candidates \(with any of its (\d+) heaviest features\); the (\d+) most similar',log)
        assert int(hdr[2])==min(nf,8)
        t=tables(log)
        mine=[n(row[0]) for row in t[0] if row[0]]
        assert len(mine)==len(set(mine))==nf,(p,len(mine),nf)
        candidates=[r for table in t[1:] for r in table if re.fullmatch(r'[QP]\d+',r[0])]
        assert len(candidates)==len({r[0] for r in candidates})==int(hdr[3])
        assert all(r[0]!=i and 0<=float(r[2])<=1.001 for r in candidates)
        if i=='Q841934':
            counts=[n(row[3]) for row in t[0] if row[0]]
            assert counts==([90089] if r['run']=='v0' else [98271,252133,3340589])
            assert sum(x<=250000 for x in counts)==1
            print('image moment feature frequencies',counts,'pass Space cutoff',1)
        if i=='Q7099':
            assert nf==(61 if r['run']=='v0' else 84)
            print('Emmy Noether',nf,'features')
        if i=='Q846780':
            print('Kalman filter:',nf,'features,',hdr[1],'candidates, max score',max(float(r[2]) for r in candidates))
            if r['run']=='v0': assert 'MathWorld ID, nLab ID, ProofWiki ID' in log and '6,321' in log and 'random walk' in log
    print(len(files),'seed logs with matching feature counts, distinct non-seed candidates and bounded printed similarities')
print('A 2-ID and an 8-ID set with 0 and 8 hits give recall',8/10,'vs the unweighted per-draw average',0.5)
