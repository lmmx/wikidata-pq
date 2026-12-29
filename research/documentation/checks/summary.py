"""Replay the display over every supplied local result file. The observation
of identical data cells is separate from store.py and scale.py's recomputations.
Use the site environment with markdown-it-py. No external calls.
"""
import sys,os,re,copy,types,json,statistics,math,subprocess,tempfile,shutil,collections
from pathlib import Path
from markdown_it import MarkdownIt
from inventory import ROOT,HERE,git
from propose import reports,help_text
sys.path.insert(0,str(ROOT/'bench'))
import combine as old

def load_proposal():
    h=help_text(['help_bench','help_models'])
    r=reports(h.edits)
    mod=types.ModuleType('proposal')
    exec(compile(r.edits['bench/combine.py'],'bench/combine.py','exec'),mod.__dict__)
    return mod,h.edits|r.edits

def table_rows(s):
    tables=[]
    for line in s.splitlines():
        if line.startswith('|'):
            assert line.endswith('|'),line
            cols=[v.strip() for v in line.split('|')[1:-1]]
            if not tables or not prev:tables.append([])
            else:assert len(cols)==len(tables[-1][0]),line
            tables[-1].append(cols)
        prev=line.startswith('|')
    return tables

def compare(a,b,parse=False):
    t,u=map(table_rows,(a,b))
    checked=0
    assert len(t)==len(u)
    for before,after in zip(t,u,strict=True):
        assert len(before)==len(after) and before[1]==after[1]
        for row,rev in zip(before[2:],after[2:],strict=True):
            # First column contains the revised metric text. The stage table
            # also has an explanatory scaling column. Keep its factors.
            for j,(x,y) in enumerate(zip(row[1:],rev[1:],strict=True),1):
                if j==2 and before[0][0]=='stage' and before[0][-1]=='ETA':
                    digits=lambda s:re.findall(r'\d+(?:[,.]\d+)*',s)
                    assert digits(x)==digits(y),(x,y)
                elif j==3 and before[0][-1]=='ETA' and row[0]=='finalise':
                    assert x.replace(' a CPU-s per byte',' for work per byte')==y
                else:assert x==y,(row,rev,j)
                checked+=1
    if parse:
        gfm=MarkdownIt('commonmark',{'html':True}).enable('table')
        for s,want in ((a,t),(b,u)):
            tokens=gfm.parse(s)
            assert sum(x.type=='table_open' for x in tokens)==len(want)
            assert sum(x.type=='tr_open' for x in tokens)==sum(len(v)-1 for v in want)
            assert sum(x.type=='td_open' for x in tokens)==sum((len(v)-2)*len(v[0]) for v in want)
            assert s.count('<details>')==s.count('</details>')
    return checked,len(t)

def rerender(path,want):
    # Use the renderer from the exact commit identified by this file.
    # These 11–15 scripts use just the standard library, version and release.
    assert re.fullmatch(r'[0-9a-f]{40}',path.stem)
    with tempfile.TemporaryDirectory() as d:
        for part in ('combine.py','release.py','version.py','pyproject.toml'):
            (Path(d)/part).write_bytes(git('show',path.stem+':bench/'+part))
        code="""
import sys
sys.path.insert(0,'.')
import combine,version,pathlib
assert version.VERSION==sys.argv[2]
r=combine.stored_rounds(pathlib.Path(sys.argv[1]))
t=combine.render(r,len(r))
assert sys.argv[1].split('/')[-1][:9] in t and 'Parity' in t
print(len(t))
"""
        with subprocess.Popen([sys.executable,'-IB','-c',code,path,want],cwd=d,stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE,env={'PATH':os.defpath},text=True) as job:
            text,err=job.communicate(timeout=30)
        assert not job.returncode and int(text)>200,(path,want,err)

def roundtrip(store,new,out):
    assert [m[1:] for m in new.METRICS]==[m[1:] for m in old.METRICS]
    assert [m[1:] for m in new.SIZES]==[m[1:] for m in old.SIZES]
    totals=collections.Counter()
    broken=collections.defaultdict(list)
    for path in sorted((store/'runs').glob('*/*.json')):
        raw=json.loads(path.read_text())
        if isinstance(raw,dict):raw=[raw]
        recent=raw[0].get('bench','1.0.0').startswith('18.')
        for script in (old,new):
            try:
                p=script.stored_rounds(path)
                q=script.render_pending(p,3,'0123456789')
                if script==old:preview=q
                else:
                    cells,tables=compare(preview,q,recent)
                    totals['previews']+=1
                    totals['tables']+=tables
                    totals['cells']+=cells
                    if recent:totals['parsed']+=tables
                r=script.render(p,len(p),final=True)
                result=(p,r,q)
            except (ValueError,TypeError,KeyError,ZeroDivisionError,IndexError) as exc:
                result=(type(exc).__name__,str(exc))
            if script==old:base=result
            elif len(base)==2:
                assert result==base and not recent,(path,base)
                assert all(r['figures'][a]['pipeline_claims_build_cpu'] is None for r in p for a in r['names'])
                assert all(r['figures'][a]['pipeline_claims_cpu'] is not None for r in p for a in r['names'])
                assert len({h['bench'] for h in raw})==1
                rerender(path,raw[0]['bench'])
                broken[raw[0]['bench']].append(path.stem[:7])
            else:
                assert len(result)==3 and result[0]==base[0],path
                totals['records']+=1
                totals['jobs']+=len(raw)
                for a,b in [ (base[1],result[1]) ]:
                    cells,tables=compare(a,b,recent)
                    totals['tables']+=tables
                    totals['cells']+=cells
                    if recent:totals['parsed']+=tables
                if path.stem.startswith('4b0ce7d'):
                    for mode,strings in [('base',base),('proposed',result)]:
                        for name,text in zip(['summary','pending'],strings[1:],strict=True):
                            if out:(out/f'{mode}-{name}.md').write_text(text)
                    sample=raw
    print('Stored comparisons and opening previews through both renderers')
    print(dict(totals))
    print('Same TypeError rendering historical stage table without pipeline_claims_build_cpu. All rerendered with their own commit and version.')
    for version,paths in sorted(broken.items()):print(version,len(paths),', '.join(paths))
    assert totals['records']==118 and sum(map(len,broken.values()))==18 and totals['previews']==136
    return sample

def controls(sample,new):
    jobs=sorted(sample,key=lambda j:(j['round'],j['order']))
    assert len(jobs)==6
    parsed=new.paired([r for j in jobs for r in new.rounds_of(j)])
    s=old.shape(parsed,'before','after')
    assert '0% and 13% of rows spilled' in s
    proposed=new.shape(parsed,'before','after')
    assert '0.46% and 13.10% of rows spilled' in proposed
    print('Same measurements, shape paragraph now shows 0.46% and 13.10% instead of 0% and 13%.')
    import ab
    damaged=copy.deepcopy(jobs)
    one=damaged[0]
    assert ab.passed(one)
    one['runs'][0]['orjson_split_parity_ok']=False
    ab.checks(one)
    assert not ab.passed(one) and not one['gz_split_parity_ok']
    for mod in old,new:
        failed=mod.paired([r for j in damaged for r in mod.rounds_of(j)])
        cells=table_rows('\n'.join(mod.render_gz(failed)))[0][-1]
        assert cells[1:]==['passed']*4,cells
    print('One orjson failure. Aggregate gz flag false. All four displayed split checks pass in both renderers.')
    bad=[(0,),(1,),(0,1),()]
    for indices in bad:
        jobs1=copy.deepcopy(jobs)
        for i in indices:
            jobs1[i]['parity_ok']=False
            jobs1[i]['parity']['after']['ok']=False
            jobs1[i]['parity']['after']['test_failure']=jobs1[i]['order']
        for mod in old,new:
            p=mod.paired([r for j in jobs1 for r in mod.rounds_of(j)])
            text=mod.render(p,3,final=True)
            visible=json.loads(text.split('```json\n')[-1].split('\n```')[0])
            assert p[0]['parity']==visible
            assert ('**Parity:** FAILED' in text)==bool(indices)
            assert visible['ok']==(len(indices)<2)
        print('Failures',indices,'headline failed',bool(indices),'displayed report ok',visible['ok'])
    for mod in old,new:
        h=[r for j in jobs for r in mod.rounds_of(j)]
        m='compact_wall'
        def example(pairs):
            halves=copy.deepcopy(h[:2*len(pairs)])
            for (b,a),f,r in zip(pairs,halves[::2],halves[1::2],strict=True):
                for arm,u in [('before',b),('after',a)]:
                    f['figures'][arm][m],r['figures'][arm][m]=u if isinstance(u,tuple) else (u,u)
            p=mod.paired(halves)
            t=mod.render(p,len(p),final=True)
            row,=[z for table in table_rows(t) for z in table if z[0]=='finalise: compact']
            if mod==new:print(pairs,row[1:])
            return mod.ratios_of(p,m),row
        ratios,row=example([(0,2)])
        assert ratios==[None] and row[3]=='+2.00s'
        ratios,row=example([((0,2),(1,2))])
        assert ratios==[1.5] and '±0.0%' in row[3]
        ratios,row=example([(1,1.001)]*3)
        assert ratios==[1.001]*3 and row[2:] == ['=','']
        ratios,row=example([(1,1.8),(1,0.5),(1,1)])
        assert row[3]=='' and row[2]!='='
        ratios,row=example([((1,9),(2,8))]*3)
        assert ratios==[math.sqrt(16/9)]*3 and row[3]=='' and row[2]=='='
        ratios,row=example([(0,3),(1,1.5)])
        assert ratios==[None,1.5] and '+50.0% ±0.0%' in row[3]
        assert mod.interval([1])==0 and not mod.noise([0])
        for n in range(2,25):
            factor=(12.71,4.30,3.18,2.78,2.57,2.45,2.36,2.31,2.26)[min(n,10)-2]
            # Sum of squared deviations of [0,n) is n(n²−1)/12.
            assert math.isclose(mod.interval(list(range(n))),factor*math.sqrt((n+1)/12))
        assert mod.formatter('MB',1234,0)[1](1234)=='1.234'
        assert mod.formatter('MB',1234,0)[0]==(' (GB)' if mod==old else ' (× 1,000 MiB)')
        assert mod.geometric(0,2)==1 and mod.geometric(-1,2)==0.5
        cloned=copy.deepcopy(h[0])
        cloned['figures']['before'][m]=719
        assert mod.paired(h[:2]+[cloned])[0]['halves'][0] is cloned
        assert len(mod.paired(h[::2]))==0
        assert len(mod.paired([dict(v,order=None) for v in h]))==6
    print('Rounded 95% factors n=2..24, zero and negative ratios, duplicates, unpaired and legacy controls passed')
    print('1234 MiB displayed as 1.234 GB at base, now 1.234 × 1,000 MiB')

def comments(overlay,store):
    with tempfile.TemporaryDirectory() as d:
        for p in ('bench/pyproject.toml', 'bench/link.py','bench/release.py','bench/version.py','bench/tiers.py',
                  'bench/comment.py','bench/combine.py'):
            dest=Path(d)/Path(p).name
            dest.write_text(overlay.get(p,(ROOT/p).read_text()))
        run=subprocess.run([sys.executable,HERE/'checks/comments.py',store,d],text=True,capture_output=True)
        assert run.returncode==0,run.stderr
        final=run.stdout.strip().splitlines()
        base=(HERE/'evidence/comments.txt').read_text().strip().splitlines()
        drop=lambda a:[s for s in a if not s.startswith('Simulated final characters')]
        assert drop(final)==drop(base)
        print('Comment replay matches for all state checks and markers')
        print(next(s for s in final if s.startswith('Simulated final characters')))

if __name__=='__main__':
    store=Path(sys.argv[1]).resolve()
    out=None
    if len(sys.argv)>2:
        out=Path(sys.argv[2]).resolve()
        assert ROOT not in [out,*out.parents]
        out.mkdir(exist_ok=True,parents=True)
    new,overlay=load_proposal()
    sample=roundtrip(store,new,out)
    controls(sample,new)
    comments(overlay,store)
