"""Can the shipped sort produce the boundary in the demos draft? Force the scale only."""
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess, sys, os, itertools, json, contextlib, io, re
import pyarrow as pa
import pyarrow.parquet as pq
from release import config,pl
from wikidata import parallel,sort_by_id as s
from inventory import ROOT, HERE

def edges():
    snippet=re.findall(r'^```python\n(.*?)^```$',
        (HERE/'drafts/demos/README.md').read_text(),re.S|re.M)[0]
    folder=Path('wikidata/20260928/claims/all')
    folder.mkdir(parents=True)
    def test(groups,expected='',stats=True,col='id'):
        for part in folder.glob('*.parquet'):part.unlink()
        for j,rows in enumerate(groups):
            pq.write_table(pa.table({col:pa.array(rows,type=pa.string())}),
                           folder/f'part-{j}-of-{len(groups)}.parquet',row_group_size=2,write_statistics=stats)
        log=io.StringIO()
        try:
            with contextlib.redirect_stdout(log):exec(snippet,{})
        except ValueError as e:assert expected.startswith('!') and expected[1:] in str(e),e
        else:assert log.getvalue().strip()==expected,(expected,log.getvalue())
    test([], '!No parts')
    test([['Q1']], '!No id range', False)
    test([['Q1']], '!Check the id', col='value')
    test([['Q81'],['Q1']],'!Parts out of order')
    test([['Q1','Q2'],[],['Q2','Q3']],'Q2 continues into part-2-of-3.parquet')
    test([['Q80','Q81','Q81','Q82']])
    test([['Q80','Q81','Q81'],['Q82']])
    test([[f'Q{i:02}'] for i in range(14)])
    print('footer example 8 controls including missing stats and disordered parts')
def fact(i,prop,j):
    ext = prop=='P3106'
    dv={'datavalue__string':'news/example'} if ext else {'id':'Q5'}
    return dict(id=i,statement_id=i+'$'+str(j),rank='normal',statement_type='statement',
                property=prop,snaktype='value',datatype='external-id' if ext else 'wikibase-item',
                datavalue=dv,datavalue_type='string' if ext else 'wikibase-entityid')

def defaults():
    # Fresh imports, both sets, the real override and a table it would be wrong
    # to generalise to (aliases). Include the first byte outside the threshold.
    prog="""
import json
from wikidata import sort_by_id as s, config as c
d=c.SORT_IN_MEMORY_BYTES
assert d==8*1024**3
t=c.Table.CLAIMS
factor=c.SORT_HUB_BYTES_PER_DECODED[str(t)]
plans=[s.plan_rows(t,1000,n) for n in [0,d-1,d,d+1]]
tiny=s.plan_rows(t,4,4848)
print(json.dumps([factor,c.COMPACT_FILE_BYTES,[p.parts for p in plans],
    [p.in_memory for p in plans],tiny.parts,s.plan_rows(c.Table.ALIAS,1000,d).parts]))
"""
    for scholar in [False,True]:
        for target in ['', '128']:
            env=os.environ|dict(WIKIDATA_SCHOLAR='1' if scholar else '',WIKIDATA_COMPACT_FILE_BYTES=target)
            vals=json.loads(subprocess.check_output([sys.executable,'-c',prog],env=env))
            factor,f,parts,method,tiny,other=vals
            assert factor==(.027 if scholar else .048) and f==int(target or 500*1024**2)
            assert method==[True,True,True,False]
            if target:
                assert tiny==2
                continue
            assert parts==[1,1,1,1] and tiny==1 and other==6
            print('scholar' if scholar else 'main','at threshold',
                  round(factor*8192,3),'MiB vs',f//1024**2,'MiB. Aliases would get',other,'parts')
    # The packing maps whole buckets to consecutive groups, even with duplicate cuts.
    checked=0
    for k in range(1,8):
        for counts in itertools.product([1,2,9],repeat=k):
            plan=s.plan_rows(config.Table.CLAIMS,sum(counts),9*1024**3)
            for n in range(1,k+3):
                groups=replace(plan,parts=n).pack(list(counts))
                assert all(groups) and sum(groups,[])==list(range(k))
                checked+=1
    print('whole buckets, once each in order',checked,'cases')
def run(schema):
    t=config.Table.CLAIMS
    src=Path('chunks-00000-00000.parquet')
    claims=[('Q81','P3106'),('Q82','P31'),('Q80','P31'),('Q81','P31')]
    want=sorted(claims,key=lambda r:r[0])
    pq.write_table(pa.Table.from_pylist([fact(i,p,j) for j,(i,p) in enumerate(claims)],schema=schema),src)
    plan=s.plan_key(t,[src])
    assert plan.rows==4 and plan.parts==1 and plan.in_memory
    print('unmodified plan',plan)
    tiny=s.plan_rows(t,plan.rows,plan.decoded,file_bytes=128)
    assert tiny.parts==2 and tiny.in_memory
    for key,fun,proposed in [('memory',s.sort_in_memory,tiny),
                             ('buckets',s.sort_bucketed,replace(plan,parts=2,in_memory=False,buckets=3))]:
        entries=fun(t,key,[src],proposed)
        assert len(entries)==2
        files=[s._out_dir(t)/key/e['name'] for e in entries]
        parts=[pl.read_parquet(p,columns=['id','property']).rows() for p in files]
        assert sum(parts,[])==want
        n=sum(len({i for i,_ in rows}) for rows in parts)
        assert n==(4 if key=='memory' else 3)
        print(key,parts,'sum distinct per part',n)
        ids=['Q80','Q81','Q82']
        data=Path(key)
        (data/'claims').mkdir(parents=True)
        (data/'claims/all').symlink_to(files[0].parent.resolve(),target_is_directory=True)
        for d in ['labels/en','descriptions/en','links/enwiki']:
            folder=data/d
            folder.mkdir(parents=True)
            pl.DataFrame(dict(id=ids,language='en',value=ids)).write_parquet(folder/'part-0-of-1.parquet')
        cmd=[sys.executable,str(ROOT/'demos/export_bearers.py'),'--data',key,'P3106','--without','P31','--out',key+'.parquet']
        r=subprocess.run(cmd,capture_output=True,text=True)
        if key=='memory':
            assert r.returncode==0,r.stderr
            assert pl.read_parquet(key+'.parquet')['id'].to_list()==['Q81']
            print('--without P31 retained Q81')
        else:
            assert r.returncode!=0 and 'No items have P3106' in r.stderr,r.stderr
            print('--without P31 retained nothing')
    ordered=pa.Table.from_pylist([fact(i,p,j) for j,(i,p) in enumerate(want)],schema=schema)
    with patch.object(s,'row_group_rows',return_value=2):
        entries=s.write_parts(t,'one',ordered,schema,plan)
    file=s._out_dir(t)/'one'/entries[0]['name']
    md=pq.read_metadata(file)
    assert md.num_row_groups==2
    candidates=[md.row_group(j).column(0).statistics for j in range(2)]
    assert all(stat.min<='Q81'<=stat.max for stat in candidates)
    found=pl.scan_parquet(file).filter(pl.col('id')=='Q81').select('property').collect().to_series().to_list()
    assert found==['P3106','P31']
    print('one part, row_group_rows=2, footer ranges',[(x.min,x.max) for x in candidates],'query returned',found)

if __name__=='__main__':
    schema=pq.read_schema(Path(sys.argv[1]).resolve()/'dump/claims/all/part-0-of-1.parquet')
    with TemporaryDirectory() as tmp,chdir(tmp),patch.object(parallel,'FINALISE_WORKERS',2):
        try:
            defaults()
            edges()
            run(schema)
        finally:parallel.shutdown_shared()
