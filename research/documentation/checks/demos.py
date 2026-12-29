"""Run demo CLIs and shell drivers in scratch, with a deliberately split subject."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os,sys,subprocess,shutil,json,re
import polars as pl
import pyarrow.parquet as pq
import pyarrow as pa
ROOT=Path(__file__).resolve().parents[3]
source=Path(sys.argv[1]).resolve()/'dump'
assert (source/'claims/all/part-0-of-1.parquet').is_file()
os.environ.update(HF_HUB_OFFLINE='1',POLARS_MAX_THREADS='2')
work=TemporaryDirectory()
base=Path(work.name)
src=base/'demos'
shutil.copytree(ROOT/'demos',src,ignore=shutil.ignore_patterns('output','__pycache__'))
if '--draft' in sys.argv:
    from propose import help_text
    for p,s in help_text(['help_demos']).edits.items():
        (base/p).write_text(s)
    print("proposed demo help in scratch copy")
data=base/'data'
shutil.copytree(source,data)
def run(args):
    p=subprocess.run(args,cwd=base,capture_output=True,text=True,timeout=45,env=dict(os.environ,DATA=str(data),PYTHON=sys.executable))
    if p.returncode:
        print(p.stdout[-650:],p.stderr[-1250:],file=sys.stderr)
        raise RuntimeError(args)
    return p.stdout
def cli(name,*args):
    return run([sys.executable,'demos/'+name+'.py',*args,'--data',str(data)])

before=cli('item','Q42')
assert '7 statements on 7 properties' in before and 'P450' not in before and 'P17 ' not in before and 'metre' in before,before
print('item Q42 (fixture, en then mul) displays 7 of 9. Loses null datatype and French text.')
# Use the release schema for a synthetic, fully local set of queries.
path=data/'claims/all/part-0-of-1.parquet'
t=pq.read_table(path)
rows=t.to_pylist()
def time(y):
    return {'time':f'+{y:04}-01-01T00:00:00Z','precision':{'precision__integer':9}}
def insert(i,prop,value,rank='normal',qual=None):
    def snack(p,v):
        fmt,dt=('wikibase-entityid','wikibase-item') if 'id' in v else ('time','time') if 'time' in v else ('quantity','quantity') if 'amount' in v else ('string','external-id')
        return dict(property=p,snaktype='value',datatype=dt,datavalue=v,datavalue_type=fmt)
    parts=[dict(key=p,value=[snack(p,v)]) for p,v in qual.items()] if qual else None
    rows.append(dict(id=i,statement_id=f'{i}$t{len(rows)}',rank=rank,statement_type='statement',qualifiers=parts,**snack(prop,value)))
def entity(i,p,v,**kw):insert(i,p,{'id':v},**kw)
def string(i,p,v):insert(i,p,{'datavalue__string':v})
def quantity(i,p,a,u,**kw):insert(i,p,{'amount':f'+{a}','unit':u},**kw)
for item in ['Q183','Q30','Q142']:
    entity(item,'P150','Q64')
    quantity(item,'P1082',505,'1',qual={'P585':time(2024)})
entity('Q64','P36','Q42')
quantity('Q64','P1082',500,'1',qual={'P585':time(2001)})
quantity('Q64','P1082',504,'1',qual={'P585':time(2026)})
quantity('Q64','P1082',513,'1',rank='preferred',qual={'P585':time(2020)})
quantity('Q64','P2046',1500,'http://www.wikidata.org/entity/Q35852')
for i in ['Q84','Q1741']:
    insert(i,'P571',time(1901))
    quantity(i,'P1082',100,'1',qual={'P585':time(1910)})
    quantity(i,'P2048',196,'http://www.wikidata.org/entity/Q11573',qual={'P585':time(1931)})
entity('Q517','P22','Q21')
entity('Q517','P25','Q22')
entity('Q21','P25','Q22')
entity('Q22','P25','Q517')
entity('Q517','P25','Q31',rank='deprecated')
for ident in ['Q21','Q22','Q517']:insert(ident,'P569',time(1900))
for i in ['P6200','P3106']:
    entity(i,'P31','Q105946994')
    entity(i,'P1629','Q1991')
    string('Q81',i,'topic1')
entity('P3106','P31','Q52063969')
entity('Q1991','P17','Q30')
for pid,val in [('P1617','fake'),('P8814','value-n'),('P2671','/m/test'),('P2534','V')]:
    string('Q81',pid,val)
entity('Q81','P31','Q810')
entity('Q810','P279','Q8366')
entity('Q810','P279','Q24034552')
entity('Q8366','P279','Q810')
entity('Q900','P279','Q8366',rank='deprecated')
entity('Q81','P2579','Q42')
entity('Q81','P138','Q5')
entity('Q81','P61','Q5')
entity('Q81','P5008','Q8487137',qual={'P10714':{'id':'Q3'}})
entity('Q810','P6104','Q8487137')
insert('Q81','P575',time(1950))
string('Q81','P3752','O(1)')
rows.sort(key=lambda r:r['id'])
def save(seq,p):pq.write_table(pa.Table.from_pylist(seq,schema=t.schema),p)
save(rows,path)
ids=sorted(set(r['id'] for r in rows)|{'Q105946994','Q8487137','Q24034552','P2579'})
for k in ('en','fr','de'):
    (data/'descriptions'/k).mkdir(exist_ok=True)
    pl.DataFrame({'id':ids,'language':k,'value':['studied by' if i=='P2579' else 'Outlet' if i=='Q1991' else i+' name' for i in ids]}).write_parquet(data/'labels'/k/'part-0-of-1.parquet')
    pl.DataFrame({'id':ids,'language':k,'value':'fixture'}).write_parquet(data/'descriptions'/k/'part-0-of-1.parquet')
    pl.DataFrame({'id':ids,'site':k+'wiki','title':'page','badges':[[]]*len(ids)}).write_parquet(data/'links'/(k+'wiki')/'part-0-of-1.parquet')
# Check driver scripts using only these scratch paths. No viewer or installation.
shells=sorted(src.glob('*.sh'))
for s in shells:
    run(['bash','-n',str(s)])
    if not s.name.endswith('_view.sh'):
        run(['bash',str(s)])
print(len(shells),'shell drivers checked for syntax,',len([s for s in shells if not s.name.endswith('_view.sh')]),'executed in isolation')
out=src/'output'
assert len(list(out.glob('*.stdout')))==17
assert all(p.stat().st_size for p in out.glob('*.stdout'))
assert '1 algorithms' in (out/'algorithms.stdout').read_text()
div=(out/'divisions.stdout').read_text()
assert '513' in div and '2020' in div and '15' in div,div
timeline=(out/'timeline.stdout').read_text()
assert '196' in timeline and 'metre' not in timeline and '1901' in timeline and '█' in timeline,timeline
assert cli('news_ids','--ids-only').strip()=='P3106 P6200'
assert 'Q64' in cli('item','Q64','--lang','de')
cli('ancestors','Q517','--lang','fr','--csv',str(base/'anc.csv'))
anc=pl.read_csv(base/'anc.csv')
print('Ancestors of synthetic Q517 with cycles and deprecated parent',anc.shape,anc.columns)
assert 'Q21' in (base/'anc.csv').read_text() and 'Q31' not in (base/'anc.csv').read_text()
formula=pl.read_parquet(out/'formulas.parquet')
topics=pl.read_parquet(out/'news_topics.parquet')
assert formula.height==topics.height==1 and 'studied by' in formula.columns
print('timeline omits unit despite URI match available. Preferred 2020 beats normal 2026. 1500 ha → 15 km².')
assert topics.row(0,named=True)['n_outlets']==2 and topics['outlets'][0]=='Outlet'
print('export counts two properties, one outlet label. Formula column named from P2579 label.')
if '--viewer' in sys.argv:
    atlas_python,atlas_deps,atlas_wheel=sys.argv[-3:]
    r=subprocess.run([atlas_python,str(Path(__file__).with_name('viewer.py').resolve()),atlas_wheel],
                     env=os.environ|dict(PYTHONPATH=atlas_deps,XDG_CACHE_HOME=str(base/'cache')),
                     cwd=base,text=True,check=True)
if '--examples' in sys.argv:
    import ast,shlex
    n=0
    scripts=[]
    for demo_py in sorted(src.glob('*.py')):
        if demo_py.stem=='classes':continue
        desc=ast.get_docstring(ast.parse(demo_py.read_text()),clean=False)
        assert desc.splitlines()[0][:40] in re.sub(r'\s+',' ',cli(demo_py.stem,'--help'))
        for line in desc.splitlines():
            if not line.startswith('    python '):continue
            line=line.replace('$(python demos/news_ids.py --ids-only)',cli('news_ids','--ids-only').strip())
            cmd=shlex.split(line,comments=True)
            assert cmd[:2]==['python','demos/'+demo_py.name] or cmd[:2]==['python','demos/bearers.py']
            if '--data' not in cmd:cmd.extend(['--data',str(data)])
            else:cmd[cmd.index('--data')+1]=str(data)
            run([sys.executable,*cmd[1:]])
            n+=1
        scripts.append(demo_py.stem)
    print('Help for',len(scripts),'scripts and',n,'Python invocations in docstrings passed')
# Subject crossing one boundary. File-local hits and facts no longer coincide.
split=next(i for i,r in enumerate(rows) if r['id']=='Q81' and r['property']=='P31')
path.unlink()
save(rows[:split],path.parent/'part-0-of-2.parquet')
save(rows[split:],path.parent/'part-1-of-2.parquet')
cli('export_bearers','P3106','--without','P31','--out',str(base/'test.parquet'))
split_topics=pl.read_parquet(base/'test.parquet')
assert split_topics.height==1 and split_topics['kind'][0] is None and topics['kind'][0] is not None
n=len(set(r['id'] for r in rows if r['rank']!='deprecated'))
demo=(ROOT/'research/documentation/drafts/demos/README.md').read_text()
edges,code=re.findall(r'`{3}python\n(.*?)\n`{3}',demo,re.S)
(base/'wikidata').mkdir()
(base/'wikidata'/'20260928').symlink_to(data)
import contextlib,io
with contextlib.chdir(base):
    g={}
    report=io.StringIO()
    with contextlib.redirect_stdout(report):
        exec(edges,{})
    assert report.getvalue().strip()=="Q81 continues into part-1-of-2.parquet"
    print("Draft footer comparison finds Q81 at the boundary.")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code,g)
    assert g['kept'].collect().height==0
    print('Draft whole-table anti join excludes Q81 across file boundary.')
    import shlex
    for line in re.search(r'`{3}sh\n(.*?)\n`{3}',demo,re.S)[1].splitlines():
        run([sys.executable,*shlex.split(line)[1:]])
    print('Four documented demo commands run from the short-directory layout.')
assert f'{n+1} entities have statements' in cli('properties')
print('P3106 and P31 split across files. --without P31 retains Q81, loses kind. properties counts',n+1,'for',n,'subjects.')
sys.path.insert(0,str(src))
from classes import Local
c=Local(data,'en').subclasses('Q8366')
assert c['id'].to_list()==['Q8366','Q810']
print('Nondeprecated P279 traversal terminates through cycle and excludes deprecated edge.')
work.cleanup()
