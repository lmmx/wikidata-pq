"""Test the posted PyArrow reproductions and the arithmetic visible in demo stdout."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,shutil,sys,re,ast
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
src=ROOT/'docs/pyarrow_bug_report'
def py(file,cwd):
    return subprocess.run([sys.executable,file],capture_output=True,text=True,cwd=cwd,timeout=30)
def fenced(src):
    return re.findall(r'^\x60{3}(\w*)\n(.*?)^\x60{3}',src,re.S|re.M)
orig=(src/'README.md').read_text()
with TemporaryDirectory() as tmp:
    examples=[s for k,s in fenced(orig) if not k]
    for file,n,offset in [('repro.py',1,0),('matrix.py',0,1),('repro_parquet.py',0,2)]:
        shutil.copy2(src/file,tmp)
        p=py(file,tmp)
        assert p.returncode==n,p.stderr
        got=p.stdout.removeprefix("pyarrow 25.0.1\n") if offset==1 else p.stdout
        assert got.strip()==examples[offset].strip(),got
        print(file,'expected exit',n,'body matches posted output')
    import pyarrow as pa
    assert pa.__version__=='25.0.1'
    import pyarrow.compute as pc
    s=pa.struct([('a',pa.int64()),('n',pa.null())])
    # The unsliced length needn't differ from the cast argument's. Slices have an offset.
    for x in [pa.array([[{'a':1},{'a':2}]],pa.list_(s)),pa.array([{'a':1},{'a':2}],s).slice(1)]:
        y=pc.cast(x,x.type)
        try:y.validate(full=True)
        except pa.ArrowInvalid as e:assert '1 < 2' in str(e)
        else:raise AssertionError()
    # Check a list with fewer structs than rows, not one of the posted cases.
    a=pa.array([None,None,[{'a':1}]],pa.list_(s))
    b=pc.cast(a,a.type)
    b.validate(full=True)
    assert b.equals(a)
    print('3 rows, 1 struct, validation succeeds. Exposed null child length',len(b.values.field('n')))
    for k,s in fenced((HERE/'drafts/docs/pyarrow_bug_report/README.md').read_text()):
        if k=='python':
            file=Path(tmp)/'fence.py'
            file.write_text(s)
            p=py(file,tmp)
            assert p.returncode==1 and 'ArrowInvalid' in p.stderr and '1 < 2' in p.stderr,p.stderr
    print('Both revised fences independently raise the documented validation error')
historic=subprocess.check_output(['git','show','0f00e15:src/wikidata/process.py'],cwd=ROOT,text=True)
dv=next(n.value.args[0] for n in ast.parse(historic).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='DV_SCHEMA')
fields=[n.value for n in dv.keys]
assert len(fields)==18 and fields.index('altitude')==16
print('0f00e15 historical source schema',len(fields),'fields, altitude at child index 16')
P=ROOT/'demos/output'
files={p.stem:p.read_text() for p in P.glob('*.stdout')}
assert len(files)==17
def section(s,n=0):
    parts=re.findall(r'^╞.*?\n(.*?)^└',s,re.S|re.M)
    return [[x.strip() for x in row.strip('│').split('┆')] for row in parts[n].splitlines() if row.startswith('│') and row.strip('│').split('┆')[0].strip()]
def count(t):return int(t.replace(',',''))
totals={}
for stem,s in sorted(files.items()):
    if stem.startswith('divisions'):
        t=section(s)
        assert len(t)==int(re.search(r': (\d+) divisions',s)[1])
        n=sum(count(row[2]) for row in t if row[2]!='null')
        assert n==count(re.search(r'add up to ([\d,]+)',s)[1])
        totals[stem]=n
        print(stem,len(t),'rows, population total',n)
    elif stem.startswith('timeline'):
        assert len(section(s))==count(re.search(r'([\d,]+) dated',s)[1])
        bars=[(count(line.split()[-2]),len(line.split()[-1])) for line in s.splitlines() if '█' in line]
        assert len(bars)==count(re.search(r'Population, ([\d,]+)',s)[1])
        high=max(x[0] for x in bars)
        assert all(max(1,round(40*v/high))==n for v,n in bars)
        print(stem,len(section(s)),'dated,',len(bars),'population bars match')
    elif stem in ['bbc_things','bbc_news_topics','knowledge_graph','wordnet','news_topics']:
        m=re.search(r'([\d,]+) items have .*?, ([\d.]+)% of the ([\d,]+) entities with statements; ([\d,]+) of them \(([\d.]+)%\)',s)
        n,den,site=map(count,[m[1],m[3],m[4]])
        assert round(n/den*100,2)==float(m[2]) and round(site/n*100,1)==float(m[5])
        print(stem,n,'both reported proportions agree with printed inputs')
assert totals['divisions']==totals['divisions-Q183-lang-de']
news={r[0]:count(r[2]) for r in section(files['news_ids'])}
assert len(news)==81 and news['P6200']==9789
for row in section(files['news_topics']):
    assert count(row[2])==news[row[0]] and round(news[row[0]]/94834*100,1)==float(row[3])
print('news_ids all 81 property keys and displayed news_topics top rows reconciled')
for r in section(files['properties']):
    assert round(count(r[2])/73733873*100,1)==float(r[3]) and round(count(r[4])/count(r[2]),1)==float(r[5])
assert len(section(files['algorithms'],1))==68
assert any(x[0]=='WikiProject Mathematics' and count(x[1])==75250+121296 for x in section(files['wikiprojects']))
for k in ['concepts','algorithms']:
    s=files[k]
    assert len(set(re.findall(r'([\d,]+) classes',s)))==1
print('properties displayed rates, algorithms complexity rows, class header counts and WikiProject member subtraction agree')
