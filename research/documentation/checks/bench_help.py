"""Replay local CLI entry points from a scratch copy with the proposed text.
All result files read by the commands are temporary copies. No service calls.
"""
from pathlib import Path
import json,subprocess,tempfile,shutil,sys,os,bz2,gzip
import pyarrow as pa,pyarrow.parquet as pq
from inventory import ROOT,HERE
from propose import help_text,reports

def main(work,store):
    bench=work/'bench'
    shutil.copytree(ROOT/'bench',bench,ignore=shutil.ignore_patterns('__pycache__','.venv','results'))
    f=help_text(['help_bench','help_full','help_models'])
    for p,s in (f.edits|reports(f.edits).edits).items():
        (work/p).write_text(s)
    env={k:v for k,v in os.environ.items() if not k.startswith(('GITHUB_','GH_','BENCH_','WIKIDATA_','GIT_'))}
    env.update(HF_HUB_OFFLINE='1',WIKIDATA_RELEASE='20261012',PYTHONPATH=str(ROOT/'src'),GIT_ALLOW_PROTOCOL='file')
    def run(script,*args,rc=0):
        p=subprocess.run([sys.executable,script,*args],cwd=work,text=True,env=env,capture_output=True)
        assert p.returncode==rc,(script,p.returncode,p.stderr[-700:],p.stdout[-400:])
        return p.stdout
    for cli,word in [('ab','Attempt pending sections'),('tiers','--body-file'),('bz2threads','no scatter estimate')]:
        assert word in ' '.join(run(bench/(cli+'.py'),'--help').split())
    run(bench/'primer.py','0.01')
    assert run(bench/'version.py').strip()=='18.0.0'
    assert json.loads(run(bench/'tiers.py',ROOT,ROOT))['inline']==['split_gz','overlap','misfit','evolve','bz2native']
    assert json.loads(run(bench/'tiers.py',ROOT,ROOT,'--suite','pr','--label','bench:full'))['deferred']==['split_gz','overlap','misfit','evolve']
    print('Help screens, small primer, harness version and two tier CLI examples passed')
    run(bench/'test_dumpslice.py','-v')
    sys.path[:0]=[str(bench),str(ROOT/'src')]
    os.environ.update(HF_HUB_OFFLINE='1',WIKIDATA_RELEASE='20261012')
    import dumpslice as ds
    from wikidata import dump
    original=(bench/'testdata/Q52734216.json').read_bytes().rstrip()
    row=dump.entity_row(json.loads(original),[0],{'entity':set(),'sitelink':set()})
    pq.write_table(pa.Table.from_pylist([dict(zip(dump.COLUMNS,row))]),work/'row.parquet')
    run(bench/'dumpslice.py','small.json.bz2','row.parquet')
    standard=b'[\n'+original+b'\n]\n'
    assert bz2.decompress((work/'small.json.bz2').read_bytes())==gzip.decompress((work/'small.json.gz').read_bytes())==standard
    assert json.loads(bz2.decompress((work/'small.orjson.json.bz2').read_bytes()))==json.loads(standard)
    marked=json.dumps({'a':'\0F7\0','b':'\0F7x\0'}).encode()
    assert json.loads(ds.dump_escaped(marked))=={'a':7,'b':'\0F7x\0'}
    assert ds.php_float('0.0000277778')=='2.77778e-5' and ds.php_float('52.0')=='52.0'
    print('Shipped Q52734216 test and CLI in both compressions byte-exact. Alternative spelling parses to same object.')
    print('Literal NUL F7 NUL string becomes integer 7. Adjacent nonmatching string survives.')
    part=work/'kept/final/labels/en/part.parquet'
    part.parent.mkdir(parents=True)
    pq.write_table(pa.table({'id':['Q1','Q2'],'value':['a','b']}),part)
    run(bench/'parity.py','fingerprint','kept','fp.json')
    a=json.loads((work/'fp.json').read_text())
    assert list(a['final'])==['labels/en']
    a['polars']='different'
    candidate=work/'fp2.json'
    candidate.write_text(json.dumps(a))
    assert json.loads(run(bench/'parity.py','compare','fp.json','fp2.json'))['ok']
    a['final']['labels/en'][0]+=1
    candidate.write_text(json.dumps(a))
    assert not json.loads(run(bench/'parity.py','compare','fp.json','fp2.json',rc=1))['ok']
    print('parity.py accepted changed Polars version field alone. Count change failed with status 1.')
    raw=json.loads(next((store/'runs/quick').glob('4b0ce7d*.json')).read_text())
    names=[]
    for i,r in enumerate(raw):
        t=work/f'{i}.json'
        t.write_text(json.dumps(r))
        names.append(t)
    run(bench/'combine.py','3','summary.md',*names)
    assert '2.14×' in (work/'summary.md').read_text()
    run(bench/'combine.py','3','one.md',names[0])
    assert 'No round has both its halves.' in (work/'one.md').read_text()
    out=work/'store'
    out.mkdir()
    for i in range(2):
        r=json.loads(run(bench/'record.py',out,'https://fixture.invalid/run',*names))
        assert round(r['speed'],3)==1.169
        if i==0:(out/'runs/quick'/(r['commit']+'.json')).write_text('[]')
    run(bench/'record.py',out,'--view')
    assert len((out/'records.jsonl').read_text().splitlines())==2
    assert len(list((out/'runs/quick').glob('*.json')))==1
    assert json.loads(next((out/'runs/quick').glob('*.json')).read_text())==raw
    print('combine.py used six jobs and withheld an orphan. Two record calls made two entries and replaced one JSON file.')
    assert run(HERE/'checks/deferred.py',store,bench)==(HERE/'evidence/deferred.txt').read_text()
    print('Same deferred failure, control and cache results with the proposed text')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:main(Path(tmp),Path(sys.argv[1]).resolve())
