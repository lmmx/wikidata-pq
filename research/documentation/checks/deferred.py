"""Replay deferred bookkeeping with simulated sections and a real round record.
Neither checkout paths nor URLs in the record are used for I/O.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
import contextlib,io,sys,json,subprocess,os,shutil
from inventory import ROOT
sys.path.insert(0,str(Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/'bench'))
import ab,combine,tiers
os.environ.update(HF_HUB_OFFLINE='1')
for name in ('BENCH_LATENCY','BENCH_LOST'):
    os.environ.pop(name,None)

def prepare(record):
    r=deepcopy(record)
    comments={k:['fixture selection'] for k in tiers.SECTIONS}
    r['suite']=dict(name='pr',forced=None,pending=['misfit','evolve'],failed=[],
                    ran=['bz2native'],skipped=['split_gz','overlap'],reasons=comments)
    for arm,info in r['arms'].items():
        info['src']=f'/fixture/{arm}'
    for run in r['runs']:
        for k in list(run):
            if k.startswith(('misfit_','evolve_')):del run[k]
        for name in r['suite']['pending']+r['suite']['skipped']:del run['section_s'][name]
    ab.checks(r)
    assert r['misfit_parity_ok'] is None and r['evolve_parity_ok'] is None
    return r

def exercise(d,r,fail=None):
    calls=[]
    def section(section,name,src,files,out,env,run):
        calls.append((section,run['arm']))
        if section==fail:raise subprocess.CalledProcessError(17,['simulation'])
        run['section_s'][section]=1.0
        run[section+'_parity_ok']=True
    def invoke():
        with patch.object(ab,'run_section',side_effect=section),contextlib.redirect_stdout(io.StringIO()):
            try:ab.resume(d,d)
            except subprocess.CalledProcessError as e:return e.returncode
            except SystemExit as e:return int(e.code)
        raise AssertionError('unexpected return')
    results=d/'results.json'
    results.write_text(json.dumps(r))
    status=invoke()
    assert status==(17 if fail else 0)
    after=json.loads(results.read_text())
    s=after['suite']
    assert s['failed']==([fail] if fail else []) and not s['pending']
    arm_names=list(after['arms'])
    summary=(d/'summary.md').read_text()
    states={sec:combine.section_state(combine.rounds_of(after),sec) for sec in ('misfit','evolve')}
    if fail=='misfit':
        assert sorted(calls)==[('misfit',a) for a in sorted(arm_names)]
        assert all('evolve' not in x['section_s'] and 'evolve_parity_ok' not in x for x in after['runs'])
        assert states['evolve']=='ran' and after['evolve_parity_ok'] is True
        assert tiers.LABELS['evolve']+': ran' in summary
    else:
        assert len(calls)==4
        assert states['evolve']==('failed' if fail else 'ran')
    if fail:
        assert after[fail+'_parity_ok'] is None and ab.passed(after)
        n=len(calls)
        assert invoke()==0 and len(calls)==n
        assert json.loads(results.read_text())['suite']['failed']==[fail]
    print('First error',fail,'calls',len(calls),'status',status,'states',states,
          'evolve flag',after['evolve_parity_ok'],'second resume made no attempts, status 0' if fail else 'initial run complete')
def keys(d):
    project=d/'key'
    project.mkdir()
    for name in ('src','reshape'): (project/name).mkdir()
    for name in ('src/p.py','pyproject.toml','uv.lock','reshape/c.rs','README.md','SHA256SUMS'):(project/name).write_text('old\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
    env.update(GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',GIT_ALLOW_PROTOCOL='file')
    def git(*args):subprocess.run(['git','-c','core.hooksPath=/dev/null',*args],env=env,cwd=project,capture_output=True,check=True)
    def commit():
        git('add','--all')
        git('-c','user.name=Local test','-c','user.email=fixture@example.invalid','commit','-m','fixture')
    def key():return ab.cache_key(project,project)
    git('init','--quiet')
    commit()
    old=key()
    (project/'reshape/c.rs').write_text('new')
    commit()
    assert key()==old
    (project/'src/p.py').write_text('new')
    assert key()==old
    commit()
    assert key()!=old
    new=key()
    (project/'SHA256SUMS').write_text('new')
    assert key()!=new
    print('Cache key ignores committed Rust-only change and uncommitted src change. Committed src and changed checksum list alter it.')

if __name__=='__main__':
    source=Path(sys.argv[1])/'runs/quick'
    base=json.loads(next(source.glob('4b0ce7d*.json')).read_text())[0]
    with TemporaryDirectory() as td:
        d=Path(td)
        for fault in (None,'misfit','evolve'):exercise(d,prepare(base),fault)
        keys(d)
