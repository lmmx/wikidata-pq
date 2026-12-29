"""Offline tests for the benchmark guide. Inputs are the lock and GitHub comparison for the pilot,
local pinned bench-data and results. No measuring, dispatch, posting, staging or queueing.
"""
from contextlib import redirect_stdout
from collections import Counter
from hashlib import sha1
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from store import ROOT,HERE,runs as stored
import json,sys,subprocess,tomllib,tarfile,io,shlex,re,os
sys.path.insert(0,str(ROOT/'bench'))
import bz2threads as threads,ab,parity
pilot,comparison,data,store=map(lambda p:Path(p).resolve(),sys.argv[1:])
def git(*cmd):
    return subprocess.check_output(['git', *cmd],cwd=ROOT)
def lock(version):
    return next(d['version'] for d in tomllib.loads(version.decode())['package'] if d['name']=='mibz2')
def gitblob(b):
    return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
diff=json.loads(comparison.read_text())
# GET https://api.github.com/repos/lmmx/wikidata-pq/compare/<before>...<after>
assert diff['status']=='ahead' and diff['ahead_by']==2 and diff['behind_by']==0
for line in (ROOT/'bench/i9-ladder.tsv').read_text().splitlines():
    if not line.strip() or line.startswith('#'):continue
    step,pr,a,b,left,right=line.split()
    if step=='pilot':
        assert diff['base_commit']['sha']==a and diff['commits'][-1]['sha']==b
        after=pilot.read_bytes()
        assert gitblob(after)=='87406cc046e068267f3ec4972519b35c493ff63a'
        names={p['filename']:p['sha'] for p in diff['files']}
        assert names['reshape/Cargo.lock']==gitblob(after)
        names=set(names)
    else:
        git('merge-base','--is-ancestor',a,b)
        after=git('show',b+':reshape/Cargo.lock')
        names=set(git('diff','--name-only',a,b,'--','src','reshape','bench','pyproject.toml','uv.lock','.github/workflows/bench.yml').decode().splitlines())
    assert names=={'reshape/Cargo.toml','reshape/Cargo.lock'},(b,names)
    assert lock(git('show',a+':reshape/Cargo.lock'))==left and lock(after)==right
    print(step,a[:8],left,b[:8],right,'only manifest and lock in measurement paths')
print('Current',lock((ROOT/'reshape/Cargo.lock').read_bytes()),'pilot lock',gitblob(pilot.read_bytes()))
assert lock((ROOT/'reshape/Cargo.lock').read_bytes())=='0.5.35'
assert 'want=${BZ2_CAP_MIBZ2:-0.5.6}' in (ROOT/'bench/bz2cap.sh').read_text()
for arms in [['auto','1','2','4'],['auto','2','4','6','8','10']]:
    n=len(arms)
    rows=[threads.arm_order(j,arms) for j in range(2*n)]
    assert all(Counter(col)=={key:2 for key in arms} for col in zip(*rows,strict=True))
print('Every arm twice per position at 2n rounds for both different defaults.')
log='with 4 workers and 4 writer threads (0 chunks already written)\nbz2: the native decoder, 2 threads'
assert threads.checked(log,'auto')['threads_used']==2
for badlog,arm in [(log,'4'),(log.replace('(0','(1'),'auto'),(log.replace('native','lbzip2'),'auto')]:
    try:threads.checked(badlog,arm)
    except SystemExit:pass
    else:raise AssertionError
values=[dict(arm=a,round=i,wall=w,cpu=c) for a,series in [('auto',[(10,3),(10,5),(10,4)]),('4',[(7,9),(9,7),(11,8)])] for i,(w,c) in enumerate(series)]
assert 'within noise' in threads.change(threads.paired(values,'4','wall'))
print('Fastest median 9 vs 10.',threads.change(threads.paired(values,'4','wall')),threads.efficiency(values,'4'))
with TemporaryDirectory() as d:
    t=Path(d)
    target=t/'sample'
    target.mkdir()
    for n in [49*2**20,49*2**20+1,50*2**20]:
        with (target/str(n)).open('wb') as f:f.truncate(n)
    (target/'link').symlink_to(target/str(49*2**20))
    subprocess.run(['bash',ROOT/'bench/bundle.sh',target],capture_output=True,check=True)
    with tarfile.open(target.with_suffix('.tar.gz')) as tar:
        assert tar.getnames()==['sample/'+str(49*2**20)]
    print('bundle.sh includes 49 MiB, excludes 49 MiB + 1 byte and 50 MiB and symlink.')
    guide=(HERE/'drafts/bench/README.md').read_text()
    program=re.search(r'\x60{3}sh\n(.*?)\x60{3}',guide,re.S)[1]
    subprocess.run(['bash','-n'],input=program,text=True,check=True)
    cmd=shlex.split(program[program.index('.venv/bin/python bench/ab.py'):].replace('\\\n',''))
    assert cmd[:2]==['.venv/bin/python','bench/ab.py']
    # Keep the real argument parser, corpus footer reads, result preparation and rendering.
    # Substitute only the worktree paths, identity and measurement calls with archived data.
    args=[{'../data':str(data),'$out':str(t/'result'),'before=../before':'before='+str(ROOT),'after=.':'after='+str(ROOT)}.get(s,s) for s in cmd[1:]]
    half=next(h for e,p,hs in stored(store) if e['commit'].startswith('4b0ce7d') for h in hs if h['order']=='forward')
    def run_once(name,checkout,files,out,keep,sections):
        arm=name.split('_')[0]
        assert keep and [Path(f).stem for f in files]==['c0','r50','s30','s90'] and sections==ab.SECTIONS
        (out/(name+'.keep')).mkdir()
        return {k:v for k,v in next(r for r in half['runs'] if r['arm']==arm).items() if k not in ('arm','round')}|{'chunks':[{}],'samples':[{}]}
    with patch.object(sys,'argv',args),patch.object(ab,'run_once',run_once),patch.object(ab,'packages',return_value=half['arms']['before']['packages']),patch.object(ab,'machine',return_value=half['machine']),patch.object(ab,'fingerprint',return_value=dict(polars='2.0.0')),patch.object(ab,'compare',return_value=half['parity']['after']),redirect_stdout(io.StringIO()):
        try:ab.main()
        except SystemExit as ex:assert ex.code==0
        else:raise AssertionError
    res=json.loads((t/'result/results.json').read_text())
    assert res['rounds']==1 and res['order']=='forward' and res['suite']['name']=='full'
    assert res['workload']==half['workload'] and all('samples' not in r and 'chunks' not in r for r in res['runs'])
    assert (t/'result/summary.md').stat().st_size
    print('Local example syntax, real CLI parser, actual Parquet footers, one forward job, full checks and output shapes with measurement calls substituted.')
    assert all(key in guide for key in ['49 MiB','0.5.35','0.5.6','1,300','−47.65%','−0.195%','1,175,112','199,569','2,884','139,380'])
