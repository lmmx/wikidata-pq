"""Specific adversarial fixtures for the compute bench. Local paths only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace as NS
import bz2, contextlib, hashlib, io, json, math, os, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'bench/full'))
import run,standin,report

def expect(f,kind=SystemExit):
    try:f()
    except kind as e:return str(e)
    raise AssertionError('unexpected success')

def placement(d):
    root=d/'fakehub'
    api=standin.LocalHub(root)
    here=root/'permutans__wikidata-claims/build-20261019/chunk.parquet'
    def post():
        return report.post_checks(d,root,'20261019')
    f=d/'sample'
    f.write_bytes(b'old')
    api._place(f,here)
    assert f.samefile(here)
    with patch('os.link',side_effect=OSError('no link')):
        api._place(f,d/'copy')
    assert not f.samefile(d/'copy') and (d/'copy').read_bytes()==b'old'
    api._place(f,d/'removed')
    (d/'removed').unlink()
    before=post()
    assert [before[k] for k in ('placed_files','placed_copies','placed_checked','placed_changed')]==[3,1,2,0]
    here.with_name('README.md').write_text('not parquet')
    assert post()==before
    s=here.stat()
    digest=api._sha256(here)
    here.write_bytes(b'new')
    os.utime(here,ns=(s.st_atime_ns,s.st_mtime_ns+1_000_000_000))
    assert post()['placed_changed']==1
    os.utime(here,ns=(s.st_atime_ns,s.st_mtime_ns))
    after=post()
    assert after['placed_changed']==0 and after['published_digest']!=before['published_digest']
    assert api._sha256(here)==digest!=hashlib.sha256(here.read_bytes()).hexdigest()
    print('3 placements including a forced copy and a deleted path, 2 checked. README change ignored.')
    print('New mtime detected. Equal-length rewrite with restored mtime missed, including by cached SHA. Post digest differs.')

def preflight(d):
    N=103_488_697_311
    a=NS(force=False,label='full',disk_factor=2.9)
    for local in (True,False):
        n=math.ceil(N*(2.9 if local else 3.9)+10e9)
        with contextlib.redirect_stdout(io.StringIO()),patch('shutil.disk_usage',return_value=NS(free=n-1)):
            assert 'refusing' in expect(lambda:run.preflight(a,d,N,local))
            a.force=True
            assert run.preflight(a,d,N,local)['needed_bytes']==n-1
            a.force=False
        with contextlib.redirect_stdout(io.StringIO()),patch('shutil.disk_usage',return_value=NS(free=n)):
            run.preflight(a,d,N,local)
        print('full',('local' if local else 'stream'),'first passing free byte',n,'(integer field floors the fractional requirement)')
    a.label='custom-example'
    with contextlib.redirect_stdout(io.StringIO()),patch('shutil.disk_usage',return_value=NS(free=2900)):
        assert run.preflight(a,d,1000,True)['needed_bytes']==2900
    print('scaled local accepted at 2.9 times 1,000 bytes, no 10 GB margin')
    args=['run','--release','20261019','--custom','one']
    assert 'local dump' in expect(lambda:run.main(args+['--source','stream']))
    assert 'one of' in expect(lambda:run.main(args+['--windows','2']))
    print('custom with stream, custom with windows refused')
    for x in (0.,1.,3.39,3.4):
        desc=report._bound(x,4,{'iowait':.19,'idle':.1},0)
        assert desc.startswith('disk' if x<3.4 else 'CPU, every')
    print('4 CPUs, 19% iowait. Bound at 3.39 cores is disk, 3.4 CPU (priority of the first test).')

def caching(d):
    a=NS(cache=d/'cache',release='20261019',custom='demo',file=d/'input')
    a.file.write_bytes(bz2.compress(b'[\n]\n'))
    with contextlib.redirect_stdout(io.StringIO()):
        p=run.fetch(a)
        digest=json.loads(p.with_name(p.name+'.meta.json').read_text())['sha256']
        old=p.read_bytes()
        a.file.write_bytes(bz2.compress(b'[]\n'))
        assert run.fetch(a).read_bytes()==old
        p.write_bytes(b'truncated')
        assert run.fetch(a).read_bytes()==b'truncated'
        assert digest!=hashlib.sha256(p.read_bytes()).hexdigest()
    print('cache hit ignored replacement source, then accepted truncated cached bytes with the old sidecar')

def compare(d):
    def pair(inc):
        dirs=[d/'a',d/'b']
        for (p,source,t) in zip(dirs,['local','stream'],[20,20+inc]):
            p.mkdir(exist_ok=True)
            rec=dict(source=source,label='test'+source,orchestration='overlap',total={'wall_s':t,'cpu_s':1},stages=[],
                     stream={'download_wall_s':10})
            (p/'result.json').write_text(json.dumps(rec))
        return report.compare(*dirs)
    assert '150%' in pair(-5) and '-50%' in pair(15)
    print('compare with unlike labels, 10 s download and wall deltas -5 or +15 s reports 150% or -50%')

def repair(path):
    from seed import item, line
    p=path/'slice.json.bz2'
    lines=bz2.decompress(p.read_bytes()).splitlines()
    assert len(lines)==50002 and json.loads(lines[-2])['id']=='Q50000'
    # Add just the label source needed by every scholarly P31. Keep row counts.
    lines[-2]=line(item(13442814))
    (path/'with-label.json.bz2').write_bytes(bz2.compress(b'\n'.join(lines)+b'\n'))
    print('control input replaced last entity Q50000 with Q13442814, a labelled main entity with a P31 pointing to Q5')

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        placement(d)
        preflight(d)
        caching(d)
        compare(d)
    if len(sys.argv)>1:repair(Path(sys.argv[1]))
