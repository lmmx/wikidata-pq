"""The full-input bench path, on one synthetic dump served by the project's
loopback stand-in. No access to Wikimedia or the Hub. No throughput evidence."""
from pathlib import Path
import contextlib,io,sys,tempfile,json,hashlib,os
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root/'bench/full'),str(root/'scripts')]
import run,report,splice
import test_split_follow as server

def record(p):
    return json.loads(p.read_text())

def changed_input(d,control,base,call):
    import bz2
    # An earlier server offers a shorter but valid input under this date.
    # Fetch it into a different cache. Restore the first server for a stream.
    raw=bz2.decompress(control).splitlines()
    small=b'\n'.join(raw[:1025]+raw[-2:])+b'\n'
    assert len(json.loads(small))==1025
    data=bz2.compress(small)
    assert len(data)<len(control)/10
    early=server.serve(data,hashlib.md5(data).hexdigest(),2_000_000)
    assert early.startswith('http://127.0.0.1:')
    cmd=call.read_text()
    assert base in cmd
    cache=d/'other'
    common=['--release','20261012','--cache',str(cache),'--force']
    try:
        splice.DUMPS_URL=early
        call.write_text(cmd.replace(base,early))
        with contextlib.redirect_stdout(io.StringIO()):run.main(['fetch',*common])
    finally:
        call.write_text(cmd)
        splice.DUMPS_URL=base
    cached=run.cached_dump(cache,'20261012','full')
    assert cached.read_bytes()==data
    out=d/'changed'
    with contextlib.redirect_stdout(io.StringIO()):
        run.main(['run',*common,'--source','stream','--no-cards','--out',str(out),'--interval','.2'])
    result=record(out/'result.json')
    assert result['ok'] and all(result['finalised'].values())
    assert result['post']['stream_dump_sha256']==hashlib.sha256(control).hexdigest()
    assert 'stream_matches_cached' not in result['post']
    assert result['dump']['bytes']==len(data) and result['stream']['bytes']==len(control)
    assert result['per_gb']['bz2_gb']==round(len(data)/1e9,4)
    assert result['per_gb']['total']['cpu_s_per_gb']==round(result['total']['cpu_s']/(len(data)/1e9),1)
    print('Different stream after a valid same-date cache fill: input',len(control),'bytes, denominator',len(data),'cached bytes, ok true.')
    print('CPU seconds per GB inflated by',round(len(control)/len(data),3),'times by this constructed mismatch.')
def main(control):
    data=control.read_bytes()
    # The server implements the bz2 rows and md5sums. There is no SHA1 list.
    server.FORMAT='bz2'
    server.NAME='wikidata-20261012-all.json.bz2'
    base=server.serve(data,hashlib.md5(data).hexdigest(),1_200_000)
    assert base.startswith('http://127.0.0.1:')
    splice.DUMPS_URL=base
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        call=d/'download-dump'
        call.write_text(f'#!{sys.executable}\nfrom wikidata import dump\ndump.DUMPS_URL={base!r}\n'
                        f'dump.PIECE=1048576\ndump.download({base!r})\n')
        call.chmod(0o700)
        for name in ['split-dump','process-wikidata','finalise-wikidata']:
            (d/name).symlink_to(run.BIN/name)
        run.BIN=d
        common=['--release','20261012','--cache',str(d/'store')]
        log=io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                # Only the loopback fixture reaches this forced preflight.
                # The request has size < 25 MB, the default estimate is 103 GB.
                assert len(data)<25_000_000
                run.main(['run',*common,'--source','stream','--no-cards','--keep-dump',
                          '--force','--out',str(d/'stream'),'--interval','.2'])
        except BaseException:
            print(log.getvalue()[-800:],file=sys.stderr)
            raise
        p=run.cached_dump(d/'store','20261012','full')
        side=p.with_name(p.name+'.meta.json')
        assert p.read_bytes()==data and not side.exists()
        rec=record(d/'stream'/'result.json')
        ref=record(control.parents[1]/'computetest'/'named-overlap'/'result.json')
        assert rec['ok'] and all(rec['finalised'].values())
        assert rec['post']['published_digest']==ref['post']['published_digest']
        assert rec['post']['stream_dump_sha256']==hashlib.sha256(data).hexdigest()
        assert 'stream_matches_cached' not in rec['post'] and 'bytes' not in rec['dump']
        assert rec['stream']['bytes']==len(data)
        assert 'modelled_release_linear' not in rec['per_gb']
        assert not Path(record(d/'stream'/'meta.json')['work']).exists()
        assert not (d/'stream'/'net.jsonl').exists()
        timeline=[json.loads(s) for s in (d/'stream'/'timeline.jsonl').read_text().splitlines()]
        series=rec['stream']['series_mb_s_10s']
        assert 1.6<series[1][0]-series[0][0]<4
        assert any(s['watch']['part'] for s in timeline)
        assert timeline[-1]['watch']['dump']==len(data)
        print('loopback whole-input path, 1 MiB pieces, no cards, md5 accepted. Published digest agrees with custom local.')
        print('At interval 0.2 the first "10s" sample spans about 2 s. No net.jsonl or cached SHA comparison on this first run.')
        print('Keep-dump retained the input, work removed. No full metadata sidecar.')
        try:run.main(['run',*common,'--source','local','--out',str(d/'local')])
        except FileNotFoundError as e:assert Path(e.filename)==side
        else:raise AssertionError('metadata-free local run')
        with contextlib.redirect_stdout(log):
            run.main(['fetch',*common,'--force'])
        meta=record(side)
        assert meta['sha1_checked']==False and meta['sha1']==hashlib.sha1(data).hexdigest()
        assert 'sha256' not in meta
        print('Local reuse failed on the missing sidecar. Fresh fetch checked existing md5 and recorded an unverified sha1 with no sha256.')
        changed_input(d,data,base,call)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
