"""Local-only operator cases. Synthetic file listings and mtime clock."""
import os, sys, tempfile, runpy, json, io, contextlib, statistics, itertools, csv
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
for k in list(os.environ):
    if k.startswith("WIKIDATA_"): del os.environ[k]
os.environ['HF_HUB_OFFLINE']='1'
import httpx
import polars as pl
from wikidata import config, state
from wikidata.pull import core, download, prefetch
from huggingface_hub.errors import HfHubHTTPError
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
import release_eta as eta

def older():
    assert not config.RELEASE and len(config.Table)==6
    src=Path('src')
    book=Path('book')
    name='chunk_7.parquet'
    state.init_files([Path(name)],book)
    repo='example/copy'
    f=src/'huggingface_hub'/repo/'data'/name
    f.parent.mkdir(parents=True)
    def pull():
        with contextlib.redirect_stdout(io.StringIO()): core.pull_chunk(7,book,src,repo)
    def snapshot(**kw):
        assert state.get_file_step(name,book)==state.Step.PULL
        assert kw['allow_patterns']==['data/'+name] and kw['root_data_dir']==f.parent.parent
        f.write_bytes(b'123')
    with patch.object(core,'_expected_sizes',return_value=pl.DataFrame({'file':[name],'size':[3]})), patch.object(core,'download_files',side_effect=snapshot) as d:
        f.write_bytes(b'1')
        assert prefetch._chunk_is_complete(src,repo,7,book)
        f.write_bytes(b'123')
        pull()
        assert d.call_count==1
        f.unlink()
        (src/name).write_bytes(b'456')
        pull()
        assert d.call_count==1 and not f.exists()
        (src/name).unlink()
    print('one byte satisfies prefetch count, full mirror alone still calls download, same-length loose file suppresses it')
    with patch.object(core,'_expected_sizes',return_value=pl.DataFrame({'file':['other'],'size':[3]})),patch.object(core,'download_files',side_effect=snapshot) as d:
        try: pull()
        except RuntimeError as e: assert 'Verification failed' in str(e) and d.call_count==1
        else: raise AssertionError
    print('missing listing row detected at post-check after requested download')
    for error,n in [(HfHubHTTPError("401 (simulated)",response=httpx.Response(401,request=httpx.Request("GET","https://example.invalid"))) ,12),(ValueError('bad'),1)]:
        with patch.object(download,'snapshot_download',side_effect=error) as s, patch.object(download.time,'sleep') as wait,contextlib.redirect_stdout(io.StringIO()):
            try: download.download_files(repo,src,['data/'+name],7)
            except RuntimeError: pass
            else: raise AssertionError
        assert s.call_count==n and sum(c.args[0] for c in wait.call_args_list)==(11010 if n==12 else 0)
    print('HTTP exception 12 attempts and 11,010 s scheduled delays, ValueError 1 attempt')

def monitor():
    with patch.object(eta,'RELEASES',Path('releases')),patch.object(eta.time,'time',return_value=1000),patch.object(eta,'hub_bytes',side_effect=AssertionError):
        assert eta.rate([(940,900),(960,100),(990,200)],100)==21600
        assert not eta.rate([(950,90)],100) and not eta.rate([(950,500),(950,10)],100)
        R='20990101'
        for name in ('main','scholar'):
            s=eta.Set(R,name,100)
            for p in (s.dir/'data',s.dir/'audit/claims',s.state):p.mkdir(parents=True)
            (s.dir/'data/manifest.jsonl').write_text(json.dumps(dict(chunk=0,bytes=100,claims_bytes=900))+'\n')
            if name=='main':
                (s.state/'groups.jsonl').write_text(json.dumps(dict(first=0,last=0,stage='done'))+'\n')
                assert s.processing()[0]
            else:
                path=s.dir/'audit/claims/chunk_0.parquet'
                path.touch()
                os.utime(path,(950,950))
                passed,msg=s.processing()
                assert not passed and 'nothing finished' in msg and '1 of 1' in msg
                (s.state/'claims_labels_build.jsonl').write_text('{"stage":"staged"}\n')
                assert s.refs()[0] and s.claims_labels_build()[0]
        with patch.object(sys,'argv',['release_eta.py',R]),contextlib.redirect_stdout(io.StringIO()) as out:
            eta.main()
        lines=out.getvalue().splitlines()
        assert any('▶  process scholar' in l for l in lines) and any('·  process main' in l for l in lines)
        print('main complete still shown with dot after first incomplete scholar. One audit file, no rate.')
        print('100 and 200 bytes after initial event, 50 seconds → 21,600 bytes/h')
        with patch.object(eta,'steps',return_value=[('one',lambda:(True,''))]),patch.object(sys,'argv',['release_eta.py',R]),contextlib.redirect_stdout(io.StringIO()) as out:
            eta.main()
        assert out.getvalue().count('?  promote')==2

def listings():
    d=ROOT/'scripts/source_size'
    def rows(p):
        with (d/p).open() as file:return list(csv.DictReader(file))
    current=rows('chunk_totals.csv')
    assert [int(r['chunk_index']) for r in current]==list(range(7449))
    a=[int(r['size_bytes']) for r in current]
    assert all(abs(int(r['size_bytes'])/2**30-float(r['size_gb']))<=0.00005 for r in current)
    print('2026-09-27, count, sum bytes, GiB, mean/median/min/max bytes, ratio',len(a),sum(a),sum(a)/2**30,statistics.mean(a),statistics.median(a),min(a),max(a),max(a)/min(a))
    old=rows('old/full_file_sizes.csv')
    totals=rows('old/chunk_totals.csv')
    import collections
    agg=collections.defaultdict(list)
    for r in old:agg[int(r['filename'].split('-')[0][6:])].append(int(r['size']))
    assert len(totals)==len(agg)==113 and len(old)==9687
    for r in totals:
        ar=agg[int(r['chunk_index'])]
        assert (len(ar),sum(ar))==(int(r['file_count']),int(r['total_size_bytes']))
    a=sorted(int(r['size'])/2**30 for r in old)
    n=len(a)
    gini=sum((2*i-n-1)*v for i,v in enumerate(a,1))/(n*sum(a))
    i=next(i for i,s in enumerate(itertools.accumulate(a),1) if s>=.8*sum(a))
    b=[sum(x)/2**30 for x in agg.values()]
    print('old, GiB, total, mean/median/min/max/sd, ratio, Gini, smallest covering 80%, last size',sum(a),statistics.mean(a),statistics.median(a),min(a),max(a),statistics.pstdev(a),max(a)/min(a),gini,i,a[i-1])
    print('old, chunks, GiB, mean, min, max',statistics.mean(b),min(b),max(b))
    print('old, percentiles 10/25/50/75/90/95/99 GiB',*[round(statistics.quantiles(a,n=100,method='inclusive')[q-1],5) for q in (10,25,50,75,90,95,99)])

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        older()
        monitor()
        listings()
