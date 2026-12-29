"""Real one-pair split and compute sweeps plus independent display controls.
The one-pair figures exercise the labels only. They give no tuning advice.
"""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import redirect_stdout
import io,json,sys,os,hashlib,statistics as stat,subprocess,shutil
from reports import load,table_rows
from inventory import ROOT
from propose import help_text,reports
import bz2threads as bz,timeline,combine,report

def read(folder):
    return [json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
def readout(lib,d):
    text=lib.report(d)
    assert (d/'summary.md').read_text()==text
    return text
def verify(d,full,tmp,lib):
    work=tmp/d.name
    work.mkdir()
    for file in ('runs.jsonl','machine.json'):shutil.copy(d/file,work)
    old=readout(bz,work)
    new=readout(lib,work)
    assert table_rows(new)==table_rows(old)
    assert 'no estimate of scatter' in new and '±0.0%' in new
    assert 'peak sampled RSS (MB)' in new if full else 'peak sampled RSS (MiB)' in new
    assert 'Counts observed in the split logs' in new and 'Held constant' not in new
    records=read(d)
    m=json.loads((d/'machine.json').read_text())
    assert len(records)==(2 if full else 4) and m['rounds']==1
    for k in (['full'] if full else ['split','decode']):
        a,b=[r for r in records if r['kind']==k]
        assert (a['arm'],b['arm'])==('auto','1')
        for field in ['wall','cpu','rss_mb']+(['split_wall','split_cpu'] if full else []):
            ratios=lib.paired([a,b],'1',field)
            assert ratios==[b[field]/a[field]]
            assert f'{100*(ratios[0]-1):+.1f}% ±0.0%' in new
            assert combine.interval(ratios)==0
        print(k,'auto, explicit',a['threads_used'],b['threads_used'],'observed wall s',a['wall'],b['wall'],
              'one-pair change',lib.change([b['wall']/a['wall']]))
        if k=='decode':continue
        for r in [a,b]:
            if full:
                folder=d/('full-r0-'+r['arm'])
                log=(folder/'run.log').read_text()
                result=json.loads((folder/'result.json').read_text())
                assert r['ok'] and r['digest']==result['post']['published_digest']==a['digest']
                assert sum(z['files'] for table in result['post']['published'].values() for z in table.values())>0
                assert r['wall']==result['total']['wall_s']
                assert r['split_wall']==next(s['wall_s'] for s in result['stages'] if s['stage']=='split')
            else:
                log=(d/f"r0-{r['arm']}.split.log").read_text()
                assert log.index('Routed: main: 17,000 entities in 2 chunks')<log.index('route.done exists: the release is already routed')
                print('Fresh split routed both sets. Separate route command found route.done.')
                assert r['split_parity_ok'] and r['same_as_first']
                assert r['split_manifests_sha256']==a['split_manifests_sha256']
                assert r['split_wall_total']==round(r['split_wall']+r['route_wall'],2)
                assert r['wall']==r['split_wall'] and r['route_wall']>0
                assert r['mb_s']==round(m['slice_mb']/r['wall'],2)
            seen=lib.checked(log,r['arm'])
            assert seen=={k:r[k] for k in seen}
            assert r['writer_threads']==2  # RAYON_NUM_THREADS=2 in the test environment
            print(k,r['arm'],'parser workers',r['split_workers'],'writer threads',r['writer_threads'])
    return new
def simulated(d,lib):
    # Fake *only* the two already completed run commands. Keep the sweep,
    # log parser, acceptance conditions and report code.
    fake=report.post_checks(d,d,'20990101')
    assert fake['published']=={'main':{},'scholar':{}}
    digest=fake['published_digest']
    assert digest==hashlib.sha256(b'').hexdigest()
    def tryit(dirname,right_digest):
        def run(cmd,*args,**kw):
            if cmd[0]=='git':
                assert cmd[-2:]==['rev-parse','HEAD']
                return SimpleNamespace(stdout='simulated')
            assert cmd[2]=='run' and cmd[-2]=='--out'
            out=Path(cmd[-1])
            out.mkdir()
            threads=os.getenv('WIKIDATA_BZ2_THREADS')
            t=int(threads or 4)
            writers=3 if threads else 2
            (out/'run.log').write_text(f'with 3 workers and {writers} writer threads (0 chunks already written)\nbz2: the native decoder, {t} threads\n')
            record={'total':{'wall_s':10,'cpu_s':30,'peak_rss_tree_mb':50},
                    'post':fake|dict(published_digest=right_digest if threads else digest),
                    'ok':True,'stages':[{'stage':'split','cpu_s':3,'wall_s':1}]}
            (out/'result.json').write_text(json.dumps(record))
        top=dict(cpu='fixture',logical_cpus=4,physical_cores=4,memory_gb=8,l3='?')
        with patch.dict(os.environ,{}),patch.object(lib,'topology',return_value=top),patch.object(lib.subprocess,'run',run),redirect_stdout(io.StringIO()):
            rc=lib.main(['--src',str(d),'--full','--release 20990101','--threads','1','--rounds','1','--out',str(d/dirname)])
        rows=read(d/dirname)
        assert {x['writer_threads'] for x in rows}=={2,3}
        return rc
    assert tryit('empty',digest)==0
    assert tryit('absent',None)==1
    assert tryit('different','other')==1
    print('Full mode with simulated results, different writer counts. Empty-input digests accepted, missing and different rejected.')
def controls(lib):
    for n in range(1,16):
        arms=list(map(str,range(n)))
        all_=[lib.arm_order(i,arms) for i in range(2*n)]
        assert all(Counter(col)==Counter({k:2 for k in arms}) for col in zip(*all_))
    assert lib.change([.9,1.1]).endswith('within noise)')
    assert 'lower' in lib.change([.9])
    assert lib.paired([dict(round=0,arm=k,wall=w) for k,w in [('1',10),('auto',5),('1',2)]],'1','wall')==[.4]
    assert combine.interval(list(range(11)))==2.26*stat.stdev(range(11))/11**.5
    print('1–15 distinct arms balanced. Repeated arm picked last, 11-point t multiplier 2.26.')
    a=timeline._jobs([dict(t0=t,t=t+1,wall=1,pid=i) for i,t in enumerate([0,9])],0,10)
    assert a['alone_at_end']==9 and a['mean_running']==.2 and a['longest']==1
    print('Jobs [0,1] and [9,10]. Last finish gap 9 s, last job 1 s, mean concurrency 0.2.')
    # One worker start, no timed job and no observed exit.
    idle=timeline._workers([dict(pid=5,ppid=1,proc='start',t=0)],[],1,0,1)['idle']
    assert idle['workers']==1 and idle['exits_seen']==idle['jobs']==idle['hwm_mb']==0
    print('A start with no matching job or exit: idle, one worker, zero exits, hwm_mb 0.')
def main():
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        f=help_text(['help_bench'])
        texts=f.edits|reports(f.edits).edits
        p=d/'bz2threads.py'
        p.write_text(texts['bench/bz2threads.py'])
        lib=load('proposed_sweep',p)
        env=os.environ|dict(PYTHONPATH=str(ROOT/'bench'))
        helptext=subprocess.check_output([sys.executable,str(p),'--help'],text=True,env=env)
        assert 'no scatter' in ' '.join(helptext.split())
        controls(lib)
        simulated(d,lib)
        if len(sys.argv)>1:
            for full,source in enumerate(sys.argv[1:]):
                verify(Path(source),bool(full),d,lib)
if __name__=='__main__':main()
