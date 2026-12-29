"""All Actions inputs synthetic. Exercise the functions and CLI entry points
in process. No real credentials, reads, writes or subprocesses allowed.
"""
import copy,os,sys,json,io,contextlib,tempfile,urllib.request,subprocess
from pathlib import Path
from datetime import datetime,timedelta,timezone
from unittest.mock import patch
from inventory import ROOT
sys.path.insert(0,str(ROOT/'bench'))
import ab,latency,lost,combine
from summary import load_proposal

def denied(*a,**kw):raise AssertionError('unexpected external call')

def invoke(script,d,number,*results):
    dest=d/(script.__name__+'.json')
    with patch.object(sys,'argv',[script.__file__,str(dest),str(number),*map(str,results)]),\
         contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()) as out:
        script.main()
    data=json.loads(dest.read_text())
    assert data==(combine.latency_of(str(dest)) if script==latency else combine.lost_jobs(str(dest)))
    return data,out.getvalue()

def heart(d):
    f=d/'phases'
    mark=lambda s:json.dumps({'marker':s}).encode()
    f.write_bytes(mark('split')+b'\n'+mark('claims'))
    clock=[0.]
    ram=[15700]
    with patch.object(ab.time,'monotonic',side_effect=lambda:clock[0]),\
         patch.object(ab,'memory_available_mb',side_effect=lambda:ram[0]),\
         contextlib.redirect_stdout(io.StringIO()) as out:
        h=ab.Heartbeat('before',f)
        for t,m in [(1,14800),(29,14516),(29.9,14850)]:
            clock[0]=t;ram[0]=m;h.tick()
        assert not out.getvalue()
        clock[0]=30;h.tick()
        assert 'split' in out.getvalue() and 'claims' not in out.getvalue()
        with open(f,'ab') as w:w.write(b'\n')
        clock[0]=60;h.tick()
        a,b=out.getvalue().splitlines()
    assert '+30s: split; memory available at its lowest 14.5 GB' in a
    assert '+60s: claims; memory available at its lowest 14.8 GB' in b
    assert 14_516*2**20/1e9>15.2
    return 'round 1 (forward): before\n'+a+'\n'+b+'\nround 1 (forward): after\n'

def missing(d,rev):
    h=heart(d)
    print('At 29.9 s no line. At 30 s split, 14516 MiB displayed 14.5 GB. Complete the line. At 60 s claims, 14.8 GB.')
    for msg in (*lost.LOST[:2],lost.SIGTERM):
        why=lost.why(h+msg,'cancelled')
        assert 'out of memory' in why['reason'] and why['run']=='after' and why['memory_available_gb']==14.8
        assert why['stage']=='claims' and why['after_s']==60
    assert lost.why(h,'cancelled')['reason']=='cancelled'
    assert lost.why(h+lost.LOST[2],'failure')['reason']=='cancelled'
    assert lost.why(h+'##[error]one\n##[error]two','failure')['reason']=='failed: one'
    print('Three messages overrode cancelled. Last start after, last heartbeat from before, out-of-memory label at 14.8.')
    existing=d/'record'
    existing.write_text(json.dumps(dict(round=1,order='reverse')))
    def job(n,dir,id):return dict(name=f'round ({n}, {dir})',html_url=f'https://example.invalid/{id}',id=id,status='completed',conclusion='failure')
    jobs=[job(1,'forward',1),job(1,'forward',2),job(2,'forward',3),job(3,'reverse',4)]
    requested=[]
    def answer(route,*args):
        if route.endswith('/jobs'):
            assert args==('--paginate','--slurp')
            return json.dumps([dict(jobs=jobs[:1]),dict(jobs=jobs[1:])])
        assert route.endswith('/3/annotations')
        return json.dumps([dict(annotation_level=k,message=msg) for k,msg in [('warning','ignored'),('failure',lost.SIGTERM)]])
    def logs(repo,num):
        requested.append(num)
        return (h+lost.LOST[0],None) if num==2 else ('','unavailable')
    with patch.object(lost,'gh',side_effect=answer),patch.object(lost,'job_log',side_effect=logs):
        records,out=invoke(lost,d,2,existing)
    assert len(records)==3 and requested==[2,3]
    assert records[1]['log_error']=='unavailable' and 'memory' in records[1]['reason']
    assert records[2]['reason']=='never ran' and records[2]['order']=='reverse'
    assert '14.8 GB' in '\n'.join(combine.render_lost(records))
    text='\n'.join(rev.render_lost(records))
    assert '14.8 × 1,000 MiB' in text and 'last heartbeat may precede' in text
    assert 'no matching job' in text and 'last start `after`' in text and 'ignored' not in text
    print('Two missing job outputs and one unmatched name. Last duplicate job chosen. Used failure annotations once.')
    with patch.object(lost,'gh',side_effect=ValueError()):assert invoke(lost,d,1)[0]==[]

def times(d,rev):
    t=datetime(2026,1,1,tzinfo=timezone.utc)
    iso=lambda delta:(t+timedelta(seconds=delta)).isoformat().replace('+00:00','Z')
    def run(i):return dict(id=i,workflow_id=5000,run_started_at=iso(0),created_at=iso(-60),status='completed')
    def jobs(sec):
        return [dict(name=f'round ({k//2+1}, {("forward","reverse")[k%2]})',steps=[
            dict(name='Comment: PR tier',completed_at=iso(sec+k-5),conclusion='success')]) for k in range(6)]
    js=jobs(480);r=run(1)
    with patch.object(latency,'gh',side_effect=lambda *a:json.dumps([dict(jobs=js)])):
        assert latency.run_latency('offline',r,6)==480
        assert latency.run_latency('offline',r|{'run_started_at':None},6)==540
        js[0]['name']=js[1]['name']
        assert latency.run_latency('offline',r,6)==480
        js[0]['steps'].append(dict(js[0]['steps'][0]))
        js[0]['steps'][0]['conclusion']='skipped'
        assert latency.run_latency('offline',r,6) is None
        js[0]['name']='unrelated'
        assert latency.run_latency('offline',r,6) is None
    print('Workflow start 480 s, creation fallback 540 s. Repeated job name accepted, repeated step uses first. Five jobs excluded.')
    listed=[]
    records={1:jobs(480)}
    calls=[]
    def answer(route,*args):
        if route.endswith('runs/1'):return json.dumps(run(1)|dict(status='in_progress'))
        if '/workflows/' in route:
            assert route.endswith('?event=pull_request&per_page=40')
            return json.dumps(dict(workflow_runs=listed))
        assert '/jobs?per_page=100' in route
        n=int(route.split('/')[-2])
        calls.append(n)
        return json.dumps([dict(jobs=records[n])])
    with patch.object(latency,'gh',side_effect=answer):
        for seconds in (480,480.1):
            records[1]=jobs(seconds)
            data,out=invoke(latency,d,3)
            assert data['this_s']==data['median_s']==seconds and data['runs']==1
            assert ('::warning::' in out)==(seconds>480)
            for mod in (combine,rev):
                assert bool(mod.render_latency_warning(data))==(seconds>480)
        print('One qualifying run. 480 s no warning, 480.1 s warning even when minutes round to 8.0.')
        listed[:]=[run(i) for i in range(1,41)]
        records.update({i:jobs(300+i) for i in range(2,41)})
        records[1]=[]
        listed[1]['status']='in_progress'
        calls.clear()
        data,out=invoke(latency,d,3)
        assert data['this_s'] is None and data['median_s']==307.5
        assert calls==[1,*range(3,13)] and data['runs']==10
        calls.clear()
        for i in range(3,40):records[i]=[]
        data,out=invoke(latency,d,3)
        assert calls==[1,*range(3,41)] and data['median_s']==340
        listed.pop(0)
        calls.clear()
        listed.append(run(41));records[41]=jobs(400)
        data,out=invoke(latency,d,3)
        assert 41 not in calls and data['median_s']==340
    with patch.object(latency,'gh',side_effect=KeyError()):assert invoke(latency,d,3)[0]=={}
    print('10-run median uses qualifying jobs only. In-progress prior skipped. 40-entry cap includes current. Missing data fallbacks [] and {}.')

if __name__=='__main__':
    rev,_=load_proposal()
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'GITHUB_REPOSITORY':'offline/repo','GITHUB_RUN_ID':'1'},clear=True),\
         patch.object(subprocess,'run',side_effect=denied),patch.object(urllib.request,'build_opener',side_effect=denied):
        missing(Path(tmp),rev)
        times(Path(tmp),rev)
