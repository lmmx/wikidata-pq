"""Exercise the sample link and the words used to describe a release schedule.
Only local files and a deterministic clock. For live sample checks see link_trace.
"""
from pathlib import Path
import sys,os,math,json,itertools,tempfile
from unittest.mock import patch
from types import SimpleNamespace
from inventory import ROOT
sys.path.insert(0,str(ROOT/'bench'))
import link,overlap,combine

def clock(d,env):
    repo='name/wikidata-scholar-links'
    cfg={'dir':str(d),'time_scale':10,'scale':{'main':10,'scholar':5},'up':50,'down':100,
         'overheads':{'weights':{'scholar':[3,20]},'q':.2,'c0':5}}
    times=[0]
    intervals=[]
    def advance(s):
        intervals.append(s)
        times.append(times[-1]+s)
    sec=lambda:times[-1]
    fake=SimpleNamespace(time=sec,perf_counter=sec,sleep=advance)
    with patch.dict(os.environ,{'HF_XET_HIGH_PERFORMANCE':env}),patch.object(link,'time',fake):
        c=link.Link(cfg)
        assert c._files_at_once==(100 if env else 8)
        c.upload(10,20,repo,'commit')
        # 10 bytes at 5/10 of release scale, 50 B/s. File queries:
        # 20 files each standing in for 20, a fifth of a second each at
        # release scale, divided by 10 and by 8 or 100.
        q=.08 if env else 1
        assert intervals==[.1, max(q-.1,0)+1.5],intervals
        assert math.isclose(sec(),max(.1,q)+1.5)
        c.upload(200,20,repo,'commit')
        assert intervals[2:]==[2,1.5]
        c.upload(0,0,repo,'commit')
        assert intervals[4:]==[1.5]
        c.upload(20,1,repo,'file',weighted=False)
        assert intervals[5:]==[.2,.5]
        c.transfer('down',100,repo,'snapshot')
        assert intervals[7:]==[.5]
    calls=[json.loads(v) for v in (d/'calls.jsonl').read_text().splitlines()]
    assert [v['q_s'] for v in calls]==[q,q,0, .0002 if env else .0025]
    assert [v['c0_s'] for v in calls]==[1.5,1.5,1.5,.5]
    assert calls[0]['added_s']==(1.5 if env else 2.4)
    assert calls[1]['added_s']==1.5 and calls[2]['added_s']==1.5
    print('Value',repr(env),'capacity',c._files_at_once,'waits at 10 and 200 B',calls[0]['added_s'],calls[1]['added_s'])
    with patch.dict(os.environ,{'HF_XET_HIGH_PERFORMANCE':env,'WIKIDATA_FINALISE_EARLY':'0',
                                'WIKIDATA_WORKERS':'15','WIKIDATA_GROUP_SOURCE_GB':'7','BENCH_LINK':'not-used'}):
        e=overlap._env('scholar',2,True)
        assert all(k not in e for k in ('HF_XET_HIGH_PERFORMANCE','WIKIDATA_FINALISE_EARLY','BENCH_LINK'))
        assert (e['WIKIDATA_WORKERS'],e['WIKIDATA_SCHOLAR'],e['WIKIDATA_FOLLOW_SPLIT'],e['WIKIDATA_GROUP_SOURCE_GB'])==('2','1','1','0.001')

def phase_cases():
    # Give the split one core of four. The serial ETA (work over four)
    # is shorter than the download. Even without download, the split's
    # observed concurrency keeps it busy longer than both estimates.
    one=dict(split_eta=4000,pipeline_eta=300,finalise_eta=250,upload_eta_modelled=60,
             split_cpu_total=1,split_wall_total=1,cpu_total=1,wall=1,
             workers=4,overlap_seq_wall=2,overlap_wall=1)
    pred=overlap.release_wall(one)
    case=one|pred
    text=combine.critical([{'figures':{'x':case}}],'x')
    assert pred['release_upload_backlog_modelled']==0
    assert 'the download' in text and 'by 0s' in text,text
    assert pred['release_split_end_modelled']==pred['release_compute_end_modelled']==16000
    assert pred['release_local_compute_end_modelled']==16000 and pred['release_download_modelled']==7137
    print('Serial split ETA 4000 s < download 7137 s < projected split 16000 s with or without download.')
    print('Original diagnostic:',text)
    # Backlog is relative to one group's push. The final closing time is
    # compute_end. Thus the sign is nonnegative apart from round-off.
    n=zero=0
    for follows,cores,s,p,b,k,goal in itertools.product([False,True],[1,2,4,6],[100,2200,8000],
                       [50,5000,19000],[.125,1,2,6],[.25,2,6],[2,4000,24000]):
        v=one|dict(workers=cores,split_eta=s,pipeline_eta=p,split_cpu_total=b,cpu_total=k,upload_eta_modelled=goal)
        if not follows:del v['overlap_wall']
        r=overlap.release_wall(v)
        for current,suffix in [(False,'_17_1'),(True,'')]:
            ph=overlap._phase(v,current)
            assert math.isclose(ph.closes(1),ph.compute_end)
            done=overlap._uploads_end(ph,goal)
            gap=done-ph.compute_end-goal/60
            assert gap>-1e-6 and round(gap)==r['release_upload_backlog_modelled'+suffix]
            n+=1
            zero+=round(gap)==0
    print(n,'schedules. Zero extra seconds rounded',zero,'negative',0)
    assert link.time_scale('overlap',76465617)==1020
    assert link.time_scale('finalise',2*76465617)==204
    print('Twice the quick input bytes halve the assumed time scale for a stage.')
if __name__=='__main__':
    for value in ('','0','1'):
        with tempfile.TemporaryDirectory() as tmp:clock(Path(tmp),value)
    phase_cases()
