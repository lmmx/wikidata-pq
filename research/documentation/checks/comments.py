"""Replay comment state changes against an in-memory value only.
No GitHub client, network or external repository. All reads from local records.
"""
from pathlib import Path
import sys,contextlib,os,io,json,tempfile,subprocess,copy,re
from unittest.mock import patch
from inventory import ROOT,HERE
sys.path.insert(0,str(Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/'bench'))
import comment as mod
import combine
def denied(*a,**k):raise AssertionError('subprocess or external I/O attempted')
def replay(data,d):
    records=sorted(data,key=lambda r:(r['round'],r['order']))
    assert len(records)==6
    head=records[0]['arms']['after']['sha']
    assert head.startswith('4b0ce7d')
    mode='https://example.invalid/fixture'
    old,new=[],[]
    for i,r in enumerate(records):
        p=d/f'{i}.json';p.write_text(json.dumps(r))
        new.append(p)
        first=copy.deepcopy(r)
        first['suite'].update(name='pr',ran=['bz2native'],pending=['split_gz','misfit','evolve','overlap'])
        pending=first["suite"]["pending"]
        for run in first['runs']:
            for field in list(run):
                if combine.section_of(field) in pending: del run[field]
        for arm in first['durations']['arms'].values():
            for key in pending:arm.pop(key,None)
        for key in ('misfit_parity_ok','evolve_parity_ok','gz_split_parity_ok'):first.pop(key,None)
        p=d/f'{i}-pr.json'
        p.write_text(json.dumps(first))
        old.append(p)
    current=None
    writes=[]
    lose=0
    elapsed=1000
    def write(repo,pr,c,text):
        nonlocal current,lose
        assert (repo,pr)==('fixture/example','1')
        assert text.startswith(mod.MARK+'\n')
        writes.append(len(text))
        if lose>0:lose-=1
        else:current={'id':1,'body':text}
    def invoke(op,*args,i=0,sha=head):
        env=dict(ROUND=str(records[i]['round']),ORDER=records[i]['order'],ROUNDS='3',
                 GITHUB_REPOSITORY='fixture/example',RUN_URL=mode)
        with patch.dict(os.environ,env,clear=True),patch.object(sys,'argv',['comment.py',op,'1',sha,*map(str,args)]):
            mod.main()
        return current and current['body']
    with contextlib.ExitStack() as s:
        s.enter_context(patch.object(mod,'find',side_effect=lambda *a:current))
        s.enter_context(patch.object(mod,'write',side_effect=write))
        s.enter_context(patch.object(mod,'send',side_effect=denied))
        s.enter_context(patch.object(mod,'gh',side_effect=denied))
        s.enter_context(patch.object(subprocess,'run',side_effect=denied))
        s.enter_context(patch.object(mod.time,'sleep',return_value=None))
        s.enter_context(patch.object(mod.time,'time',side_effect=lambda:elapsed))
        assert invoke('launch',3) is None and not writes
        try:invoke('round',old[0],3)
        except TypeError as err:assert 'NoneType' in str(err)
        else:raise AssertionError('orphan with no comment')
        print('No initial comment: launch returns, first half without an existing body raises TypeError')
        start=invoke('pending')
        assert 'pending' in start and 'launching 0/6 jobs' in start
        lose=2
        n=len(writes)
        invoke('launch',3)
        assert len(writes)==n+3
        for i in range(6):
            elapsed=1000+i
            text=invoke('launch',3,i=i)
        assert 'launched 6/6 jobs' in text
        assert text.count('🟦')==6 and text.count('⬜')==0
        for i in [0,2,4,5,1,3]:
            elapsed=1030+2*i
            text=invoke('round',old[i],3,i=i)
            c=mod.data(current)
            if i==4:assert len(mod.rounds_in(c))==0 and 'pending' in text and '3/3 rounds remaining' in text
            if i==5:assert len(mod.rounds_in(c))==1 and 'pending 🔁 1/3' in text
        assert 'done: 3 rounds in 35s' in text and text.count('🟩')==6
        pending_note='pending after the PR tier' if len(sys.argv)>2 else 'running, after the PR tier'
        assert pending_note in text
        assert len(mod.SCORE.findall(text))==len(mod.AFTER.findall(text))==len(mod.STATUS.findall(text))==1
        c=mod.data(current)
        assert all('timeline' not in a for h in c['rounds'].values() for a in h['figures'].values())
        assert len(c['rounds'])==6
        starts=copy.deepcopy(c['phase'])
        print('Two lost writes retried. Three forward halves give zero pairs. Six halves show done with deferred checks pending.')
        for i in range(6):
            elapsed=1600+i
            invoke('round',new[i],3,i=i)
        assert mod.data(current)['phase']==starts
        final=invoke('final',3,*new)
        assert mod.data(current)['phase']==starts and len(mod.rounds_in(mod.data(current)))==3
        assert 'done: 3 rounds in 35s' in final and '2.14×' in final and '✅' in final
        assert pending_note not in final
        assert 'timeline.py' in final
        assert final.count('<!-- bench-data:')==1
        assert len(mod.SCORE.findall(final))==len(mod.AFTER.findall(final))==len(mod.STATUS.findall(final))==1
        print('Extras preserve first end times. Done after max first receipt less launch of 35 s, including after final.')
        print('Simulated final characters',len(final),'UTF-8 bytes',len(final.encode()),'including metadata')
        before=current
        bad=copy.deepcopy(records[0]);bad['parity_ok']=False
        path=d/'bad.json';path.write_text(json.dumps(bad))
        failed=invoke('final',3,path,*new[1:])
        assert 'done: 3 rounds' in failed and failed.count('🟩')==6 and '**Parity:** FAILED' in failed
        print('All six cells green with parity_ok=False on one supplied job. Parity line identifies failure.')
        current=before
        nxt='0123456789abcdef'*2+'01234567'
        text=invoke('pending',sha=nxt)
        assert '2.14×' in text and text.count('(pending 🔁')==2 and nxt[:9] in text
        assert mod.data(current)['head']==head
        text=invoke('failed',sha=nxt)
        assert '(pending 🔁' not in text and text.count('(failed ❌')==2 and '❌ **failed**' in text
        current=before
        text=invoke('final',3,*new[:-1])
        assert 'done: 2 rounds' in text and '(1 failed)' in text and text.count('🟥')==1
        text=invoke('final',3,*new[::2])
        assert 'No round has both' in text and 'done: 0 rounds' in text
        print('Pending and failed tags preserved prior comparison. One missing half gave 2 pairs, three forward halves gave none.')
        current=before
        lose=99
        n=len(writes)
        try:invoke('launch',3,sha=nxt)
        except SystemExit as e:assert 'kept losing' in str(e)
        else:
            # A launch keyed by the same round can be mistaken for this head.
            assert len(writes)==n+1 and mod.data(current)['phase']['head']==head
            print('Lost launch write for a different head can match an earlier job key.')
        n=len(writes)
        try:invoke('round',old[0],3,sha=nxt)
        except SystemExit as e:assert 'kept losing' in str(e)
        else:raise AssertionError('all writes were lost')
        assert len(writes)==n+8
        print('After eight lost round writes the caller exits with an error.')
if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()/'runs'/'quick'
    with tempfile.TemporaryDirectory() as tmp:replay(json.loads(next(path.glob('4b0ce7d*.json')).read_text()),Path(tmp))
