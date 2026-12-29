"""Actual finalise dispatch with tiny jobs. Inject RSS to test inclusive
bounds and charge decisions without consuming the corresponding memory.
"""
import os,io,contextlib,sys
from unittest.mock import patch
for k in list(os.environ):
    if k.startswith('WIKIDATA_'):del os.environ[k]
os.environ.update(WIKIDATA_RELEASE='20990101',HF_HUB_OFFLINE='1')
from wikidata import parallel as p

def identity(n):
    return (n,os.getpid())

def run(workers=1,expected=None,memory=None,*,heavy=True):
    tasks={k:(k,) for k in range(4)}
    out=io.StringIO()
    with contextlib.redirect_stdout(out),contextlib.redirect_stderr(io.StringIO()):
        result=dict(p.in_parallel(identity,tasks,'identity','job',workers=workers,
                                tasks_per_child=1 if heavy else None,memory=memory))
    assert sorted(result)==list(tasks) and all(result[k][0]==k for k in result)
    ids={v[1] for v in result.values()}
    assert os.getpid() not in ids
    if expected:assert len(ids)==expected,(ids,expected)
    return ids,out.getvalue()

def controls():
    assert p._RECYCLE_BYTES==2**30 and p._FRESH_BYTES==300*2**20
    light=run(expected=1,heavy=False)[0]
    assert light==run(expected=1,heavy=False)[0]
    p.shutdown_shared()
    cold=run(expected=1)[0]
    assert cold.isdisjoint(light) and cold.isdisjoint(run(expected=1)[0])
    print('Four actual small heavy jobs used one process. Next call used another. Light pool kept its worker across calls.')
    for rss,count in [(0,4),(1,1),(2**30,1),(2**30+1,4)]:
        with patch.object(p,'_proc_rss_bytes',return_value=rss):
            run(expected=count)
        print('RSS',rss,'bytes. Processes for four jobs',count)
    estimates={k:400*2**20 for k in range(4)}
    # Room for one at a time. Reuse a 400 MiB worker with 100 MiB charged
    # to the next job. One more byte prompts a fresh worker instead.
    for rss,count in [(400*2**20,1),(400*2**20+1,4)]:
        with patch.object(p,'_proc_rss_bytes',return_value=rss),patch.object(p,'memory_budget',return_value=500*2**20):
            run(expected=count,memory=estimates)
        print('Budget 500 MiB, estimate 400 MiB, retained RSS',rss,'bytes. Processes',count)
    with patch.object(p,'memory_budget',return_value=1),patch.object(p,'_proc_rss_bytes',return_value=1):
        _,out=run(workers=3,expected=4,memory=estimates)
    assert '1 at once, not 3' in out
    print('One byte budget. Four jobs each estimated at 400 MiB ran serially. The test used only small tasks.')

if __name__=='__main__':
    try:controls()
    finally:p.shutdown_shared()
