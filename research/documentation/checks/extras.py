"""Trace the two claims checks on the pinned c0. Record comparisons as they
happen without changing results. Use fresh processes for environment settings.
"""
import os,sys,subprocess,hashlib,runpy,io,contextlib,json,tempfile
from pathlib import Path
from unittest.mock import patch
from inventory import ROOT,HERE
C0='14f67c2486093db159152ff9e4becaa561ce9f7814b2701ff30a7fafc6f2271e'

def one(path,which,bench):
    import pyarrow.parquet as pq
    sys.path.insert(0,str(bench))
    import misfit,evolve
    real=misfit.same_partition
    split_counts=[]
    comparisons=[]
    check=[]
    def track(a,b):
        same=real(a,b)
        comparisons.append((pq.read_metadata(a).num_rows,pq.read_metadata(b).num_rows,same))
        return same
    original=subprocess.run
    def traced(*args,**kwargs):
        proc=original(*args,**kwargs)
        if len(args[0])==5 and args[0][1]=='-c':
            _,_,code,step,fields=args[0]
            r=json.loads(Path(json.loads(fields)['out']).read_text())
            d=Path(kwargs['cwd'])
            if step=='split':split_counts.append((d.name,r['claims_json']))
            if step=='read_conform':
                check.append((r['rows'],r['same']))
                def part(name):
                    return d.parent/name/'results/claims/chunk_0.parquet'
                # The timed "known" path has distinct files. Compare it too.
                assert real(part('known'),part('discover'))
                assert real(d.parent/'upgraded.parquet',part('v1'))
        return proc
    dest=Path.cwd()/'measurements.json'
    mode='--evolve' if which=='evolve' else '--misfit'
    with (patch.object(sys,'argv',[str(bench/'pipeline.py'),mode,str(ROOT/'src'),str(dest),str(path)]),
          patch.object(misfit,'same_partition',side_effect=track),patch.object(subprocess,'run',side_effect=traced),
          contextlib.redirect_stdout(io.StringIO())):
        runpy.run_path(str(bench/'pipeline.py'),run_name='__main__')
    output=json.loads(dest.read_text())
    if mode=='--misfit':
        assert output['misfit_parity_ok'] and output['misfit_claims_json']==int(which=='forced')
        if which=='forced':assert not comparisons
        else:assert len(comparisons)==1 and comparisons[0][-1]
        print(which,'misfit JSON parts',output['misfit_claims_json'],'parity flag',output['misfit_parity_ok'],
              'comparisons (rows, rows, equal)',comparisons)
    else:
        assert output['evolve_parity_ok'] and not output['evolve_halts'] and output['evolve_claims_json']==0
        assert split_counts==[('discover',1),('built',0),('known',1),('v0',0),('v1',0)],split_counts
        assert check and check[0][1]
        print('evolve, JSON parts per split',split_counts,'conformed rows, equal',check)
        print('Five parity criteria passed. Also compared known JSON with discovery, upgraded with version 1 including metadata and row-group lengths.')

def check_partition(d):
    import pyarrow as pa,pyarrow.parquet as pq
    sys.path.insert(0,str(ROOT/'bench'))
    import misfit
    t=pa.table({'id':['Q4','Q5']})
    pq.write_table(t,d/'base',compression='snappy')
    for name,obj,count,expected in [('same',t,2,True),('reorder',t.take([1,0]),2,False),
                                    ('metadata',t.replace_schema_metadata({'test':'2'}),2,False),('regroup',t,1,False)]:
        pq.write_table(obj,d/name,row_group_size=count,compression='zstd')
        assert (d/name).read_bytes()!=(d/'base').read_bytes()
        assert misfit.same_partition(d/name,d/'base')==expected
    print('Comparison accepted compression change alone, rejected different metadata, group lengths and order.')

if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==C0
    if sys.argv[2:3]==['child']:one(path,sys.argv[3],Path(sys.argv[4]))
    else:
        bench=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/'bench'
        with tempfile.TemporaryDirectory() as scratch:
            check_partition(Path(scratch))
        for which in ('ordinary','forced','evolve'):
            with tempfile.TemporaryDirectory() as scratch:
                env={k:v for k,v in os.environ.items() if not k.startswith(('BENCH_','WIKIDATA_','GITHUB_','GH_'))}
                env.update(HF_HUB_OFFLINE='1',WIKIDATA_RELEASE='20261012',TMPDIR=scratch)
                if which=='forced':env['WIKIDATA_SPLIT_CLAIMS']='json'
                p=subprocess.run([sys.executable,Path(__file__).resolve(),path,'child',which,bench],
                                 text=True,capture_output=True,cwd=scratch,env=env)
                assert p.returncode==0,(which,p.stdout[-300:],p.stderr[-1600:])
                print(p.stdout.strip(),flush=True)
