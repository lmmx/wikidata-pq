"""Do two different claims paths in one worker keep CPU with the right set?
Local temporary release. Call the real split, bench_work, phase hooks and readers.
"""
import contextlib,io,json,os,sys,tempfile,subprocess
from pathlib import Path
from inventory import ROOT
from seed import item,line
sys.path.insert(0,str(ROOT/'bench'))
import pipeline as p, phases
def run(tmp,mode):
    paths=['main','scholar']
    out=tmp/'phases.jsonl'
    log=tmp/'chunks.jsonl'
    os.environ['WIKIDATA_PHASES']=str(out)
    phases.install()
    from wikidata import dump,config
    r=config.ROOT_DATA_DIR
    for path in (r,config.STATE_DIR,config.OUTPUT_DIR): path.mkdir(parents=True)
    sizes=[]
    def source(idx,scholar):
        records=[item(i+1+idx*500,scholar) for i in range(250)]
        if mode[idx]=='J':
            records[0]['claims']['P31'][0]['mainsnak']['zz_evolve']='mixed'
        return list(map(line,records))
    for i,name in enumerate(paths):
        info=dump.write_chunk(i,source(i,bool(i)),tmp/'main',tmp/'scholar')[name]
        assert ('claims_json' in info)==(mode[i]=='J'),info
        assert ('claims_bytes' in info)==(mode[i]=='P'),info
        src=tmp/name/'routed'
        size=0
        for f in src.rglob('*'):
            if not f.is_file():continue
            dst=r/f.relative_to(src)
            dst.parent.mkdir(parents=True,exist_ok=True)
            os.link(f,dst)
            if f.suffix=='.parquet':size+=f.stat().st_size
        sizes.append(size)
    phases.marker('pipeline')
    for i in range(2):
        p.bench_work(i,str(log),data_dir=r.resolve(),output_dir=config.OUTPUT_DIR.resolve(),
                     state_dir=config.STATE_DIR.resolve(),repo_id='unused')
    phases.marker('pipeline end')
    entries=list(map(json.loads,out.read_text().splitlines()))
    chunks=list(map(json.loads,log.read_text().splitlines()))
    assert [c['chunk'] for c in chunks]==[0,1] and len({c['pid'] for c in chunks})==1
    actual=p.claims_measured(out,chunks,paths,config.AUDIT_DIR,sizes)
    timed=p.tables_measured(out,chunks,paths,config.AUDIT_DIR)
    per=[]
    for i,c in enumerate(chunks):
        calls=[e for e in entries if e.get('fn') in p.CLAIMS_CALLS and 'cpu' in e and 'claims' in e.get('of',['claims'])
               and e['pid']==c['pid'] and c['t0']-.0001<=e['t0'] and e['t']<c['t']+.0001]
        assert len(calls)==2,calls
        assert calls[0]['fn']==('process.normalise_claims_direct' if mode[i]=='J' else 'process.place_built_claims')
        assert calls[1]['fn']=='partitioning.core.place_unsplit'
        assert all(c['cpu']>0 for c in calls)
        assert timed[paths[i]]['claims']['rows']==actual[paths[i]]['rows']==250
        per.append(calls)
    cases=[c[0] for c in per]
    total=sum(c['cpu'] for span in per for c in span)
    assert abs(sum(item['cpu'] for item in actual.values())-total)<1e-8
    if mode[0]==mode[1]:
        for k,span in zip(paths,per,strict=True):
            assert abs(actual[k]['cpu']-sum(c['cpu'] for c in span))<1e-8
            assert actual[k]['build_cpu']==(span[0]['cpu'] if mode=='JJ' else 0)
    else:
        assert abs(actual['main']['cpu']-sum(c['cpu'] for c in per[0])-cases[1]['cpu'])<1e-8
        assert actual['scholar']['cpu']==per[1][1]['cpu']
        assert actual['scholar']['build_cpu']==0
        assert actual['main']['build_cpu']==next(c['cpu'] for c in cases if c['fn']==p.CLAIMS_BUILD)
    return [(k,c[0]['fn'],c[0]['cpu'],c[1]['cpu'],actual[k]['cpu'],actual[k]['build_cpu']) for k,c in zip(paths,per)]
if __name__=='__main__':
    if len(sys.argv)==1:
        print('P placement, J JSON build. 250 main then 250 scholarly, one worker. Times in CPU seconds.')
        print('Set, first function, its measured CPU, placement at partition, attributed CPU, attributed build CPU')
        for mode in ('PP','JJ','PJ','JP'):
            with tempfile.TemporaryDirectory() as tmp:
                r=subprocess.run([sys.executable,Path(__file__).resolve(),mode],cwd=tmp,text=True,capture_output=True)
                assert r.returncode==0,(mode,r.stderr[-1250:],r.stdout[-250:])
                print(mode,r.stdout.strip())
    else:
        with contextlib.redirect_stdout(io.StringIO()):answer=run(Path.cwd(),sys.argv[1])
        print(json.dumps(answer))
