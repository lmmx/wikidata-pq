"""Observe bench.overlap on the quick fixture. All transfers use local files.
Capture the detailed stand-in logs before the harness removes a completed stage.
Do not supply any real account, credentials, remote data, or working release path.
"""
from pathlib import Path
import os,sys,hashlib,shutil,json
from unittest.mock import patch
from inventory import ROOT

def inspect(work,paths):
    extra=work/'traces'
    extra.mkdir()
    for p in paths:
        if p.name in ('calls.jsonl','transfers.jsonl'):
            shutil.copyfile(p,extra/p.name)

def main(data,slice,save,bench):
    save=save.resolve()
    assert ROOT not in (save,*save.parents) and not save.exists()
    save.mkdir()
    guard=save/'isolation'
    guard.mkdir()
    # Network-disabled Python children including nested orchestration.
    # Unix sockets used for local process coordination are unaffected.
    (guard/'sitecustomize.py').write_text("""import sys,socket,os
def no_connections(event,args):
    if event=='socket.connect' and args[0].family in (socket.AF_INET,socket.AF_INET6):
        with open(os.environ['DENIED'],'a') as log: print(event,file=log)
        raise RuntimeError('offline benchmark')
sys.addaudithook(no_connections)
""")
    for k in list(os.environ):
        if k.startswith(('BENCH','HF_','HUGGINGFACE','WIKIDATA','GIT','GH_','AWS_','AZURE_','PYTHONPATH','HTTP')):del os.environ[k]
    os.environ.update(WIKIDATA_RELEASE='20261012',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                      HF_HOME=str(save/'nohf'),DENIED=str(save/'egress'),PYTHONPATH=str(guard)+':'+str(ROOT/'src'))
    sys.path.insert(0,str(bench))
    import overlap,link
    assert hashlib.file_digest(slice.open('rb'),'sha256').hexdigest()=='bdb2f3566015c9448508e29b31c41a79fec61731c36d2532a0c5b90e4d520e8a'
    files=[str((data/(name+'.parquet')).resolve()) for name in ('c0','r50','s30','s90')]
    assert sum(Path(x).stat().st_size for x in files)==76_465_617
    run=overlap._run
    final=link.finalise_stage
    def observed(src,root,steps,log):
        result=run(src,root,steps,log)
        dst=save/root.name
        dst.mkdir()
        inspect(dst,(root/'link').glob('*.jsonl'))
        inventories={str(f.relative_to(root/'fakehub')):f.stat().st_size for f in (root/'fakehub').rglob('*.parquet')}
        cfg=[[(n,int(e['WIKIDATA_WORKERS']),bool(e.get('WIKIDATA_FOLLOW_SPLIT')),p) for n,e,p in step] for step in steps]
        (dst/'raw.json').write_text(json.dumps(dict(paths=inventories,processes=cfg,stats=result)))
        print('Group stage',root.name,'files',len(inventories),'steps',cfg,flush=True)
        return result
    def observed_final(src,base,work,*args,**kw):
        result=final(src,base,work,*args,**kw)
        dst=save/work.name
        dst.mkdir()
        inspect(dst,(work/'link').glob('*.jsonl'))
        hub=work/'root'/'fakehub'
        inventories={}
        for f in sorted(hub.rglob('*.parquet')):
            if 'build-20261012' in f.parts:
                with f.open('rb') as fp: sha=hashlib.file_digest(fp,'sha256').hexdigest()
                inventories[str(f.relative_to(hub))]=[f.stat().st_size,sha]
        (dst/'raw.json').write_text(json.dumps(dict(paths=inventories,stats=result,cross=kw['cross'])))
        print('Finalise',work.name,'published files',len(inventories),result['digest'],flush=True)
        return result
    with patch.object(overlap,'_run',side_effect=observed),patch.object(link,'finalise_stage',side_effect=observed_final):
        overlap.overlap(ROOT/'src',save/'outputs.json',4,slice.resolve(),files)
    assert not (save/'egress').exists()
    print('All stages returned, no IP connections in children.')
if __name__=='__main__':
    main(*(Path(x).resolve() for x in sys.argv[1:4]),Path(sys.argv[4]).resolve() if len(sys.argv)>4 else ROOT/'bench')
