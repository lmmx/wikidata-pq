"""Decoder sections of the local benchmark. No repository operations.
Provide checked source Parquets and their three existing quick slices.
"""
import os,sys,io,subprocess,hashlib,json,re,tempfile,shutil
from pathlib import Path
from unittest.mock import patch
from inventory import ROOT
sys.path.insert(0,str(ROOT/'bench'))
for k in list(os.environ):
    if k.startswith(('BENCH_','WIKIDATA_','GH_','GITHUB_')):del os.environ[k]
os.environ.update(HF_HUB_OFFLINE='1')
import ab,pipeline,bz2native,dumpslice
from wikidata import dump

def checksum(root):
    d={}
    for f in root.rglob('*'):
        if not f.is_file() or f.parent.name=='dump':continue
        with f.open('rb') as file:d[str(f.relative_to(root))]=hashlib.file_digest(file,'sha256').hexdigest()
    return d

def run(work,files,path):
    assert path.is_file() and dumpslice.gz_path(path).is_file() and dumpslice.orjson_path(path).is_file()
    os.environ.update(BENCH_DUMP_SLICE=str(path))
    o=work/'on.json'
    src=ROOT/'src'
    seen={}
    real=bz2native.files
    def record(root):
        v=real(root)
        assert v==checksum(root)
        seen[root.parent.name]=v
        return v
    with patch.object(bz2native,'files',side_effect=record):
        bz2native.bz2native_stage(src,o,2,pipeline.tree_rss_mb)
    n=json.loads(o.read_text())
    assert n['bz2native_parity_ok'] and n['bz2native_files']==len(seen['native'])>0
    assert list(seen)==['native','lbzip2'] and seen['native']==seen['lbzip2']
    assert any(k.endswith('manifest.jsonl') for k in seen['native'])
    threads=int(re.search(r'bz2: the native decoder, (\d+) threads',o.with_suffix('.log').read_text())[1])
    assert threads==dump.bz2_threads()
    print('Split and route, independently checked',len(seen['native']),'file hashes per decoder, byte parity passed.')
    print('Split reported',threads,'threads. Decoder-alone reported',n['bz2native_threads'],'with request',os.cpu_count())
    print('Standalone split_gz BZ2 and gzip commands',dump.decoder('bz2'),dump.decoder('gz'))
    # Deliberately run the core split and optional section independently
    # so we can compare raw results with ab.run_section before and after.
    with (work/'core.log').open('w') as log:
        first=pipeline.split_stage(src,files,4,work,log)
    assert first['split_parity_ok'] and first['split_census_complete']
    assert first['split_source_mb']==round(path.stat().st_size/1e6,1)
    p=work/'a.split-gz.json'
    cmd=[sys.executable,ROOT/'bench/pipeline.py','--split-gz',src,p,'4',*files]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    assert proc.returncode==0,(proc.stdout[-500:],proc.stderr[-800:],p.with_suffix('.log').read_text()[-500:] if p.with_suffix('.log').exists() else '')
    g=json.loads(p.read_text())
    for fmt,b in [('gz',156603056120),('orjson',103488697311)]:
        assert g[fmt+'_split_parity_ok']
        assert g[fmt+'_split_eta']==round(g[fmt+'_split_cpu_total']*b/(4e6*g[fmt+'_split_source_mb']))
    assert g['gz_split_manifests_sha256']==first['split_manifests_sha256']
    print('Separate core, gz and orjson samples passed split parity. CPU per byte projections reproduced for both extra splits.')
    print('BZ2 and gzip normalized digest',first['split_manifests_sha256'])
    for k in ['shards','q_ids','lag','late','head_lag','head_late']:
        vals=[obj[prefix+'split_census_'+k] for obj,prefix in ((first,''),(g,'gz_'),(g,'orjson_'))]
        assert len(set(vals))==1
        print('All three censuses',k,vals[0])
    for damaged in ('neither','manifest','orjson'):
        g1=dict(g)
        if damaged=='manifest':g1['gz_split_manifests_sha256']='different'
        if damaged=='orjson':g1['orjson_split_parity_ok']=False
        p.write_text(json.dumps(g1))
        arm=dict(first,arm='after')
        with patch.object(ab.subprocess,'run',return_value=None),patch.object(ab,'TIER',{'workers':4},create=True):
            ab.run_section('split_gz','a',ROOT,files,work,{},arm)
        data={'arms':{'before':{},'after':{}},'parity':{'after':{'ok':True}},'suite':{'ran':['split_gz']},'runs':[arm]}
        ab.checks(data)
        assert arm['gz_split_parity_ok']==(damaged!='manifest')
        assert ab.passed(data)==(damaged=='neither')
        print('Damaged',damaged,'arm gz flag',arm['gz_split_parity_ok'],'combined job flag',data['gz_split_parity_ok'])

if __name__=='__main__':
    data=Path(sys.argv[1]).resolve()
    names=['c0','r50','s30','s90']
    files=[str(data/(k+'.parquet')) for k in names]
    assert all(Path(f).is_file() for f in files)
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp),files,Path(sys.argv[2]).resolve())
