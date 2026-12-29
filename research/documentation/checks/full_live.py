"""Check scratch-only serial & overlapping jobs against raw logs and files.
Use kept runs as laid out in REPRODUCE.md. No changes to the runs."""
from full_archive import check,get,read,Path,sys,hashlib,report
from collections import Counter,defaultdict
import pyarrow.parquet as pq

def reconcile(d):
    m=get(d/'meta.json')
    r=get(d/'result.json')
    check(r)
    assert (d/'summary.md').read_text()==report.summary(r)
    hub=Path(m['work'])/'fakehub'
    t=r['total']
    assert m['ok'] and all(m['finalised'].values())
    assert r['config']['main']['bz2_decoder']=='native' and 'bz2: the native decoder' in (d/'run.log').read_text()
    stages=[get(d/f"stage_{n}.json") for n in m['stages_order']]
    assert [s['stage'] for s in r['stages']]==m['stages_order']
    assert all(s['rc']==0 for s in stages)
    assert t['cpu_s']==round(sum(s['cpu'] for s in stages),1)
    assert r['total']['wall_s']==m['wall_s']
    samples=read(d/'timeline.jsonl')
    assert r['total']['peak_rss_tree_mb']==round(max(s['rss_total'] for s in samples)/1e6)
    assert t['peak_disk_fall_bytes']==samples[0]['free']-min(s['free'] for s in samples)
    assert t['peak_work_tree_bytes']==max(s.get('du',0) for s in samples)
    assert t['min_mem_available_mb']==round(min(s['mem_avail'] for s in samples if s.get('mem_avail'))/1e6)
    assert t['first_chunk_s']==round(next(s['t'] for s in samples if s['lines']['split_chunks'])-m['t0'],1)
    assert t['other_cpu_s']==round(sum(samples[-1]['cpu'][i]-samples[0]['cpu'][i] for i in (0,1,2,5,6))/100-t['cpu_s'],1)
    for kind in ('upload','download'):
        rows=read(d/f'hub_{kind}s.jsonl')
        totals=defaultdict(Counter)
        for row in rows:
            totals[row['set']+'/'+row['kind']].update(calls=1,bytes=row['bytes'],files=row['files'])
        assert dict(totals)==r['transfers_not_timed'][kind]
    hashes=read(d/'hub_hashes.jsonl')
    assert sum(h['bytes'] for h in hashes)==r['standin_overhead']['hashed_bytes']
    assert round(sum(h['cpu'] for h in hashes),2)==r['standin_overhead']['hash_cpu_s']
    assert round(sum(h['s'] for h in hashes),2)==r['standin_overhead']['hash_wall_s']
    placed=read(d/'hub_placed.jsonl')
    assert len(placed)==r['post']['placed_files']
    last={row['path']:row for row in placed}
    assert sum(Path(p).exists() for p in last)==r['post']['placed_checked']
    for name,s in last.items():
        p=Path(name)
        if p.exists():
            a=p.stat()
            assert (a.st_ino,a.st_mtime_ns,a.st_size)==(s['ino'],s['mtime_ns'],s['size'])
    spans=defaultdict(list)
    for row in read(d/'spans.jsonl'):
        assert row['ok']
        key=row['set']+'/'+row['fn']
        if row['fn'] in ['sort_table','compact_table']:key+='/'+row['of']
        spans[key].append(row)
    assert set(spans)==set(r['steps'])
    for name,rows in spans.items():
        g=r['steps'][name]
        assert g['calls']==len(rows)
        assert abs(g['cpu_s']-sum(s['cpu_self']+s['cpu_children'] for s in rows))<=0.00501*len(rows)
        assert abs(g['wall_s']-sum(s['t1']-s['t0'] for s in rows))<=0.00501*len(rows)
    files=sorted(p for p in hub.rglob('*.parquet') if p.relative_to(hub).parts[1]=='build-'+m['release'])
    sha=hashlib.sha256()
    totals=defaultdict(Counter)
    counts=defaultdict(Counter)
    for p in files:
        sha.update(p.relative_to(hub).as_posix().encode()+b'\0'+hashlib.sha256(p.read_bytes()).digest())
        table=p.relative_to(hub).parts[0].split('__wikidata-')[1]
        who='scholar' if table.startswith('scholar-') else 'main'
        table=table.removeprefix('scholar-')
        counts[who][table]+=pq.read_metadata(p).num_rows
        totals[who,table].update(files=1,bytes=p.stat().st_size)
    assert sha.hexdigest()==r['post']['published_digest']
    assert totals=={(k,t):v for k,q in r['post']['published'].items() for t,v in q.items()}
    for k in counts:
        assert len(counts[k])==7
        assert counts[k]['entities']==r['outputs'][k]['rows']
    if d.name.startswith('named'):
        p=next(hub.glob('permutans__wikidata-scholar-claims_labels/*/*/*.parquet'))
        assert pq.ParquetFile(p).read(columns=['ref','field','label']).to_pylist()==[
            dict(ref='Q13442814',field='labels',label='test 13442814')]
    print(d.name,len(files),'Parquet files,',len(spans),'span categories reconciled. Digest',sha.hexdigest())
    for k in ('main','scholar'): print(' ',k,dict(sorted(counts[k].items())))
    return sha.hexdigest()

def verify(d):
    for name in ('serial','overlap'):
        f=d/name
        m=get(f/'meta.json')
        assert m['outputs']['main']['rows']==33334 and m['outputs']['scholar']['rows']==16666
        assert not m['ok'] and m['finalised']=={'main':True,'scholar':False}
        log=(f/'run.log').read_text()
        assert '[claims_labels] 0 rows written' in log
        assert '_out_dir(table).iterdir()' in log and 'FileNotFoundError' in log
        assert '20261012-scholar/compact/sort/out/claims_labels' in log
        assert not (f/'result.json').exists()
        print(name,'empty lookup, missing scholar sort output directory, main done, scholar incomplete, meta only')
    for key in ('named','quick'):
        assert reconcile(d/(key+'-serial'))==reconcile(d/(key+'-overlap'))
        print(key, 'serial and overlap output digests match')
if __name__=='__main__':verify(Path(sys.argv[1]))
