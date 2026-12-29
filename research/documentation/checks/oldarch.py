"""Isolate numeric fields and reduce time logs from already-finished jobs (no CI calls).
Supply local <run>/<id>.zip files, as named in evidence/action-archives.tsv.
Do not extract or execute archive members. See oldmath.py for calculations on the table.
"""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from statistics import fmean
import sys, csv, json, zipfile, re
from store import HERE

EV=HERE/'evidence'
METRICS="""
n workers wall cpu_total chunk_cpu partition_cpu close_cpu sort_cpu compact_cpu
peak_sum_rss_mb device_written_mb pipeline_eta pipeline_eta_9 pipeline_eta_10
orjson_split_source_mb orjson_split_cpu_total orjson_split_wall_total split_source_mb split_wall_total split_cpu_total split_eta split_eta_10 eta eta_refs eta_9 eta_10 refs_eta
finalise_wall finalise_cpu finalise_source_mb finalise_x3_wall finalise_x3_cpu finalise_x3_wall_fit
finalise_fixed finalise_cpu_per_mb finalise_cpu_per_mb_8 finalise_eta finalise_eta_8 finalise_eta_9
claims_workers claims_workers_x3 claims_worker_cpu claims_worker_startup_cpu
release_claims_workers release_claims_workers_eta release_pipeline_workers pipeline_workers pipeline_worker_cpu
release_pipeline_workers_cpu pipeline_workers_cpu_scaled_10 release_pipeline_cpu release_pipeline_cpu_10
bucket_worker_rss_mb bucket_worker_rss_mb_x3 release_bucket_rows release_bucket_worker_rss_mb release_finalise_rss_mb
finalise_peak_rss_mb finalise_worker_peak_mb finalise_peak_rss_mb_x3 finalise_worker_peak_mb_x3
sort_sources sort_parts sort_buckets sort_bucket_rows sort_bucket_rows_max sort_spilled_share sort_flush_rows
sort_sources_x3 sort_parts_x3 sort_buckets_x3 sort_bucket_rows_x3 sort_bucket_rows_max_x3 sort_spilled_share_x3 sort_flush_rows_x3
pipeline_claims_cpu_main pipeline_claims_rows_main pipeline_claims_bytes_main pipeline_claims_source_main
pipeline_claims_cpu_scholar pipeline_claims_rows_scholar pipeline_claims_bytes_scholar pipeline_claims_source_scholar
release_claims_rows_scholar release_claims_mb finalise_claims_share claims_rows_scale_main claims_rows_scale_scholar claims_bytes_scale
measured_wall measured_cpu finalise_files finalise_keys release_files finalise_file_ms finalise_file_stages_cpu finalise_file_hashed_cpu
x3_compact_file_mb x3_other_key_max_mb refs_peak_rss_mb_x3 refs_cpu refs_wall refs_x3_cpu refs_x3_wall release_files_eta overlap_wall overlap_seq_wall overlap_upload_mb upload_eta_modelled
release_wall_modelled release_compute_end_modelled release_uploads_end_modelled release_split_end_modelled
release_split_end_modelled_17_1 release_wall_modelled_17_1 release_compute_end_modelled_17_1 release_uploads_end_modelled_17_1
finalise_link_0_wall finalise_link_7_wall overlap_link_7_wall overlap_link_7_up_s finalise_link_7_up_s finalise_link_7_down_s
""".split()
TABLES='claims labels descriptions aliases links entities claims_labels'.split()
FILE_COST={'compact.rewrite_table','sort_by_id.check_compacted_copy','sort_by_id.write_table'}

def by_call(calls):
    # In the old harness a subcall may lack a table. Use its nearest named ancestor.
    # Walk nesting per pid using recorded depth. Only count self seconds.
    stacks=defaultdict(list)
    byfn=Counter()
    for r in sorted(calls,key=lambda x:(x['pid'], x['t0'], x['depth'])):
        stack=stacks[r['pid']]
        while stack and (stack[-1]['depth']>=r['depth'] or stack[-1]['t']<r['t']):stack.pop()
        stack.append(r)
        name=next((a for s in reversed(stack) for x in s.get('of',[])
                   if (a:=re.split(r'[/ ]',x)[0]) in TABLES),'other')
        byfn[name,r['fn']]+=r['self']
    return byfn

def phases(z,n,arm):
    lines=[json.loads(l) for l in z.open(arm+'_r1.phases.jsonl')]
    marker={r['marker']:r['t'] for r in lines if 'marker' in r}
    def between(s):
        return [r for r in lines if 'fn' in r and marker[s]<=r['t']<=marker[s+' end']]
    a,b=[by_call(between(s)) for s in ('finalise','finalise x3')]
    diff={k:b[k]-a[k] for k in a.keys()|b.keys()}
    out={'phase_calls':len(lines)}
    for t in TABLES[:-1]+['other']:
        out['extra_'+t]=round(sum(c for (k,f),c in diff.items() if k==t),6)
        out['extra_file_'+t]=round(sum(c for (k,f),c in diff.items() if k==t and f in FILE_COST),6)
    out['extra_hash_claims']=round(diff.get(('claims','sort_by_id.check_compacted_copy'),0),6)
    if n in (81756,37787):
        chunks={r['pid']:r['chunk'] for r in map(json.loads,z.open(arm+'_r1.chunks.jsonl'))}
        assert set(chunks.values())=={0,1,2,3}
        calls=between('pipeline')
        work=Counter()
        jobs=defaultdict(list)
        fn=Counter()
        by_claim=Counter()
        for c in calls:
            f=c['fn']
            fn[f]+=c['self']
            if f in ('process.normalise_claims_direct','partitioning.core.place_unsplit'):
                jobs[c['pid']].append(c)
                work[chunks[c['pid']]]+=c['cpu']
        for c in calls:
            if any(q['t0']<=c['t0'] and c['t']<=q['t'] for q in jobs[c['pid']]):
                by_claim[c['fn']]+=c['self']
        chunks_raw=[json.loads(l) for l in z.open(arm+'_r1.chunks.jsonl')]
        exits={l['pid']:l['cpu'] for l in lines if l.get('proc')=='exit'}
        observed=[exits[c['pid']]-c['cpu'] for c in chunks_raw if c['pid'] in exits]
        out.update(measured_start=round(fmean(observed),8),raw_main=round(work[0]+work[1],6),raw_scholar=round(work[2]+work[3],6),
                   staged=round(sum(fn.values()),6),in_claims=round(sum(by_claim.values()),6))
        for f in ('process.normalise_in_schema','partitioning.core.write_table','partitioning.core.partition_parquet','push.core.merge_group'):
            out[f.split('.')[-1]]=round(fn[f],6)
            out[f.split('.')[-1]+'_claims']=round(by_claim[f],6)
    return out

def starts(row):
    out={}
    for name,suffix in [('finalise',''),('finalise_x3','_x3')]:
        processes=row['timeline'][name]['processes']
        kinds=list(processes.values())
        count=sum(v['workers'] for v in kinds)
        seen=sum(v['exits_seen'] for v in kinds)
        out['w'+suffix]=count
        out['out'+suffix]=round(sum(v['overhead_cpu'] for v in kinds)*count/seen,6)
        for k in ('idle','_bucket_source claims','_sort_bucket claims','_pack_file claims'):
            raw=processes.get(k)
            if raw:
                key=k.split(' ')[0].strip('_')
                out[key+suffix]=raw['workers']
                out[key+'_outside'+suffix]=raw['overhead_cpu']
    out["parent_rss"]=row["timeline"]["finalise_x3"]["claims_bucket_sorts"]["main_peak_rss_mb"]
    return out

def read(directory):
    with (EV/'action-archives.tsv').open() as f:
        entries=list(csv.DictReader(f,delimiter='\t'))
    assert len(entries)==len(set(e['id'] for e in entries))==67
    seen=set()
    for e in entries:
        file=directory/e['run']/(e['id']+'.zip')
        assert file.stat().st_size==int(e['bytes'])
        assert sha256(file.read_bytes()).hexdigest()==e['sha256']
        with zipfile.ZipFile(file) as z:
            assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
            j=json.loads(z.read('results.json'))
            n=int(e['run'][-5:])
            assert e['job']==f"round-{j['round']}-{j['order']}" and (n,e['job']) not in seen
            seen.add((n,e['job']))
            assert j['parity_ok']==j['gz_split_parity_ok']==(n!=19639)
            assert j['parity']['after']['ok']
            assert len(j['runs'])==2
            assert [x['arm'] for x in j['runs']]==(['before','after'] if j['order']=='forward' else ['after','before'])
            cpu=re.search(r'\b(7763|9V45|9V74|[0-9]{4}[A-Z0-9-]*)\b',j['machine']['cpu'],re.I)[1]
            tier=j['workload']['tier']
            assert (tier=='full')==(n in (19639,52042))
            for r in j['runs']:
                assert r['split_parity_ok']==(n!=19639)
                arm=r['arm']
                p={k:r[k] for k in METRICS if r.get(k) is not None}
                assert all(type(v) in (int,float) for v in p.values())
                if n in (81756,37787,13409,11915):
                    p.update(phases(z,n,arm))
                if n in (81756,37787,30334,18967,52042):
                    p.update(starts(r))
                if n==11915:
                    for side in ('main','scholar'):
                        for t in TABLES[:-1]:
                            p[side+'_'+t]=r['pipeline_tables'][side][t]['rows']
                yield dict(run=e['run'],id=e['id'],bench=j['bench'],tier=tier,round=j['round'],order=j['order'],
                           cpu=cpu,arm=arm,sha=j['arms'][arm]['sha'],ok=int(j['parity_ok']),**p)

def main(directory):
    rows=list(read(directory))
    assert len(rows)==134
    print('Digest, size, member CRC, order and parity checked for all 67 archives. Each row below counts jobs.')
    for run in sorted(set(r['run'] for r in rows)):
        js=[r for r in rows if r['run']==run and r['arm']=='after']
        print(run,js[0]['bench'],js[0]['tier'],len(js),'parity',sum(r['ok'] for r in js),
              js[0]['sha'][:8],dict(Counter(j['cpu'] for j in js)))
    print('phase logs',sum(1 for r in rows if 'phase_calls' in r), 'entries',sum(r.get('phase_calls',0) for r in rows))
    with (EV/'era-inputs.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r if k!='ok'))+['ok'],delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main(Path(sys.argv[1]))
