# stages5.py RUNS.jsonl...: medians a stage: CPU by role, stage throughput (JSON GB over the stage's CPU or wall), waits
import json,statistics as s,sys
K=['cpu_decode_workers','cpu_decode_scan','cpu_main','cpu_worker_reshape','cpu_worker_write','cpu_pools','wall_reshape','wall_write_claims','wall_write_terms','wall_write_entities','main_decoder_wait','main_window_full','main_drain','cores_steady','decode_end']
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; A=[a for a in ('S35','M35','D35','M38','D38') if any(r['arm']==a for r in R)]
    print('##',f,'json GB',R[0]['json_gb']); print('%-34s'%'',*['%7s'%a for a in A])
    m=lambda k,a: s.median(k(r) if callable(k) else r.get(k,0) for r in R if r['arm']==a)
    for k in K: print('%-34s'%k,*['%7.2f'%m(k,a) for a in A])
    D=lambda r:r.get('cpu_decode_workers',0)+r.get('cpu_decode_scan',0)
    for n,k in (('decode, JSON MB/CPU-s',lambda r:1e3*r['json_gb']/D(r)),('scan and build, JSON MB/CPU-s',lambda r:1e3*r['json_gb']/r['cpu_worker_reshape']),('encode and write, JSON MB/CPU-s',lambda r:1e3*r['json_gb']/(r['cpu_worker_write']+r['cpu_pools'])),('whole split, JSON MB/s wall',lambda r:1e3*r['json_gb']/r['wall'])): print('%-34s'%n,*['%7.0f'%m(k,a) for a in A])
