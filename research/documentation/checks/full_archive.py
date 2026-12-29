"""Reconcile the seven archived experiments. Only rendered summaries use the
project renderer. Other checks are predictions from the stored primitive fields.
The companion full_live.py also uses check() on new runs."""
from pathlib import Path
import json, hashlib, sys
root = Path(__file__).resolve().parents[3] / 'bench' / 'full'
sys.path.insert(0, str(root))
import report

N = 103_488_697_311
names = {'split': ('split',), 'pipeline': ('run_scholar', 'run_main'),
         'finalise': ('finalise', 'finalise_early', 'tail_finalise')}
seconds = {'split':12000, 'pipeline':5700, 'finalise':7980}

def get(p):
    return json.loads(p.read_text())

def read(path):
    return list(map(json.loads,path.read_text().splitlines()))

def check(r, archive=False):
    t, v = r['total'], r['per_gb']
    assert r['ok'] and all(r['finalised'].values()) and not r['cards']
    assert r['outputs']['entities']==sum(r['outputs'][s]['rows'] for s in ('main','scholar'))
    assert r['post']['placed_changed']==0 and r['post']['placed_copies']==0
    assert sum(t['files'] for q in r['post']['published'].values() for t in q.values()) <= r['post']['placed_checked']
    for s in r['stages']:
        assert s['rc']==0 and abs(s['wall_s']-s['end_s']+s['start_s']) < 0.101
        assert abs(s['user_s']+s['sys_s']-s['cpu_s'])<0.0011
        assert round(s['cpu_s']/s['wall_s'],2)==s['cores']
    assert t['cpu_s']==round(sum(s['cpu_s'] for s in r['stages']),1)
    for k in ('read_bytes','write_bytes'):
        assert t[k]==sum(s[k] for s in r['stages'])
    assert max(s['end_s'] for s in r['stages'])<=t['wall_s']+.05
    if r['orchestration']=='overlap':
        assert sum(s['wall_s'] for s in r['stages'])>t['wall_s']
    for k,s in r['claims_labels'].items():
        spans=[r['steps'][k+'/'+n] for n in ('build_claims_labels','compact_table/claims_labels','sort_table/claims_labels')]
        for f in ('cpu_s','wall_s'):
            assert s['build_'+f]==spans[0][f]
            assert s[f]==round(sum(part[f] for part in spans),2)
    b, j = r['dump']['bytes'],r['dump']['json_bytes']
    g, h = b/1e9, j/1e9
    assert v['bz2_gb']==round(g,4) and v['json_per_bz2']==round(j/b,2)
    for key in seconds:
        assert r['ci_model'][key+'_s']==seconds[key]
        ps=[s for s in r['stages'] if s['stage'] in names[key]]
        c=sum(p['cpu_s'] for p in ps)
        z=v[key]
        assert z['cpu_s_per_gb']==round(c/g,1)
        assert z['cpu_over_4_cores_s_per_gb']==round(c/4/g,1)
        assert z['model_s_per_gb']==round(seconds[key]/(N/1e9),1)
        assert z['measured_over_model']==round(z['cpu_over_4_cores_s_per_gb']/z['model_s_per_gb'],2)
        assert z['cpu_s_per_json_gb']==round(c/h,2)
        assert z['model_cpu_s_per_json_gb']==round(4*seconds[key]/(N/1e9*13.69),2)
        assert z['measured_over_model_per_json_byte']==round(z['cpu_s_per_json_gb']/z['model_cpu_s_per_json_gb'],2)
        if key=='split' or r['orchestration']=='serial':
            assert z['wall_s_per_gb']==round(sum(p['wall_s'] for p in ps)/g,1)
        else:
            assert 'wall_s_per_gb' not in z
    model=v['modelled_release_linear']
    for k in ('cpu_s','wall_s'):
        assert v['total'][k+'_per_gb']==round(t[k]/g,1)
        assert model[k]==round(t[k]*N/b)
    assert model['peak_disk_fall_gb']==round(t['peak_disk_fall_bytes']*N/b/1e9)
    assert model['disk_factor_measured']==round(t['peak_disk_fall_bytes']/b,2)
    if archive:
        assert r['machine']['cpu']['affinity']==4 and r['release']=='20261019'
        print(r['name'][9:15],r['code']['commit'][:7],t['wall_s'],t['cpu_s'],t.get('first_chunk_s'),
              t['peak_rss_tree_mb'],t['memory_used_peak_mb'],round(t['peak_disk_fall_bytes']/1e9,4),
              round(t['other_cpu_s']/t['wall_s'],4), r['post']['placed_checked'],r['post']['placed_files'],
              round(t['wall_s']*N/b/3600,3),model['peak_disk_fall_gb'],model['disk_factor_measured'])

def archive():
    ds={p.name[9:15]:p for p in sorted((root/'results').iterdir()) if p.is_dir()}
    runs={k:get(p/'result.json') for k,p in ds.items()}
    assert len(ds)==7
    print('id commit wall CPU first sampled_tree_MB peak_used_MB disk_GB other_cores checked placed linear_h linear_disk_GB disk_factor')
    for key, r in runs.items():
        p=ds[key]
        check(r,True)
        old=(p/'summary.md').read_text().splitlines()
        new=report.summary(r).splitlines()
        assert len(old)==len(new)
        assert [i for i,(x,y) in enumerate(zip(old,new),1) if x!=y]==[8]
        assert not (p/'meta.json').exists()
    print('Archived summaries vs current renderer differ at line 8 only, 7/7')
    win=[r for r in runs.values() if r['label'].startswith('windows')]
    ci=[r for r in runs.values() if r not in win]
    for group in (win, ci):
        assert len({r['dump']['sha256'] for r in group})==len({r['post']['published_digest'] for r in group})==1
        d=group[0]['dump']
        print(len(group),'runs',d['bytes'],d['json_bytes'],round(d['json_bytes']/d['bytes'],5),'JSON/bz2',
              d['sha256'],'published',group[0]['post']['published_digest'])
    w, c = runs['095900'],runs['100717']
    print('Windows, copied and re-encoded blocks, re-encoded share of compressed bytes',
           w['dump']['blocks_kept'],w['dump']['blocks_reencoded'],round(w['dump']['blocks_reencoded_bytes']/w['dump']['bytes'],5))
    for key in ('095900','100717','074539','075756'):
        r=runs[key]
        print(key,'split, pipeline, finalise and total CPU s per GB',
              *(r['per_gb'][k]['cpu_s_per_gb'] for k in (*seconds,'total')))
    for a,b in ((w,c),(runs['074539'],runs['075756'])):
        print(a['name'][9:15],'windows / control, CPU per bz2 byte by stage',
              *(round(a['per_gb'][k]['cpu_s_per_gb']/b['per_gb'][k]['cpu_s_per_gb'],4) for k in seconds),
              '(split, pipeline, finalise)')
        print('  per JSON byte',*(round((x['cpu_s']/a['dump']['json_bytes'])/(y['cpu_s']/b['dump']['json_bytes']),5)
                                 for x,y in ((a['stages'][0],b['stages'][0]),(a['total'],b['total']))))
    print('Model CPU s/GB',*(round(f*4e9/N,2) for f in seconds.values()))
    for p in w['stages']:
        print(p['stage'],p['wall_s'],p['cpu_s'],p['cores'],p['peak_rss_tree_mb'],p['write_bytes'],p['bound'])
    print('Finalise windows',[(p['start_s'],p['end_s'],p['wall_s']) for p in w['finalise_runs']])
    for key in ('main','scholar'):
        print(key, 'claims sort, group close, labels build wall/CPU',w['steps'][key+'/sort_table/claims']['wall_s'],
              w['steps'][key+'/close_group']['wall_s'],w['claims_labels'][key]['build_wall_s'],w['claims_labels'][key]['build_cpu_s'])
    for way, rows in w['transfers_not_timed'].items():
        print(way, {k:sum(z['bytes'] for q,z in rows.items() if q.endswith('/'+k)) for k in sorted({q.split('/')[1] for q in rows})})
    print('Hashes',w['standin_overhead'],round(100*w['standin_overhead']['hash_cpu_s']/w['total']['cpu_s'],3),'%')
    for i,j in (('074539','095900'),('080011','095029'),('075756','100717')):
        print(i,j,'change in wall, CPU by stage (%)',
              [(x['stage'],*(round(100*(y[k]/x[k]-1),1) for k in ('wall_s','cpu_s')))
               for x,y in zip(runs[i]['stages'],runs[j]['stages'])])
    s,l=runs['094113'],runs['095029']
    d=s['stream']
    assert d['bytes']==s['dump']['bytes']==d['source']['bytes']
    assert s['post']['stream_matches_cached'] and s['post']['stream_dump_sha256']==l['dump']['sha256']
    assert d['mean_mb_s']==round(d['bytes']/d['download_wall_s']/1e6,2)
    rates=[y for x,y in d['series_mb_s_10s']]
    while rates[-1]==0:rates.pop()
    assert all(x>0 for x in rates)
    assert {f'p{i}':sorted(rates)[len(rates)*i//100] for i in (10,50,90)}==d['rate_mb_s_10s']
    print('Stream',rates,d['rate_mb_s_10s'],d['at_download_end'],d['download_wall_s'],d['source']['connections'],'connections')
    diff=s['total']['wall_s']-l['total']['wall_s']
    print('Wall delta, relative, 1 - delta/download',round(diff,3),round(diff/l['total']['wall_s'],5),round(1-diff/d['download_wall_s'],5))
    assert '58%' in report.compare(ds['095029'],ds['094113'])
    print('Stream peak free-space fall',s['total']['peak_disk_fall_bytes'],'includes new input bytes')
    return runs

if __name__=='__main__':
    archive()
