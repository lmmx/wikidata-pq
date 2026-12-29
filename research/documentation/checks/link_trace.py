"""Independent reconstruction of the counts and times from link_run's file log.
The .s field on a transfer times a sleep under a file lock, not a remote request.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,math
from inventory import HERE

sets=['main','scholar']
sample=dict(main=51213436,scholar=25252181)
scale=dict(main=44700000000/sample['main'],scholar=49500000000/sample['scholar'])

def totals(paths,files=False):
    r={k:{} for k in sets}
    for path,v in paths.items():
        repo,tag,*rest=path.split('/')
        assert tag=='build-20261012' and rest[-1].endswith('.parquet')
        table=repo.split('__wikidata-')[1]
        k='scholar' if table.startswith('scholar-') else 'main'
        t=table.removeprefix('scholar-')
        n=1 if files else v[0] if isinstance(v,list) else v
        r[k][t]=r[k].get(t,0)+n
    return r

def digest(paths):
    h=hashlib.sha256()
    for path in sorted(paths,key=lambda n:n.split('/')):
        h.update(path.encode()+b'\0'+bytes.fromhex(paths[path][1]))
    return h.hexdigest()

def rows(d,file):
    f=d/'traces'/(file+'.jsonl')
    return list(map(json.loads,f.read_text().splitlines())) if f.is_file() else []

def amount(by_table):return sum(sum(v.values()) for v in by_table.values())

def validate(d,trace,lb):
    final=d.name.startswith('finalise')
    oh=d.name.endswith('oh')
    ts=408 if final else 1020
    rate=60e6 if '_60' in d.name else 7e6
    vals=json.loads((d/'raw.json').read_text())
    files=vals['paths']
    assert totals(files)==lb['published' if final else 'group']
    assert totals(files,True)==lb['counts']['published_files' if final else 'group_files']
    assert trace[d.name+'_wall']==(vals['stats']['wall'] if final else vals['stats'][0])
    if final:
        assert vals['cross'] and len(files)==3448
        assert digest(files)==vals['stats']['digest']
        assert (HERE/'evidence/full-live.txt').read_text().count('Digest '+digest(files))==2
        assert len(vals['stats']['walls'])==3
    else:
        step=['split',4,False,0]
        expected=[[step],[['scholar',4,False,0]],[['main',4,False,0]]] if d.name=='overlap_seq' else [
             [step,['scholar',2,True,10],['main',2,True,10]]]
        assert vals['processes']==expected and len(files)==3535
        if 'link' not in d.name:
            assert round(sum(files.values())/1e6,1)==trace[d.name+'_upload_mb']
            return files

    calls,moves=[rows(d,v) for v in ('calls','transfers')]
    kind=Counter(c['kind'] for c in calls)
    if final:
        assert kind==Counter(commit=24) and sum(c['files'] for c in calls)==3448
        for k in sets:
            by=Counter(c['repo'].split('-',1)[1].removeprefix('scholar-') for c in calls if c['set']==k)
            assert by==lb['counts']['commits'][k]
        if d.name=='finalise_link_0':
            assert not moves
            return files
    else:
        assert kind==Counter(group=30,file=12) and sum(c['files'] for c in calls if c['kind']=='group')==3535
        assert sum(c['bytes'] for c in calls if c['kind']=='group')==sum(files.values())
        assert sum(c['bytes'] for c in calls if c['kind']=='file')==57689
        assert sum(u['way']!='up' for u in moves)==0
    assert Counter((u['kind'],u['repo'],u['bytes']) for u in moves if u['way']=='up')==Counter(
        (c['kind'],c['repo'],c['bytes']) for c in calls if c['bytes'])
    for c in calls:
        x,y=(1.,1.) if c['kind']=='file' else lb['counts']['finalise_weights' if final else 'push_weights'][c['set']]
        assert c['c0_s']==(round(x*5/ts,5) if oh else 0)
        assert c['q_s']==(round(y*.2*c['files']/8/ts,5) if oh else 0)
    if oh:
        assert trace[d.name+'_added_s']==round(sum(x['added_s'] for x in calls),2)
    for m in moves:
        intended=m['bytes']*scale[m['set']]/ts/(rate if m['way']=='up' else 75e6)
        # A four-decimal elapsed time. A wait may overshoot.
        assert m['s']+0.000051>=intended,(m,intended)
    busy={k:round(sum(m['s'] for m in moves if m['way']==k),2) for k in ['up','down']}
    assert busy['up']==trace[d.name+'_up_s']
    if final:
        assert busy['down']==trace[d.name+'_down_s']
        assert sum(m['bytes'] for m in moves if m['way']=='down')==amount(lb['group'])
        if not oh:
            hidden=1-(trace[d.name+'_wall']-trace['finalise_link_0_wall'])/sum(busy.values())
            assert round(hidden,3)==trace[d.name+'_hidden']
    print(d.name,'calls',dict(kind),'transfers',len(moves),'scaled delay and logged totals checked')
    return files

def main(d):
    trace=json.loads((d/'outputs.json').read_text())
    assert not (d/'egress').exists()
    lb=trace['finalise_link_bytes']
    assert lb['sample']==sample and lb['counts']['groups']==dict(main=2,scholar=3)
    assert lb['cross_run']==32e9 and lb['pending']==64e9 and lb['early'] and not lb['kept']
    assert round(amount(lb['published'])/1e6,1)==trace['finalise_link_published_mb']
    assert round(sum(sum(t.values())*scale[k] for k,t in lb['group'].items())/7e6)==trace['upload_eta_modelled']
    for cases in (('overlap_seq','overlap','overlap_link_7','overlap_link_7_oh'),
                  tuple('finalise_link_'+s for s in ['0','7','60','7_oh','60_oh'])):
        paths=[validate(d/k,trace,lb) for k in cases]
        assert all(p==paths[0] for p in paths)
        print(len(paths),'inventories agree on',len(paths[0]),'paths and',amount(totals(paths[0])),'bytes')
    print('First cards 12, total 57689 bytes, timed by linked group runs, absent from group Parquet inventory.')
    print('Same digest over paths and individual file hashes in five finalise passes and two full-mode runs.')
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
