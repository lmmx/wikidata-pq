"""Check proposed explanatory strings, retaining all fields. Use the site interpreter.
Optional --live is the raw custom run directory, --store the pinned bench-results.
All report builds and record views target scratch copies.
"""
import sys,re,json,argparse,subprocess,shutil,os,itertools,importlib.util as util
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from markdown_it import MarkdownIt
from inventory import ROOT,HERE
from propose import help_text,reports
from full_archive import check
BENCH=ROOT/'bench'
FULL=BENCH/'full'
sys.path[:0]=[str(BENCH),str(FULL)]
import report,record
GFM=MarkdownIt('commonmark',{'html':True}).enable('table')
def load(name,p):
    spec=util.spec_from_file_location(name,p)
    lib=util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib
def get(d):return json.loads((d/'result.json').read_text())
def table_rows(markdown):
    tables=re.findall(r'(?m)(?:^\|.*?\|\n)+',markdown+'\n')
    out=[]
    for table in tables:
        h,fmt,*r=table.strip().splitlines()
        assert h.count('|')==fmt.count('|')
        assert all(s.count('|')==h.count('|') for s in r)
        tokens=GFM.parse(table)
        assert [t.type for t in tokens].count('table_open')==1
        assert [t.type for t in tokens].count('tr_open')==1+len(r)
        out.append(r)
    return out
def readout(new,r):
    check(r)
    old=report.summary(r)
    revised=new.summary(r)
    assert table_rows(old)==table_rows(revised)
    assert '10-s rates' not in revised and '±1 s' not in revised
    assert 'largest process (MiB)' in revised
    assert 'peak sampled tree RSS (MB)' in revised
    assert '12,000' in revised and '5,700' in revised and '7,980' in revised
    assert '6 runs, AMD EPYC' not in revised
    return revised
def published(new):
    ds={p.name[9:15]:p for p in sorted((FULL/'results').iterdir()) if p.is_dir()}
    assert len(ds)==7
    reconstructed={}
    for k,d in ds.items():
        r=get(d)
        reconstructed[k]=readout(new,r)
    assert 'ten sampling intervals' in reconstructed['094113']
    for a,b in itertools.permutations(ds.values(),2):
        def cells(text):
            rows,=table_rows(text)
            return [x.split('|')[2:-1] for x in rows]
        a0=report.compare(a,b)
        a1=new.compare(a,b)
        assert cells(a0)==cells(a1)
        if 'Streaming took' in a0:
            assert '0–100%' in a1
            assert re.findall(r'[+-]?\d+(?:\.\d+)?(?=%| s)',a0.split('\n\n')[-1])==re.findall(
                r'[+-]?\d+(?:\.\d+)?(?=%| s)',a1.split('\n\n')[-1].split('It can')[0])
    pair=new.compare(ds['095029'],ds['094113'])
    assert '+36.2 s' in pair and '58%' in pair
    print('Archived 7/7 recomputed, all data rows unchanged. Same cells for all 42 ordered comparisons.')
    print(pair.splitlines()[-1])
    return ds,pair
def live(new,d,tmp):
    for name in ['quick-serial','quick-overlap','named-serial','named-overlap']:
        dest=tmp/name
        dest.mkdir()
        source=d/name
        for f in source.glob('*.json*'):
            if f.name!='result.json':shutil.copy(f,dest/f.name)
        old=get(source)
        assert report.build(dest)==old
        r=new.build(dest)
        same=deepcopy(r)
        for here,there in [(same['ci_model'],old['ci_model']),
                           (same['per_gb']['modelled_release_linear'],old['per_gb']['modelled_release_linear'])]:
            assert here['what']!=there['what']
            here['what']=there['what']
        assert same==old
        assert readout(new,r)==(dest/'summary.md').read_text()
        stage=next(z for z in r['stages'] if z['stage']=='split')
        print(name,'rebuild equal apart from two what strings, sampled split tree MB',stage['peak_rss_tree_mb'],
              'maxrss MiB',stage['maxrss_one_process_mb'])
    cmd=[sys.executable,str(tmp/'bench/full/run.py'),'report',str(tmp/'quick-serial'),str(tmp/'quick-overlap')]
    assert new.compare(tmp/'quick-serial',tmp/'quick-overlap') in subprocess.check_output(cmd,text=True)
    print('Parser and report regeneration from two complete raw records passed')
    # Simulate leftover files, retaining current stage records.
    p=tmp/'quick-serial'
    a=get(p)
    for f in (d/'quick-overlap').glob('tail_finalise_run*.json'):shutil.copy(f,p/f.name)
    with open(p/'spans.jsonl','ab') as h:h.write((d/'quick-overlap'/'spans.jsonl').read_bytes())
    b=new.build(p)
    calls=lambda r:sum(t['calls'] for t in r['steps'].values())
    assert len(b['finalise_runs'])==len(a['finalise_runs'])+3
    assert calls(b)==calls(a)+calls(get(d/'quick-overlap'))
    assert b['total']==a['total']
    print('Stale tail records and appended spans. Finalise records',len(a['finalise_runs']),'to',len(b['finalise_runs']),
          'calls',calls(a),'to',calls(b),'stage CPU unchanged at',a['total']['cpu_s'])
def store_view(rec,source,tmp):
    d=tmp/'results'
    d.mkdir()
    shutil.copy(source/'records.jsonl',d/'records.jsonl')
    record.view(d)
    old=(d/'RECORDS.md').read_text()
    rec.view(d)
    new=(d/'RECORDS.md').read_text()
    assert new.startswith(rec.HEAD)
    body=lambda s:s[s.index('## bench '):]
    assert body(new)==body(old)==body((source/'RECORDS.md').read_text())
    tables=table_rows(new)
    assert sum(map(len,tables))==136
    print('Store, same',len(tables),'tables, headings and 136 rows as original. Intro changed.')
def help_cli(tmp):
    commands=[('run.py',[],['whole download','fresh output']),('run.py',['run'],['One file system','scaled stream']),
              ('run.py',['fetch'],['decimal GB','Requested width']),('run.py',['report'],['other']),
              ('splice.py',[],['eight alignments','discard text through','connections'])]
    for name,cmd,phrases in commands:
        text=subprocess.check_output([sys.executable,str(tmp/'bench/full'/name),*cmd,'--help'],text=True)
        for s in phrases:assert s.lower() in ' '.join(text.lower().split()),(s,text[:150])
    print('Parsed 5 proposed help pages including all three compute benchmark subcommands')
def run(args,tmp):
    mods=['help_full']
    if (HERE/'fragments/help_bench.py').exists():mods.append('help_bench')
    copy=help_text(mods)
    generated=reports(copy.edits)
    for p,s in (copy.edits|generated.edits).items():
        t=tmp/p
        t.parent.mkdir(exist_ok=True,parents=True)
        t.write_text(s)
    new=load('proposed_report',tmp/'bench/full/report.py')
    rec=load('proposed_record',tmp/'bench/record.py')
    ds,pair=published(new)
    if args.store:store_view(rec,args.store,tmp)
    if args.live:live(new,args.live,tmp)
    help_cli(tmp)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',type=Path)
    ap.add_argument('--store',type=Path)
    with TemporaryDirectory() as tmp:run(ap.parse_args(),Path(tmp))
