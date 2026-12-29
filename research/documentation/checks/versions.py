"""Read the first-parent record, match notes to definitions and attribute observations.
A source anchor confirms presence in that tree. It cannot validate a timing.
"""
from collections import Counter
from pathlib import Path
from functools import lru_cache
import csv, json, re, subprocess as sp, sys
from store import HERE,ROOT,runs,OFF_BRANCH
BASE='d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72'
def git(*args):
    return sp.check_output(['git','-C',ROOT,*args], text=True).rstrip()
@lru_cache(None)
def source(sha,file):
    return git('show',f'{sha}:{file}')
# Each line selects a necessary implementation detail at the time written.
NEEDLES="""
1.0.0 combine.py T95
1.1.0 version.py def compatible
1.1.1 .github/workflows/bench.yml Comment (launch)
2.0.0 combine.py def paired
2.0.1 comment.py ARROW =
2.1.0 combine.py 121
2.1.1 .github/workflows/bench.yml grep -qiE
3.0.0 pipeline.py HF_HUB_OFFLINE
3.0.1 pipeline.py shutdown_shared
3.1.0 .github/workflows/bench.yml bench/wheels
3.1.1 combine.py scale = lambda a: mean(fig(a, "wall"))
4.0.0 pipeline.py finalise_x3_wall_fit
5.0.0 parity.py ordered
5.1.0 combine.py def ratios_of
5.1.1 combine.py quiet +=
6.0.0 phases.py def summarise
7.0.0 pipeline.py split_parity_ok
7.1.0 phases.py thread_time
7.2.0 ab.py gz_split_parity_ok
7.3.0 phases.py "_read_bucket"
7.4.0 pipeline.py def sort_shape
7.5.0 timeline.py def sample
8.0.0 timeline.py def _memory
9.0.0 timeline.py def _workers
10.0.0 pipeline.py def claims_model
11.0.0 dumpslice.py def dump_escaped
12.0.0 pipeline.py def claims_parity
13.0.0 pipeline.py ta.schema.equals
14.0.0 pipeline.py def built_parity
14.1.0 pipeline.py def claims_refs
15.0.0 pipeline.py SINGLE =
15.1.0 pipeline.py def files_model
15.2.0 pipeline.py def tables_model
16.0.0 pipeline.py def claims_labels_stage
17.0.0 overlap.py def overlap
17.1.0 combine.py def geometric
17.2.0 link.py class Link
17.3.0 misfit.py def misfit_stage
17.4.0 overlap.py def _main_uploads_end
17.5.0 parity.py def canonical
17.6.0 link.py cross_run
17.8.0 pipeline.py def split_census
17.9.0 evolve.py def evolve_stage
17.12.0 link.py def release_commits
17.14.0 bz2native.py def bz2native_stage
17.15.0 tiers.py PATHS
17.16.0 overlap.py release_local_wall_modelled
17.17.0 i9.sh combine.py
17.18.0 i9-ladder.sh submit
17.19.0 run-queue.sh suspend
17.20.0 bz2cap.sh 0.3.4
17.23.0 bz2cap.sh 0.5.6
18.0.0 dumpslice.py out["datatype"]
"""
def find(sha,file,token):
    rel=file if file.startswith('.') else 'bench/'+file
    for i,line in enumerate(source(sha,rel).splitlines(),1):
        if token in line:return f'{rel}:{i} {token}'
    raise ValueError((sha,rel,token))

def version(sha):
    return re.search(r'version = "(.+)"',source(sha,'bench/pyproject.toml'))[1]

def verify(store):
    notes=source(BASE,'bench/CHANGELOG.md').splitlines()
    headings={m[1]:(i,m[2]) for i,l in enumerate(notes,1) if (m:=re.fullmatch(r"## \[([\d.]+)\] - (.*)",l))}
    src=git('rev-list','--first-parent',BASE,'--','bench/pyproject.toml').splitlines()
    releases={version(sha):sha for sha in src}
    needles={v:(f,t) for v,f,t in [line.split(' ',2) for line in NEEDLES.strip().splitlines()]}
    assert len(src)==len(releases)==52
    assert set(headings)-set(releases)=={'1.0.0','17.21.0','17.22.0'}
    assert len(headings)==55
    # Anchor 1.0 retrospectively to the last tree before versioning.
    releases['1.0.0']=git('rev-parse',releases['1.1.0']+'^')
    after=Counter()
    for e,_,jobs in runs(store):
        v=e['bench']
        assert v in headings
        after[v,e['tier']]+=1
        sha=e['commit']
        if sha in OFF_BRANCH:continue
        own=version(sha) if git('ls-tree',sha,'bench/pyproject.toml') else 'unversioned'
        if v!=own:print('measured',sha[:7],e['tier'],'by',v,'checkout',own)
    rows=[]
    for i,(v,(start,date)) in enumerate(headings.items()):
        end=next((n-1 for n,_ in list(headings.values())[i+1:i+2]),len(notes))
        assert start<end
        sha=releases.get(v,releases['17.23.0'])
        when,subj=git('show','-s','--format=%as%x09%s',sha).split('\t')
        pr=re.search(r'\(#(\d+)\)$',subj)[1]
        # Confirm each entry really appeared at the mapped point, and flag later edits.
        prior=sha if v!='1.0.0' else releases['1.1.0']
        original=source(prior,'bench/CHANGELOG.md')
        anchor=f'## [{v}] - '
        assert anchor in original
        then=original.split(anchor)[1].split('\n## [')[0].split('\n[')[0].strip()
        now='\n'.join(notes).split(anchor)[1].split('\n## [')[0].split('\n[')[0].strip()
        if when!=date or then!=now:print(v,'entry',date,'master',when,'later edits',then!=now)
        if v in needles:
            item=find(sha,*needles[v])
        else:item='intermediate, bundled in 17.23.0'
        rows.append([v,f'{start}-{end}',date,sha,'#'+pr,when,after[v,'quick'],after[v,'full'],item])
    with (HERE/'evidence/bench-versions.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('bench lines entry_date on_master PR author_date quick_records full_records source_anchor'.split())
        w.writerows(rows)
    cited=set(re.findall(r'\b40\d{9}\b','\n'.join(notes)))
    ids={e['run'].rsplit('/',1)[1] for e,_,_ in runs(store)}
    assert not cited&ids
    print(len(cited),'cited Actions runs, none the master/full record jobs')
    print(len(rows),'headings,',len(src),'version changes,',len(needles),'first-parent implementation anchors')
    print('records in',len({v for v,t in after}),'versions. Version gaps within 17 before 17.23:',
          *[n for n in range(24) if f'17.{n}.0' not in headings])
if __name__=='__main__':verify(Path(sys.argv[1]))
