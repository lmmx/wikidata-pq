"""Inventory tracked base surfaces. Run from any directory with Python 3.13."""
import hashlib, re, subprocess, csv
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
BASE = 'd5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72'

def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)

def scope(p):
    if p.startswith(('docs/journal/', 'docs/JOURNAL', 'docs/pyarrow_bug_report/', 'docs/ops/', '.claude/', 'CLAUDE.')): return 'internal/history'
    if p.startswith(('docs/benchmarks/', 'bench/full/results/')): return 'records'
    if p.startswith('docs/dataset_cards/rendered/'): return 'generated'
    if p.startswith(('docs/dataset_cards/', 'docs/hf_collection/')): return 'hub'
    if p.startswith('docs/'): return 'site'
    if p.startswith('bench/'): return 'measurement'
    if p.startswith(('sae/', 'space/')): return 'demo'
    return 'repository'

if __name__ == '__main__':
    with (HERE/'evidence/surfaces.tsv').open('w') as f, (HERE/'evidence/stamps.tsv').open('w') as g:
        row=csv.writer(f,delimiter='\t',lineterminator='\n').writerow
        stamp=csv.writer(g,delimiter='\t',lineterminator='\n').writerow
        row(['role','path','base_blob','lines','proposed_overlay'])
        stamp(['page','declared_at','file','old_digest','base_digest','status'])
        for line in git('ls-tree','-r',BASE).decode().splitlines():
            info,p=line.split('\t')
            if not (p.endswith(('.md','.html')) or p in ('mkdocs.yml','space/data.js','docs/javascripts/bench-history.js','docs/stylesheets/bench-history.css','docs/dataset_cards_metadata.json','docs/dataset_cards_stats.json') or scope(p)=='records'): continue
            src=(ROOT/p).read_bytes()
            assert git('hash-object',p).decode().strip()==info.split()[-1],p
            row([scope(p),p,info.split()[-1],len(src.splitlines()),'yes' if (HERE/'drafts'/p).exists() else '—'])
            if scope(p)!='site' or not p.endswith('.md'):continue
            for path,old in re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})`',src.decode()):
                h=hashlib.sha256((ROOT/path).read_bytes()).hexdigest() if (ROOT/path).is_file() else '-'
                stamp([p,re.findall(r'Commit `(\w+)`',src.decode())[-1],path,old,h,'same' if old==h else 'changed' if h!='-' else 'missing'])
