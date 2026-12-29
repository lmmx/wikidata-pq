"""Stamp the proposed references with the bytes actually reviewed. Check history."""
from inventory import BASE,HERE,ROOT,git
from collections import Counter,defaultdict
from hashlib import sha256
import csv,re,sys
MARK='??? info "Documented against"'
# Preserve the existing lists, extend them for related implementation paths
# and add provenance to the map, setup and older-build instructions.
EXTEND={
    'guide/setup':'@pyproject.toml @uv.lock @Justfile @reshape/pyproject.toml @reshape/Cargo.toml @reshape/Cargo.lock config dump hub',
    'guide/release':'config cross_run state',
    'guide/monitoring':'main dump config parallel sort_by_id handover',
    'guide/tuning':'@Justfile dump main parallel pool sort_by_id push/groups',
    'guide/source-copy':'@Justfile config main pull/core pull/download process claims_numeric claims_refs cards',
    'reference/index':'@pyproject.toml @Justfile dump main process pool push/core claims_labels compact sort_by_id hub',
    'reference/dump':'config claims_build claims_numeric entities_build release_schema schema_evolution @reshape/src/lib.rs @reshape/src/bz2_py.rs @reshape/src/lines.rs @reshape/Cargo.lock @reshape/src/scan.rs @reshape/src/claims.rs @reshape/src/snaks.rs @reshape/src/terms.rs',
    'reference/run':'config dump push/groups push/turn push/core handover',
    'reference/push':'config main partitioning/core partitioning/fused partitioning/rowgroups push/turn handover hub sort_by_id @reshape/src/fuse.rs',
    'reference/process':'claims_build claims_refs claims_numeric claims_schema entities_build release_schema schema_evolution partitioning/claims sort_by_id compact @src/wikidata/schemas/claims.avsc @reshape/src/claims_arrow.rs',
    'reference/partitioning':'partitioning/fused partitioning/rowgroups schema_evolution claims_refs @reshape/src/fuse.rs @reshape/src/partition.rs @reshape/src/rowgroups.rs @reshape/src/terms.rs process push/core main card_stats',
    'reference/claims-labels':'claims_refs claims_schema partitioning/claims sort_by_id compact main',
    'reference/compact':'config sort_by_id schema_evolution handover partitioning/rowgroups',
    'reference/sort':'config compact parallel schema_evolution claims_labels handover',
    'reference/config':'dump main pool parallel cross_run push/groups @Justfile',
    'reference/cards':'config main sort_by_id claims_labels hub',
    'reference/hub':'main config cross_run @Justfile',
    'reference/pull':'config pool main',
    'reference/finalise':'config cross_run handover claims_labels compact sort_by_id',
    'reference/scripts':'@scripts/avro_schemas.py @scripts/test_claims_schema.py @scripts/test_schema_evolution.py @scripts/debugging/profile_chunk.py @scripts/check_page_index.py @scripts/hub_audit.py @scripts/rebuild_entities.py @scripts/refs_bench.py @scripts/test_group_rule.py @scripts/test_finalise_early.py @scripts/test_finalise_cross_run.py @scripts/test_overlap_restart.py @scripts/test_partitioning.py @bench/pipeline.py',
}
def resolve(name):
    return name[1:] if name.startswith('@') else 'src/wikidata/'+name+'.py'
def run(check_only):
    pages=defaultdict(list)
    stats=Counter()
    with (HERE/'evidence/stamps.tsv').open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            path=r['file']
            before=git('show',f"{r['declared_at']}:{path}")
            assert sha256(before).hexdigest()==r['old_digest']
            stats[r['status']]+=1
            pages[r['page']].append(path)
    print('historical citations match their declared commit:',sum(stats.values()),dict(stats))
    assert set(pages)<={'docs/'+k+'.md' for k in EXTEND}
    for doc,extras in EXTEND.items():
        page='docs/'+doc+'.md'
        for name in extras.split():
            path=resolve(name)
            if path not in pages[page]:pages[page].append(path)
    assert all(p.relative_to(HERE/'drafts').as_posix() in pages
               for p in (HERE/'drafts/docs/reference').glob('*.md'))
    date=git('show','--format=%cs','-s',BASE).decode().strip()
    seen={}
    rows=[]
    for page,paths in sorted(pages.items()):
        target=HERE/'drafts'/page
        old=target.read_text()
        draft=old.split(MARK)[0].rstrip()+'\n\n'+MARK+'\n'
        draft+=f'    Commit `{BASE[:8]}` ({date}). See [About these docs](../about.md) to check for changes.\n\n'
        draft+='    | File | SHA-256 |\n    |---|---|\n'
        for path in paths:
            if path not in seen:
                payload=git('show',f'{BASE}:{path}')
                assert payload==(ROOT/path).read_bytes()
                seen[path]=sha256(payload).hexdigest()
            digest=seen[path]
            draft+=f'    | `{path}` | `{digest}` |\n'
            rows.append((page,path,digest))
        if check_only:assert old==draft,page
        elif old!=draft:target.write_text(draft)
    target=HERE/'evidence/draft-stamps.tsv'
    txt='page\tfile\tsha256\n'+''.join('\t'.join(row)+'\n' for row in rows)
    if check_only:assert target.read_text()==txt
    else:target.write_text(txt)
    print('drafts with citations',len(pages),'files',len(seen),'file mentions',len(rows),'base',BASE)

if __name__=='__main__':run('--check' in sys.argv)
