"""Match the 14 sections and individual historical claims to Git source.
The final test uses three old schema/transform definitions with the current locked Polars.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from collections import Counter
from versions import git,source,BASE,ROOT,HERE
import csv,ast,json,re
import polars as pl
CHECKS="""
7 386b392 partitioning/transforms.py no row is
7 771cdb9 main.py tbl == Table.ENTITIES
7 771cdb9 scripts/rebuild_entities.py def
7 f53dff8 scripts/hub_audit.py def
7 771cdb9 cards.py def _card_revision
7 aeb99e5 cards.py json.dumps
21 c328137 push/groups.py max(4,
21 c328137 compact.py def _chunk_range
21 24ffa5a scripts/release_eta.py def
21 a739602 compact.py def keep_as_hub_copy
21 d68f28d claims_labels.py "staged"
21 d68f28d config.py FINALISE_WORKERS =
21 6101272 claims_labels.py def _refs_leaves
21 b8a8129 claims_labels.py list_flatten
21 b8a8129 scripts/refs_bench.py def
21 dc5cb66 sort_by_id.py def _additive_exprs
21 dc5cb66 config.py SORT_BUCKET_WRITE_BYTES =
21 362c379 sort_by_id.py def _in_parallel
21 362c379 config.py SORT_WORKERS =
21 56f9ac6 parallel.py def
64 0a1c720 pool.py def closable
64 0a1c720 state.py def get_chunk_state
64 6243a2c config.py CHUNK_WORKERS =
64 f9a0532 scripts/bench_workers.py def
64 0a1c720 scripts/test_pool.py def
75 f2172dd Justfile release release previous
75 f2172dd hub.py FINALISE_DONE
75 f2172dd main.py FINALISE_DONE =
75 52bf22c process.py "datatype": pl.String,
75 4d592e6 process.py def _narrower
75 4d592e6 pyproject.toml polars-genson
75 f262b28 pyproject.toml polars-genson
75 2b50cd6 uv.lock 0.9.6
75 daedfc0 scripts/release_eta.py def
88 a276b12 scholarly.py SCHOLARLY_CLASSES =
88 a276b12 dump.py def route
88 5876d22 scripts/p31_survey.py def
94 9a45924 config.py RELEASE =
94 0355ad1 config.py HUB_REVISION =
94 0355ad1 pyproject.toml promote-release
94 dac9803 dump.py def entity_row
94 dac9803 process.py SITELINK_FIELDS["badges"]
94 dac9803 process.py ENTITY_SCHEMA =
94 1694e1a claims_labels.py STAGES =
94 7a5b8b5 dump.py USER_AGENT =
94 32e9351 sae/train.py Matryoshka
108 d9c530c sort_by_id.py part-
108 bc0e4af pyproject.toml download-wikidata
108 cdaa993 cards.py def
108 55eda3e cards.py run card-stats
117 0f00e15 config.py COMPACT_FILE_BYTES =
122 62217db process.py prune=
122 fd4385e config.py QUARANTINE_DIR =
122 7b25bd1 process.py "mainsnak__string":
122 bc82a57 pull/download.py RETRY_DELAYS_S =
122 8e3aff2 process.py tmp.replace(dst)
131 6a71990 push/core.py info.lfs.sha256
131 6a71990 push/core.py def verify_group
131 9103ecd partitioning/transforms.py CLAIMS_LABELS
131 1f7aeac config.py UNSPLIT_KEY =
131 1f7aeac partitioning/claims.py .explode("value"
131 96f67b7 main.py ctx.Process(
131 f507fec process.py claims_schema
131 189fe95 process.py "sitelinks": "map"
131 244fee7 process.py def check_ids
144 144f654 process.py decode=maps
144 144f654 process.py normalise_from_parquet(
148 c394f64 process.py def _map_schema
148 208f55b process.py DV_SCHEMA =
148 e75b24c process.py longitude
148 95affb8 state.py Step.
148 365568a main.py partition
154 11cc891 process.py normalise_from_parquet(
158 cf73632 state.py def update_state
158 a4122c3 pull/core.py path.stat().st_size
158 15235f4 testing_area/make_partitions.py parquet
158 f22599c main.py ThreadPoolExecutor
"""
def relative(path):
    return path if path.startswith(('scripts/','sae/','testing_area/','Justfile','uv.lock','pyproject.toml')) else 'src/wikidata/'+path
def timeline():
    titles={i:l[3:] for i,l in enumerate((ROOT/'docs/changelog.md').read_text().splitlines(),1) if l.startswith('## ')}
    inputs=[]
    for line in CHECKS.strip().splitlines():
        h,sha,path,term=line.split(' ',3)
        name=relative(path)
        try:body=source(sha,name)
        except Exception:print('path',line);continue
        at=next((i for i,l in enumerate(body.splitlines(),1) if term in l),None)
        if not at:print('unmatched',line); continue
        rev,date=git('show','-s','--format=%H %as',sha).split(' ')
        inputs.append([h,titles[int(h)],rev,date,name,at,term])
    assert len(inputs)==len(CHECKS.strip().splitlines()) and len(titles)==14
    assert set(int(v[0]) for v in inputs)==set(titles)
    with (HERE/'evidence/revisions.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['docs/changelog.md','heading','tree','author_date','source','line','key'])
        w.writerows(inputs)
    print('Historical source locations',len(inputs),'entries',len(titles))
def assignment(rev,rel,name):
    for n in ast.parse(source(rev,relative(rel))).body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets):
            return n.value
    raise KeyError(name)
def run():
    from wikidata import process
    from wikidata.partitioning.transforms import prepare_for_partition,Table
    for sha in ('dac9803','52bf22c','386b392',BASE):
        if sha==BASE:schema,prepare=process.ENTITY_SCHEMA,prepare_for_partition
        else:
            schema=eval(compile(ast.Expression(assignment(sha,'process.py','ENTITY_SCHEMA')),sha,'eval'),dict(pl=pl))
            entry=next(n for n in ast.parse(source(sha,relative('partitioning/transforms.py'))).body
                       if isinstance(n,ast.FunctionDef) and n.name=='prepare_for_partition')
            env=dict(pl=pl,Path=Path,RELEASE='20260928',Table=Table,UNSPLIT_KEY='all',UNSPLIT_COL='partition')
            exec(compile(ast.Module(body=[entry],type_ignores=[]),sha,'exec'),env)
            prepare=env['prepare_for_partition']
        rows=[{'type':'item','ns':0,'title':'Q31','pageid':31,'lastrevid':1,'modified':'2026-10-01T00:00:00Z'},
              {'type':'property','ns':120,'title':'Property:P31','pageid':42,'lastrevid':2,
               'modified':'2026-10-01T00:00:00Z','datatype':'wikibase-item'}]
        frame=pl.DataFrame({'id':['Q31','P31'],'entity':[json.dumps(x) for x in rows]})
        out=frame.select('id',pl.col('entity').str.json_decode(schema).struct.unnest())
        has_dt='datatype' in out.columns
        with TemporaryDirectory() as t:
            tab=Path(t)/'entities.parquet'
            out.write_parquet(tab)
            result=prepare(tab,Table.ENTITIES).collect()
        assert result['id'].to_list()==(['P31'] if sha=='52bf22c' else ['Q31','P31'])
        assert has_dt==(sha!='dac9803')
        print(sha[:7],'datatype column',has_dt,'after partition preparation',result['id'].to_list())
    classes=ast.literal_eval(assignment('a276b12','scholarly.py','SCHOLARLY_CLASSES'))
    from wikidata.scholarly import SCHOLARLY_CLASSES
    assert set(classes)==set(SCHOLARLY_CLASSES) and len(classes)==43
    print('same 43 routing ids')
    delays=eval(compile(ast.Expression(assignment('bc82a57','pull/download.py','RETRY_DELAYS_S')),'delay','eval'),{})
    print('original retry sleeps only',sum(delays),'s')
if __name__=='__main__':
    timeline()
    run()
