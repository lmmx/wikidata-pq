"""Small offline counterexamples. Run with the locked project interpreter."""
import bz2, gzip, contextlib, io, json, os, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

for k in list(os.environ):
    if k.startswith('WIKIDATA_'):
        del os.environ[k]
os.environ.update(HF_HUB_OFFLINE='1', WIKIDATA_RELEASE='20990101')
import polars as pl
from wikidata import dump, scholarly, main, hub, config, cross_run
from wikidata.push.groups import group_end, Group
from wikidata_reshape import Bz2Decoder

def snak(n):
    return dict(snaktype="value",property="P31",datavalue=dict(
        value={"entity-type":"item","numeric-id":n,"id":f"Q{n}"},type="wikibase-entityid"),datatype="wikibase-item")

def item(n,scholar=False):
    q=f"Q{n}"
    return dict(type="item",id=q,labels={"en":dict(language="en",value=f"test {n}")},
        descriptions={"en":dict(language="en",value="demo")},aliases={"en":[dict(language="en",value="alias")]},
        claims={"P31":[dict(mainsnak=snak(13442814 if scholar else 5),type="statement",id=q+"$demo",rank="normal")]},
        sitelinks={"enwiki":dict(site="enwiki",title=q,badges=[])},
        ns=0,title=q,pageid=n,lastrevid=n,modified="2026-01-01T00:00:00Z")

def line(x):
    return json.dumps(x,separators=(',',':')).encode()

def routing():
    assert len(scholarly.SCHOLARLY_CLASSES)==43
    alt=item(21)
    alt["claims"]["P31"][0]["qualifiers"]={"P31":[snak(13442814)]}
    dep=item(22,True)
    dep["claims"]["P31"][0]["rank"]="deprecated"
    strange=item(23,True)
    value=strange['claims']['P31'][0]['mainsnak']['datavalue']['value']
    strange['claims']['P31'][0]['mainsnak']['datavalue']['value']=dict(reversed(value.items()))
    rows=[line(x) for x in (alt,dep,strange)]
    f,_,_=dump.reshape(rows)
    assert f.select(scholarly.is_scholarly(pl.col("claims"))).to_series().to_list()==[False,True,False]
    print("P31 qualifier / deprecated mainsnak / reordered item keys on text path = main / scholar / main")
    assert dump.bz2_decoder()=="native" and 1<=dump.bz2_threads()<=4
    try: Bz2Decoder(0)
    except ValueError: pass
    else: raise AssertionError("zero accepted")
    data=b'[\n'+b',\n'.join(map(line,[item(2),item(10),item(3,True),item(4)]))+b'\n]\n'
    path=dump.dump_path(config.RELEASE)
    path.parent.mkdir(parents=True)
    path.write_bytes(bz2.compress(data))
    gz=path.with_suffix('.gz')
    gz.write_bytes(gzip.compress(data))
    assert list(dump._dump_lines(gz,[0])) == list(dump._dump_lines(path,[0]))
    with patch.object(dump,'CHUNK_ENTITIES',2),patch.object(dump,'route',side_effect=InterruptedError):
        try: dump.split(workers=1)
        except InterruptedError: pass
        else: raise AssertionError("no route call")
    dump.split(workers=1)
    assert dump.SPLIT_DONE.exists() and not dump.ROUTE_DONE.exists()
    try: dump.split_manifest()
    except SystemExit as err: assert "route.done" in str(err)
    else: raise AssertionError("premature completion")
    dump.route()
    print("native == gz lines, split.done alone skips split, explicit route completes")
    for name,expected in [('main',[(0,0,['Q2','Q10']),(1,1,['Q4'])]),('scholar',[(0,1,['Q3'])])]:
        d=dump._sets()[name]
        got=[]
        for e in dump._read_jsonl(d/'manifest.jsonl'):
            f=pl.read_parquet(d/e["file"])
            got.append((e["chunk"],e["split_chunk"],f['id'].to_list()))
            assert f.columns==['id'],(f.columns,e)
            assert dump._manifest_row(e)['size']==e['bytes']+e['entities_bytes']+e['claims_bytes']+sum(e['terms_bytes'].values())
        assert got==expected,got
        print(name,got,'part columns = [id]')
    rows=dump.split_manifest().to_dicts()
    main._init_new(rows, config.STATE_DIR)
    f=config.ROOT_DATA_DIR/rows[0]['file']
    data=f.read_bytes()
    f.write_bytes(data[:-1]+bytes([data[-1]^1]))
    try: dump.check_chunk(0,config.STATE_DIR)
    except RuntimeError as err: assert "sha256" in str(err)
    else: raise AssertionError("damage missed")
    dump.check_chunk(0,config.STATE_DIR,{**rows[0],"sha256":None})
    print("same-size damage refused with SHA-256, accepted with old size-only entry")

class Local:
    def __init__(self): self.commits=[]; self.tags=[]; self.deletions=[]
    def list_repo_refs(self,repo_id,**kw):
        return NS(tags=[] if repo_id.endswith('-labels') else [NS(name=config.RELEASE)],
                  branches=[NS(name=config.HUB_REVISION)])
    def list_repo_files(self,repo_id,revision,**kw):
        return [str(i) for i in range(999)] if revision else ['stale']
    def create_tag(self,repo_id,tag,**kw): self.tags.append(tag)
    def create_commit(self,repo_id,operations,**kw): self.commits.append(operations)
    def delete_branch(self,repo_id,**kw): self.deletions.append(repo_id)

def promotion():
    api=Local()
    try: hub.promote("before",api=api)
    except SystemExit as e: assert "finalise.done" in str(e)
    else: raise AssertionError("missing guard")
    (config.STATE_DIR/main.FINALISE_DONE).touch()
    hub.promote("before",api=api)
    assert api.tags==['before',config.RELEASE] and len(api.deletions)==1
    assert list(map(len,api.commits))==[1000,1]
    assert api.commits[1][0].path_in_repo=="stale"
    print("promotion guard, 1000 copies then 1 deletion, six tagged repos skipped")

def schedules():
    class Process:
        def poll(self): return None
        def wait(self): return 0
    def start(i,name,scholar):
        seen.append(name)
        cross_run.mark_written(cross_run.state_dir(scholar))
        return Process()
    seen=[]
    gate=Path("status")
    gate.write_text("1")
    assert cross_run.run_release(start,after=gate)==1 and seen==['main']
    seen.clear()
    gate.write_text("0")
    assert cross_run.run_release(start,after=gate)==0 and seen==['main','scholar','main']
    print("nonzero scholar gate blocks after main, zero permits all three before joins")
    assert group_end([6],10) is None and group_end([6,5,8],10)==2
    assert group_end([10,1],10)==1 and group_end([12],10)==1
    assert Group(0,1,2).name=='chunks-00000-00001'
    print("short, crossing, exact and oversized groups passed")

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        for test in (routing,promotion,schedules):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                test()
            for s in out.getvalue().splitlines():
                if not s.startswith(('[','bz2:', 'Splitting ', 'Wrote ', 'Routing ', 'Routed:', 'releases/', 'Census')):
                    print(s)
