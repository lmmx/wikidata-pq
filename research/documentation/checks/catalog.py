"""Produce all three card families with shipped functions, in an empty scratch directory.
Run in order: make dump, make scholar, make legacy, render dump, render scholar, render legacy.
All generated releases and data are artificial. Only the older tracked figures may be staged.
"""
from pathlib import Path
import os,sys,json,bz2,contextlib,io,difflib,hashlib,re
from unittest.mock import patch
from types import SimpleNamespace as NS
from seed import item,snak,line
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
WORK=Path(sys.argv[1]).resolve()
action,mode=sys.argv[2:4]
assert mode in ('dump','scholar','legacy') and action in ('make','render')
assert ROOT not in WORK.parents and WORK!=ROOT and not (WORK/'.git').exists()
for k in list(os.environ):
    if k.startswith('WIKIDATA_'): del os.environ[k]
sch=mode=='scholar'
legacy=mode=='legacy'
if not legacy:os.environ['WIKIDATA_RELEASE']='20990101'
if sch:os.environ['WIKIDATA_SCHOLAR']='1'
os.environ.update(HF_HUB_OFFLINE='1',WIKIDATA_CARD_FIGURES_DIR=str(WORK/mode/'figures'))
import polars as pl
import pyarrow.parquet as pq
from wikidata import config as c, main,dump,claims_labels as cl, state,cards,card_stats as st
from wikidata.push import core
from wikidata.push.groups import Group
sys.path.insert(0,str(HERE/'fragments'))
import card_copy
labels={'Q42':'A Name','Q5':'a person','P31':'instance of','Q11573':'metre','Q13442814':'scholarly article','Q180445':'a journal','Q1895685':'Paper A','Q30249683':'Paper B'}
unit='http://www.wikidata.org/entity/Q11573'
def synthetic():
    for num in (42,5,11573,180445,13442814,1895685,30249683,2,11,31):
        is_sch=num in (1895685,30249683)
        if legacy and is_sch:continue
        r=item(num,is_sch)
        if num==31:r.update(id='P31',type='property',ns=120,title='Property:P31',datatype='wikibase-item')
        q=r['id']
        r['labels']={k:dict(language=k,value=labels.get(q,q)+('' if k=='en' else ' '+k)) for k in ('en','fr','de','mul','no','pt-br') if not (num==2 and k=='en')}
        r['aliases']['mul']=[dict(language='mul',value='one'),dict(language='mul',value='two')]
        r['descriptions']['fr']=dict(language='fr',value='démo')
        r['sitelinks']={k:dict(site=k,title=q,badges=['Q1'] if k=='frwiki' else []) for k in ('enwiki','frwiki','dewiki')}
        if num in (42,1895685):
            def sn(p,v,typ,dt):
                return dict(snaktype='value',property=p,datavalue=dict(value=v,type=typ),datatype=dt)
            def stt(s,num):return dict(mainsnak=s,type='statement',id=q+'$'+str(num),rank='normal')
            def qref(p,n):
                s=snak(n)
                s['property']=p
                return s
            dt=lambda t:sn('P585',dict(time=f'+{t}-01-01T00:00:00Z',precision=9,timezone=0,before=0,after=0,calendarmodel='http://www.wikidata.org/entity/Q1985727'),'time','time')
            r['claims']['P31'][0].update(qualifiers={'P585':[dt(2000),dt(2001)]},references=[{'hash':'ref','snaks':{'P9':[qref('P9',180445)]},'snaks-order':['P9']}])
            r['claims']['P31'][0]['qualifiers-order']=['P585']
            r['claims']['P2048']=[stt(sn('P2048',dict(amount='+1.96',unit=unit),'quantity','quantity'),1)]
            r['claims']['P9']=[stt(qref('P9',11573),2)]
            r['claims']['P99']=[stt(sn('P99',{'entity-type':'property','numeric-id':31,'id':'P31'},'wikibase-entityid','wikibase-property'),3)]
            if not legacy:
                r['claims']['P450']=[stt(dict(snaktype='novalue',property='P450'),4)]
                r['claims']['P700']=[stt(dict(snaktype='somevalue',property='P700',datatype='time'),5)]
                r['claims']['P17']=[stt(sn('P17',dict(text='ça',language='fr'),'monolingualtext','monolingualtext'),6)]
                r['claims']['P625']=[stt(sn('P625',dict(latitude=50,longitude=-1,precision=1,globe='http://www.wikidata.org/entity/Q2'),'globecoordinate','globe-coordinate'),7)]
                r['claims']['P20']=[stt(qref('P20',2),8)]
            else:
                del r['claims']['P31'][0]['references']
        yield r

def historic():
    def prep(s):
        p=s['property']
        val=s.get('datavalue',{}).get('value',{})
        v=dict(val) if isinstance(val,dict) else val
        if isinstance(v,dict):
            v.pop('entity-type',None)
            v.pop('numeric-id',None)
            if 'id' in v:v['labels']={'en':labels.get(v['id'],v['id']),'mul':v['id']}
            if 'unit' in v:v['unit-labels']={'en':'metre'}
        return {'property':p,'property-labels':{'en':labels.get(p,p)},'datatype':s.get('datatype'),'datavalue':v}
    rows=[]
    for r in synthetic():
        def statement(x):
            s=dict(rank=x['rank'],mainsnak=prep(x['mainsnak']))
            if 'qualifiers' in x:s['qualifiers']={p:list(map(prep,vs)) for p,vs in x['qualifiers'].items()}
            return s
        row={'id':r['id']}
        for k in ('labels','descriptions'):row[k]={a:b['value'] for a,b in r[k].items()}
        row['aliases']={a:[b['value'] for b in l] for a,l in r['aliases'].items()}
        row['sitelinks']={a:{k:v for k,v in b.items() if k!='badges'} for a,b in r['sitelinks'].items()}
        row['claims']={p:list(map(statement,xs)) for p,xs in r['claims'].items()}
        rows.append({k:json.dumps(v) if k!='id' else v for k,v in row.items()})
    p=c.ROOT_DATA_DIR/'huggingface_hub'/c.REPO_ID/'data/chunk_0.parquet'
    p.parent.mkdir(parents=True,exist_ok=True)
    pl.DataFrame(rows).write_parquet(p)
    state.update_state(p,state.Step.PULL,c.STATE_DIR)

def save(table,key,frame):
    sort='ref' if table=='claims_labels' else 'id'
    path=WORK/mode/str(table)/key/'part-0-of-1.parquet'
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.sort(sort,maintain_order=True).write_parquet(path)

def make():
    if legacy:
        historic()
    else:
        if not sch:
            d=dump.dump_path(c.RELEASE)
            d.parent.mkdir(parents=True)
            d.write_bytes(bz2.compress(b'[\n'+b',\n'.join(map(line,synthetic()))+b'\n]\n'))
            dump.split(workers=1)
        m=dump.split_manifest().to_dicts()
        assert len(m)==1
        main._init_new(m,c.STATE_DIR)
        dump.check_chunk(0,c.STATE_DIR)
    def run():
        main.process_and_partition(0,c.ROOT_DATA_DIR,c.OUTPUT_DIR,c.REPO_ID,c.STATE_DIR)
    if legacy:
        try: run()
        except AttributeError as error:
            assert 'LargeListArray' in str(error) and 'field' in str(error)
            print('observed older builder fault:',str(error),file=sys.stderr)
        else: raise AssertionError("inspect the older path again")
        # Reader test only. No coordinate values in the synthetic older input.
        # Continue offline with the legacy schema as it reaches this call.
        import importlib
        process=importlib.import_module('wikidata.process')
        with patch.object(process,'canonical_coordinates',side_effect=lambda x:x):
            import pyarrow as pa
            from wikidata import claims_refs
            try:run()
            except pa.ArrowNotImplementedError as e: assert 'struct_field' in str(e)
            else:raise AssertionError('inspect the refs helper again')
            print('second older builder fault: expected reference.snaks',file=sys.stderr)
            with patch.object(claims_refs,'write_refs',return_value=None):run()
    else:run()
    core.merge_group(Group(0,0,0),c.AUDIT_DIR,c.STAGING_DIR)
    for p in sorted(c.STAGING_DIR.glob('*/*/*.parquet')):
        save(p.parent.parent.name,p.parent.name,pl.read_parquet(p))
    print('created',mode)

def lookup():
    if legacy:return
    claims=WORK/mode/'claims/all/part-0-of-1.parquet'
    refs=cl.file_refs(claims)
    path=WORK/mode/'refs.parquet'
    refs.write_parquet(path)
    for k in ('en','fr','de','mul','no','pt-br'):
        joined=cl._language_rows(path,[WORK/md/'labels'/k for md in ('dump','scholar')])
        save('claims_labels',k,joined.unique(maintain_order=True))
    assert pl.read_parquet(WORK/mode/'claims_labels/en/*.parquet').filter(pl.col('ref')==unit)['label'].to_list()==['metre']

def check(condition,reason):
    if not condition:raise AssertionError(reason)
def reject(fn,exc,value):
    try:fn()
    except exc as e: check(value in str(e),str(e))
    else:raise AssertionError(value)

def get_stats():
    meta={}
    for t in c.Table:
        by_key={}
        for k in (WORK/mode/t).glob('*/'):
            if not k.is_dir():continue
            files=list(k.glob('*.parquet'))
            if files:by_key[k.name]=dict(files=len(files),bytes=sum(p.stat().st_size for p in files),rows=sum(pq.read_metadata(p).num_rows for p in files))
        assert by_key,t
        meta[str(t)]=by_key
    c.DATASET_CARDS_METADATA.parent.mkdir(parents=True,exist_ok=True)
    c.DATASET_CARDS_METADATA.write_text(json.dumps(meta))
    st.update_stats(hub_dir=WORK/mode)
    stats=st.read_stats()
    for t,field in st.STATS_COLUMN.items():
        for prefix in st.PREFIXES:
            by={k:{r[field] for p in (WORK/mode/t/k).glob('*.parquet') for r in pq.read_table(p).to_pylist() if r[field].startswith(prefix)} for k in meta[t]}
            en,mul=by['en'],by.get('mul',set())
            assert stats[t]['coverage'][prefix]==dict(any=len(set.union(*by.values())),en=len(en),mul=len(mul),mul_no_en=len(mul-en))
    return meta,stats

def mutations(meta,stats):
    t=c.Table.LABEL
    change=json.loads(json.dumps(meta))
    change[t]['en']['bytes']+=1
    reject(lambda:cards.render_card(t,change,stats),ValueError,'current metadata')
    reject(lambda:st._check_copy(t,st._local_keys(WORK/mode/t),change[t]),RuntimeError,'local copy differs')
    reject(lambda:cards._check_examples(t,'wikidata-labels/zzzz/*.parquet',meta),ValueError,'not a subset')
    cards._check_examples(t,'wikidata-labels@20990101/zzzz/*.parquet',meta)
    cards._check_examples(t,'wikidata-absent/zzzz/*.parquet',meta)
    reject(lambda:cards._check_examples(t,'load_dataset("permutans/wikidata-labels", "zzzz")',meta),ValueError,'not a subset')
    for template,sub in [('{{configs}}{{extra}}','unknown placeholders'),('{{configs}}{{configs}}','template needs one')]:
        with patch.object(Path,'read_text',return_value=template):
            reject(lambda:cards.render_card(t,{},{}),ValueError,sub)
    # Missing placeholders with known names are tolerated before metadata exists.
    with patch.object(Path,'read_text',return_value='{{configs}}{{sample}}'):
        assert '{{' not in cards.render_card(c.Table.CLAIMS,{},{})
        reject(lambda:cards.render_card(c.Table.CLAIMS,meta,stats),ValueError,'nothing to fill')
    assert cards._default_config(t,['fr'])=='all'
    assert cards._default_config(t,['en','fr'])=='en'
    assert cards._default_config(c.Table.LINKS,['enwiki'])=='enwiki'
    suspect=json.loads(json.dumps(stats))
    suspect[t]['sample'][0]['value']='changed'
    assert st.current(t,meta,suspect)
    assert 'changed' in cards.render_card(t,meta,suspect)
    if not legacy:
        for branches,expected in [([],None),([NS(name='build-20990101')],'build-20990101')]:
            api=NS(list_repo_refs=lambda *a,**kw:NS(branches=branches))
            assert cards._card_revision('dummy',api)==expected
    print('stale aggregates and bad bare subset rejected. Changed sample, unknown repo and pinned bad path pass renderer guards')

def render():
    lookup()
    meta,stats=get_stats()
    d=HERE/'drafts/docs/dataset_cards'
    orig=cards.CARD_TEMPLATES_DIR
    if legacy:
        hist=json.loads((ROOT/'docs/dataset_cards_metadata.json').read_text())
        hstats=json.loads((ROOT/'docs/dataset_cards_stats.json').read_text())
        print('tracked figures',sum(k['bytes'] for table in hist.values() for k in table.values()),'bytes',sum(len(t['sample']) for t in hstats.values()),'sample rows')
        for t in c.Table:
            saved=(orig/'rendered'/f'{t}.md').read_text()
            regenerated=cards.render_card(t,hist,hstats)
            assert regenerated==saved,t
            print('base generated',t,'identical' if regenerated==saved else f'drift: {sum(1 for _ in difflib.unified_diff(saved.splitlines(),regenerated.splitlines()))} diff lines')
    cards.CARD_TEMPLATES_DIR=d if legacy else d/mode
    cards.COVERAGE_TEXT, cards.MUL_TEXT, cards.NO_MUL_TEXT=card_copy.COVERAGE_TEXT,card_copy.MUL_TEXT,card_copy.NO_MUL_TEXT
    mutations(meta,stats)
    for t in c.Table:
        empty=cards.render_card(t,{},{})
        assert 'config_name: "all"' in empty and empty.count('config_name:')==1 and '{{' not in empty
        text=cards.render_card(t,meta,stats)
        assert len(cards.EXAMPLE_CONFIG.findall(text))==1,(t,cards.EXAMPLE_CONFIG.findall(text))
        assert '{{' not in text and text.count('default: true')==1
        # The example path scanner will also check revision-qualified patterns in readers.py.
        (WORK/mode/t/'README.md').write_text(text)
        if legacy:
            proposed=cards.render_card(t,hist,hstats)
            dest=d/'rendered'/f'{t}.md'
            if '--stage-historical' in sys.argv:
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(proposed)
            assert dest.read_text()==proposed
    claims=pq.read_table(WORK/mode/'claims/all/part-0-of-1.parquet')
    ident='Q1895685' if sch else 'Q42'
    xs=[r for r in claims.to_pylist() if r['id']==ident]
    assert len(xs[0]['qualifiers'])==1 and len(xs[0]['qualifiers'][0]['value'])==2
    if not legacy:
        assert [r['datatype'] for r in xs if r['property']=='P450']==[None]
        loc=next(r for r in xs if r['property']=='P625')['datavalue']
        assert loc['latitude']=={'latitude__integer':None,'latitude__number':50.0}
    print(mode,len(meta),'cards, blank and populated,',len(stats),'sample specs, coverage agrees with Python sets')
    print('claim columns',','.join(claims.column_names),'example statements',len(xs))

if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    with contextlib.chdir(WORK):
        if action=='make':
            with contextlib.redirect_stdout(io.StringIO()):make()
            print(mode,'processed and merged' if not legacy else 'failed at canonical_coordinates, separate simulated reader fixture only',len(list((WORK/mode).glob('*/*/*.parquet'))),'key files')
        else:render()
