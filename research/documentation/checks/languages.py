"""Read-only archaeology. Run in turn with the January, September and review Polars locks."""
from collections import Counter
import contextlib, io, itertools, os, runpy, subprocess, sys, tempfile
from pathlib import Path

import polars as pl

ROOT=Path(__file__).resolve().parents[3]
S=ROOT/"scripts"
BLOG=S/"blog/avoiding-cartesian-blog"
FILE="chunk_0-00400-of-00546.parquet"
DEST=Path("results/claims")/FILE
OLD="ca007052687855cb9aa808887423c03368e0fba0"
FIX="6b990151957e9728e51f869314ca9bf5c23cd69d"
RULE="d298a7a1b2cd30db2e80611b002ba845ea0de90d"
AFTER="1f7aeac87d66dd459a78801e8fc36f50aaa78430"


def program(rev):
    f="src/wikidata/partitioning/claims.py"
    text=subprocess.check_output(["git","show",rev+":"+f],cwd=ROOT,text=True)
    assert [l for l in text.splitlines() if l.startswith(("import ","from "))]==["import polars as pl"]
    ns={}
    exec(compile(text,rev+":"+f,"exec"),ns)
    return ns


def run(p):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result=runpy.run_path(str(p))
    return result,out.getvalue()


def labels(fields):
    if fields is None:return None
    return [dict(key=k,value=v) for k,v in fields]


P=[("en","instance of"),("de","ist ein(e)"),("fr","nature de l’élément")]
V=[("fr","être humain"),("en","human"),("es","ser humano")]


def snak(i,props=P,vals=V,datatype="wikibase-item",**more):
    value={"id":"Q5","labels":labels(vals),"unit-labels":None,"unit":None,"language":None,
           "amount":None,"datavalue__string":None}
    value.update(more)
    return {"property":"P31","property-labels":labels(props),
            "datatype":datatype,"datavalue":value,"marker":i}


def nested(row, clean=False):
    m=dict(row)
    m["datavalue"]=v=dict(row["datavalue"])
    if clean:
        m.pop("property-labels")
        v.pop("labels")
        v.pop("unit-labels")
    return [{"key":m["property"],"value":[dict(mainsnak=m,rank="normal")]}]


def check_views():
    single=snak(0)
    second=snak(1,vals=[("en","second")],datatype="wikibase-property",id="P4")
    qty=lambda i,units: snak(i,vals=None,datatype="quantity",id=None,unit="1" if not units else "Q2",
                              amount="+1",**{"unit-labels":labels(units)})
    mono=lambda i,lang: snak(i,vals=None,datatype="monolingualtext",id=None,language=lang)
    scal=snak(7,vals=None,datatype="external-id",id=None,datavalue__string="ID")
    items=[single,second,qty(2,None),qty(3,[]),qty(4,[("de","Stück")]),mono(5,"fr"),mono(6,"it"),scal]
    DEST.parent.mkdir(parents=True)
    frame=pl.DataFrame({"claims":[nested(m) for m in items]},infer_schema_length=None,strict=False)
    frame.write_parquet(DEST)
    for shape in ["labels","descriptions","aliases","links"]:
        folder=Path("results")/shape
        folder.mkdir()
        k="sitelinks" if shape=="links" else shape
        d=dict(language="en",value="one") if k!="sitelinks" else dict(site="enwiki",title="One")
        pl.DataFrame({"id":["Q1"],k:[[dict(key="en",value=[d] if k=="aliases" else d)]]}).write_parquet(folder/FILE)
    _,report=run(S/"check_transforms.py")
    assert report.count(" OK")==4
    scripts=sorted(S.glob("debug_claims*.py"))
    assert len(scripts)==5
    results={s.stem:run(s)[0] for s in scripts}
    assert results["debug_claims2"]["step4"].collect().height==6
    assert results["debug_claims3"]["base"].height==8
    assert (S/"debug_claims5.py").read_bytes()==(BLOG/"compare_perf.py").read_bytes()
    # Direct invocation of 4 with no scripts directory on sys.path cannot import the module.
    assert "debug_claims5" not in sys.modules
    try:
        run(BLOG/"4_view_final_shape.py")
    except ModuleNotFoundError as exc:
        assert exc.name=="debug_claims5"
    else:
        raise AssertionError("unexpected resolution of debug_claims5")
    sys.path.insert(0,str(S))
    tests=[run(f)[0] for f in sorted(BLOG.glob("[01234]*.py"))]
    sys.path.pop(0)
    assert tests[0]["base"].height==1 and tests[1]["cartesian"].height==9
    assert tests[2]["df"].row(0)==("P31",["fr","en","es"])
    assert tests[3]["efficient_stage"]["language"].to_list()==["en","fr"]
    assert tests[4]["r1"].equals(tests[4]["r2"])
    print("four nested tables, five debug scripts and views 0–4 pass with scripts on path")
    print("4 alone import missing; 1 and 3",tests[1]["cartesian"].height,
          tests[3]["efficient_stage"].height,"4",tests[4]["r1"].rows())
    cmp,_=run(BLOG/"compare_perf.py")
    db,_=run(BLOG/"debug_claims_map_elems.py")
    assert cmp["base"].height==8 and cmp["wb_count"]==2 and db["count"]==2
    assert "id" not in cmp["base"].columns
    print("n=500 comparison actually sees",cmp["base"].height,"rows;",cmp["wb_count"],"eligible")
    prev=program(OLD)
    fix=program(FIX)
    for name,mod in [("debug_claims4",results["debug_claims4"]),("January",prev),("repair",fix)]:
        base=cmp["base"].lazy()
        counts=[]
        for func in ["wikibase","quantity","monolingualtext","scalar"]:
            out=mod["transform_"+func](base).collect()
            counts.extend(out["marker"].to_list())
        expected=[2,1,int(name=="repair")*3,3,1,1,0,3]
        assert [counts.count(i) for i in range(8)]==expected
        print(name,expected)
        if name!="debug_claims4":
            assert sorted(mod["prepare_claims"](frame.lazy()).collect()["marker"].to_list())==sorted(counts)
    return cmp,db,prev

def compare(cmp,db,prev):
    # Count by source row as well as label pair. Keeping just a total can
    # hide a pair attached to a different statement with the same property.
    fields=["marker","language","property_label","datavalue_label"]
    sequences=[list(seq) for n in range(4) for seq in itertools.product(["en","de","fr"],repeat=n)]+[None]
    data=[]
    expanded=[]
    first=[]
    for i,(a,b) in enumerate(itertools.product(sequences,repeat=2)):
        props=[(k,f"{k}.p{j}") for j,k in enumerate(a or [])]
        vals=[(k,f"{k}.v{j}") for j,k in enumerate(b or [])]
        data.append(snak(i,props if a is not None else None,vals if b is not None else None))
        for lang,t in props:
            hits=[(i,lang,t,u) for k,u in vals if k==lang]
            expanded.extend(hits)
            first.extend(hits[:1])
    inp=pl.DataFrame(data,strict=False,infer_schema_length=None)
    cartes=cmp["transform_cartesian"](inp)
    efficient=cmp["transform_efficient"](inp)
    native=db["transform_join_lookup"](inp.lazy()).collect()
    via_python=db["transform_map_elements"](inp.lazy()).collect()
    old=prev["transform_wikibase"](inp.lazy()).collect()
    for r in [cartes,native,old]:
        assert Counter(r.select(fields).rows())==Counter(expanded)
    for r in [efficient,via_python]:
        assert Counter(r.select(fields).rows())==Counter(first)
    assert len(first)<len(expanded)
    xtra=Counter(row[0] for row in expanded)
    xtra.subtract(row[0] for row in first)
    mismatch=0
    for i,(a,b) in enumerate(itertools.product(sequences,repeat=2)):
        differs=any((b or []).count(k)>1 for k in a or [])
        if differs:mismatch+=1
        assert (xtra[i]>0)==differs
    print("sequences 0..3 or absent",len(data),"cartesian, join, January",len(expanded),
          "Python",len(first),"disagreements",mismatch)
    # Reorder equal sort keys, and change only row eleven.
    z=pl.DataFrame([snak(i,[("en","of")],[("en",str(100+i))]) for i in range(11)],strict=False)
    report=db["transform_join_lookup"](z.lazy()).collect().sort("marker")
    cols=["property","language","property_label","datavalue_label"]
    sample=lambda d: d.sort(cols[:2]).select(cols).head(10)
    changed=report.with_columns(pl.when(pl.col("marker")==10).then(pl.lit("other"))
                                .otherwise("datavalue_label").alias("datavalue_label"))
    assert sample(report).equals(sample(changed)) and not report.equals(changed)
    assert Counter(report.select(fields).rows())==Counter(report.reverse().select(fields).rows())
    print("changed row 11 escapes ten-row sample; bag equality survives permutations")
    dup=pl.DataFrame([snak(0,[("en","of")],[("en","one"),("en","two")])])
    assert cmp["transform_cartesian"](dup).height==2
    assert cmp["transform_efficient"](dup)["datavalue_label"].to_list()==["one"]
    print("duplicate value key: both, vs first only")

def transition():
    rows=[snak(0),snak(1,props=None),snak(2,None,None,"monolingualtext",language="ja",id=None)]
    rows[1]["property"]="P2"
    rows[2]["property"]="P3"
    # Give the otherwise-null unit a String type for the historical join.
    schema_row=snak(-1,None,None,"quantity",id=None,unit="1")
    frame=pl.DataFrame({"id":["Q1","Q2","Q2","Q3"],
                        "claims":[nested(r,clean=True) for r in rows+[schema_row]]},
                       infer_schema_length=None,strict=False).head(3)
    lookup=pl.DataFrame([dict(field=f,ref=ref,language=l,label=t)
                         for f,ref,kv in [("property-labels","P31",P),("labels","Q5",V)]
                         for l,t in kv])
    subjects=pl.DataFrame({"id":["Q1","Q2"],"labels":[labels([("it","uno")]),None]})
    sep=program(RULE)["prepare_claims"](frame.lazy(),lookup.lazy(),subjects.lazy()).collect()
    assert sorted(sep.select("marker","language").rows())==[(0,"de"),(0,"en"),(0,"fr"),(0,"it"),(2,"ja")]
    assert sep.filter(pl.col("marker")==0)["datavalue_label"].null_count()==2
    after=program(AFTER)["claims_base"](frame.lazy()).collect()
    assert after["id"].to_list()==["Q1","Q2","Q2"] and "language" not in after.columns
    print("rule E by source row",sorted(sep.select("marker","language").rows()),
          "unsplit",after.select("id","property").rows())
    if pl.__version__.startswith("2."):
        from wikidata.partitioning.claims import statements
        out=pl.from_arrow(statements(frame.to_arrow()))
        assert out.equals(after) and "language" not in out.columns
        print("shipped statement layout agrees on all 3 rows of this synthetic shared schema")


if __name__=="__main__":
    print("Polars",pl.__version__)
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp):
        compare(*check_views())
        if pl.__version__!="1.34.0":
            transition()
