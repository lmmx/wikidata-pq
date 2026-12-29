"""A class is counted per regex match. No requests, even for the class names."""
import contextlib, io, os, sys, tempfile, multiprocessing as mp, urllib.request
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"]="1"
import polars as pl
from wikidata import dump
from seed import item, line, snak
S=Path(__file__).resolve().parents[3]/"scripts"
sys.path.insert(0,str(S))
import p31_survey as survey


def main():
    p=Path("data/chunk_0.parquet")
    p.parent.mkdir()
    a,b,c,d,e,f=[item(n,True) for n in range(1,7)]
    a["claims"]["P31"]*=100
    c["claims"]={}
    m=d["claims"]["P31"][0]["mainsnak"]
    m["datavalue"]["value"]=dict(reversed(m["datavalue"]["value"].items()))
    e=item(5)
    e["claims"]["P31"][0]["rank"]="deprecated"
    e["claims"]["P31"][0]["qualifiers"]={"P31":[snak(13442814)]}
    frame,*_=dump.reshape([line(x) for x in [a,b,c,d,e,f]])
    frame=frame.select("id","claims")
    # Include a P-number to distinguish maximum shared Q number from the test applied by num.
    pl.concat([frame,pl.DataFrame({"id":["P7"],"claims":["{}"]})]).write_parquet(p)
    cs=survey.chunk_p31(p)["p31"].to_list()
    assert cs==[["Q13442814"]*100,["Q13442814"],[],[],["Q5"],["Q13442814"],[]]
    print("matches (repeated, once, absent, reordered, deprecated + qualifier, once, non-Q)",
          list(map(len,cs)),cs[4])
    missing=Path("missing.parquet")
    pl.DataFrame({"id":["Q1","Q3","Q4","Q6","P7"]}).write_parquet(missing)
    def args(out):
        return ["survey","--data","data","--out",out,"--missing",str(missing),"--workers","1"]
    captured=[]
    def capture(df,cache):
        captured.append(df)
        return df
    def invoke(out):
        captured.clear()
        with patch.object(survey,"labelled",capture),patch.object(sys,"argv",args(out)),\
             contextlib.redirect_stdout(io.StringIO()) as log,contextlib.redirect_stderr(io.StringIO()):
            survey.main()
        return log.getvalue()
    report=invoke("case.parquet")
    z=pl.read_parquet("case.parquet")
    assert z.filter("new")["id"].sort().to_list()==["P7","Q6"]
    assert "last id in the copy Q5" in report
    assert "old missing entities with no P31: 2" in report
    assert "old missing entities covered by those classes: 1 of 3" in report
    got=captured[1].select("p31","entities","missing","share").rows()
    assert got==[("Q13442814",101,100,100/101)]
    print("cut Q5, new P7 and Q6; selected class",got,"from two old subjects, one missing")
    print("covered missing rows 1/3; missing with empty match list 2")
    # The 100 cutoff is applied to missing matches rather than all occurrences.
    a["claims"]["P31"].pop()
    new,*_=dump.reshape([line(x) for x in [a,b,c,d,e,f]])
    new.select("id","claims").write_parquet(p)
    assert invoke("case.parquet").count("1 of 3")==1 and captured[1].height==1
    assert "0 of 3" in invoke("fresh.parquet") and captured[1].height==0
    print("after change: stale output still counts 100 missing; fresh 99/100 meets 99% but fails count")
    # Probe actual labelling against a fake response. Verify even a missing
    # English name is cached, and distinguish the single and list fallbacks.
    lookup=[]
    def fake(ids):
        lookup.append(ids)
        return pl.DataFrame({"p31":ids,"label":[None if q=="Q5" else "demo" for q in ids]})
    with patch.object(survey,"fetch_labels",fake):
        dest=Path("terms.parquet")
        a=survey.labelled(pl.DataFrame({"p31":["Q5","Q6"]}),dest)
        b=survey.labelled(pl.DataFrame({"p31":[["Q5","Q6"]]}),dest)
    assert lookup==[["Q5","Q6"]] and a["label"].to_list()==[None,"demo"] and b["label"][0]=="Q5, demo"
    print("missing label cached as null; list view uses id fallback")
    new.drop("claims").write_parquet("built.parquet")
    try:
        survey.chunk_p31(Path("built.parquet"))
    except pl.exceptions.ColumnNotFoundError:
        print("file without raw claims is rejected")
    else:
        raise AssertionError()


if __name__=="__main__":
    mp.set_start_method("spawn")
    with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp),\
         patch.object(urllib.request,"urlopen",side_effect=AssertionError("no network")):
        main()
