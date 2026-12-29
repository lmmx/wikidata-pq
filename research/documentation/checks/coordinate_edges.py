"""The range check is about converting an integer child. Inspect actual output files."""
import collections, contextlib, itertools, json, os, sys, tempfile
from pathlib import Path
for k in list(os.environ):
    if k.startswith("WIKIDATA_"):del os.environ[k]
os.environ.update(HF_HUB_OFFLINE="1",WIKIDATA_RELEASE="20261012")
import polars as pl
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import test_claims_numeric as wit
from test_claims_from_line import line
from dumpslice import _statement
from wikidata import claims_build as b
from wikidata.claims_numeric import NotExact

def load(path,place):
    def groups(values):
        for group in values or []:
            yield from group["value"] or []
    cells=[]
    for row in pq.ParquetFile(path).read().to_pylist():
        if place=="mainsnak":
            snaks=[row]
        elif place=="qualifier":
            snaks=groups(row.get("qualifiers"))
        else:
            snaks=[s for r in row.get("references") or [] for s in groups(r["snaks"])]
        for s in snaks:
            if s["datavalue_type"]=="globecoordinate":
                cells.append(s["datavalue"])
    assert len(cells)==1
    return cells[0]


def write(method,field,place,v):
    # Every case includes a time with integer precision at the same place.
    text=wit.at(place,wit.coord(*[v if g==field else 1.5 for g in wit.FIELDS]))
    part=pl.DataFrame({"id":["Q1"],"claims":[text.decode()]})
    source=Path("in.parquet")
    part.write_parquet(source)
    ids=part["id"]
    path=Path("out.parquet")
    if method=="line":
        nested={k:list(map(_statement,l)) for k,l in json.loads(text).items()}
        result=b.reshape_built([line(json.dumps(nested,separators=(",",":")))])
        assert result is not None
        _,built=result
        assert built.claims["main"] is not None
        b.write_built(ids,built.claims["main"],path)
    elif method=="text":
        reason=b.write_claims(ids,b.text_of(part),None,path)
        assert reason is None,reason
    else:
        path=wit.direct(source,Path("result"),1,avro=method=="strict")
    cell=load(path,place)[field]
    assert cell[field+"__integer"] is None
    assert cell[field+"__number"]==float(v)
    return "equal" if cell[field+"__number"]==v else "rounded"


def main():
    keys=collections.Counter()
    edge=2**53
    for field,place,offset,sgn,method in itertools.product(
            wit.FIELDS,["mainsnak","qualifier","reference"],[0,1,2],[-1,1],["line","text","strict","inferred"]):
        v=sgn*(edge+offset)
        with tempfile.TemporaryDirectory() as td,contextlib.chdir(td):
            try:outcome=write(method,field,place,v)
            except NotExact:outcome="halt"
        expected=("halt" if offset and (field=="precision" or method=="inferred")
                  else "rounded" if offset==1 else "equal")
        assert outcome==expected,(field,place,v,method,outcome,expected)
        keys[field,offset,method,outcome]+=1
    assert len(keys)==36 and set(keys.values())=={6}
    print(sum(keys.values()),"file paths; outcomes agree across two signs and all three positions")
    print("field, magnitude above 2^53 | line text strict inferred")
    for field,offset in itertools.product(wit.FIELDS,[0,1,2]):
        print(field,offset,"|",*(v for f,o,m,v in keys if f==field and o==offset))


if __name__=="__main__":
    main()
