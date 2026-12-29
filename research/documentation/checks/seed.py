"""Small synthetic entities for the offline checks."""
import json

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
