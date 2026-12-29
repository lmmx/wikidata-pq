"""Artificial rows. Same total and 2+3 nonempty parts as the documented quick example.
This does not use the CI corpus and must not be used to estimate release speed.
"""
from pathlib import Path
import base64, random, sys
from seed import item, snak, line
from release import dump
rng=random.Random(523)
dest=Path(sys.argv[1]).resolve()
dest.mkdir()
i=0
for path,n in [('c0',10000),('r50',6600),('s30',8300),('s90',8320)]:
    rows=[]
    for j in range(n):
        i+=1
        sch=path.startswith("s")
        q=13442814 if i==16601 else i
        e=item(q,sch)
        if i==1:
            e.update(id='P31',type='property',ns=120,datatype='wikibase-item',title='Property:P31')
        # Two 500-subject parts together exceed 0.0007 GiB for test_schema_evolution.
        if (path=='r50' and j<4000) or (path=='s30' and j<2000):
            e['descriptions']['en']['value']=base64.b64encode(rng.randbytes(850)).decode()
        sn=snak(5)
        sn['hash']=rng.randbytes(20).hex()
        e['claims']['P31'][0]['references']=[{'hash':rng.randbytes(20).hex(),
                     'snaks':{'P31':[sn]},'snaks-order':['P31']}]
        rows.append(line(e))
    frame,*_=dump.reshape(rows)
    frame.write_parquet(dest/(path+'.parquet'))
    print(path,len(frame))
