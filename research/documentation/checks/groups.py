"""Two nonempty sets. Give the restart tests multiple groups and cross-set names."""
import sys, random, base64
from pathlib import Path
from release import dump,item,line
def make(d):
    rng=random.Random(74)
    rows=[]
    for i in range(1,12001):
        e=item(i if i!=2 else 13442814,i%2==0)
        e['descriptions']['en']['value']=base64.b64encode(rng.randbytes(1024 if i%2==0 else 680)).decode()
        if i==1:e.update(id='P31',type='property',ns=120,datatype='wikibase-item',title='Property:P31')
        rows.append(line(e))
        if i%3000==0:
            a,*_=dump.reshape(rows)
            a.write_parquet(d/f'part{i//3000}.parquet')
            rows=[]
if __name__=='__main__':
    d=Path(sys.argv[1])
    d.mkdir()
    make(d)
