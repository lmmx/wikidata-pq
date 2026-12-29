"""Generate small, artificial source chunks for the repository's offline tests."""
from release import dump,item,line
from pathlib import Path
import sys

def make(n):
    x=item(n,n%3==0)
    keys=['en','de','fr','it','ru','es','pt','ja'][:4+n%5]
    for name in ('labels','descriptions','aliases'):
        x[name]={k:dict(language=k,value=f'{name} {n} {k}') for k in keys}
    x['aliases']={k:[v] for k,v in x['aliases'].items()}
    x['sitelinks']={k+'wiki':dict(site=k+'wiki',title=f'Page {n}',badges=[]) for k in keys}
    return line(x)

if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=False)
    for i in range(2):
        frame,*_=dump.reshape([make(1+3000*i+j) for j in range(3000)])
        frame.write_parquet(dest/f'chunk_{i}.parquet')
