"""Keep all keys from the synthetic group test. Compare decoded rows before
holding the x3 benchmark target fixed in a private diagnostic copy."""
import tempfile, os, subprocess, sys, hashlib, shutil
from pathlib import Path
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
def capture(path):
    files=sorted(path.rglob('*.parquet'),key=lambda p:(p.parent,int(p.stem.split('-')[1])))
    rows=defaultdict(list)
    hashes={}
    for f in files:
        hashes[f.relative_to(path)]=hashlib.sha256(f.read_bytes()).digest()
        rows[f.parent.relative_to(path)].append(pq.ParquetFile(f).read())
    return hashes,{k:pa.concat_tables(v) for k,v in rows.items()}

def verify(inputs):
    with tempfile.TemporaryDirectory() as tmp:
        scratch=Path(tmp)
        # Never edit a checkout or share its card data.
        copy=scratch/'diagnostic'
        shutil.copytree(ROOT/'bench',copy,ignore=shutil.ignore_patterns('results','__pycache__','.venv'))
        tool=copy/'pipeline.py'
        orig=tool.read_text()
        selector='        os.environ["WIKIDATA_COMPACT_FILE_BYTES"] = str(target)'
        assert orig.count(selector)==1
        ref=None
        n=0
        for mode in ('as shipped','target of the 1-chunk group everywhere'):
            for size in (1,2,5):
                if n==3 and size==1:continue
                folder=scratch/f'{mode.split()[0]}-{size}'
                folder.mkdir()
                out=folder/'result.json'
                log=folder/'log'
                source=ROOT/'bench'/'pipeline.py' if mode=='as shipped' else tool
                args=[sys.executable,str(source),str(ROOT/'src'),str(out),'8','2',str(size),'4',*inputs]
                with log.open('w') as f:
                    r=subprocess.run(args,env=dict(os.environ,KEEP='1',WIKIDATA_RELEASE='20261012',
                                      WIKIDATA_CARD_FIGURES_DIR=str(folder/'figures')),
                                     cwd=folder,stdout=f,stderr=subprocess.STDOUT)
                assert not r.returncode,log.read_text()[-1500:]
                keep=out.with_suffix('.keep')
                groups=list((keep/'staging').glob('*/claims/all/*.parquet'))
                assert groups
                sys.path.insert(0,str(ROOT/'bench'))
                from release import RELEASE_COMPACT_FILE_BYTES, RELEASE_CLAIMS_FILES, RELEASE_CLAIMS_BYTES
                estimate=int(sum(f.stat().st_size for f in groups)/len(groups)*
                             RELEASE_COMPACT_FILE_BYTES*RELEASE_CLAIMS_FILES/RELEASE_CLAIMS_BYTES)
                legs=[capture(keep/k) for k in ('final','final_x3')]
                if ref is None:
                    ref=legs
                    first=estimate
                    tool.write_text(orig.replace(selector,'        target = '+str(first)+'\n'+selector))
                for j,((files,rows),(before,base)) in enumerate(zip(legs,ref)):
                    assert rows.keys()==base.keys()
                    for k,t in rows.items():
                        assert base[k].equals(t),(size,j,k,len(t))
                    same=files==before
                    assert same==(size==1 or j==0 or mode!='as shipped')
                print(mode,'group',size,'natural target',estimate,'applied',estimate if mode=='as shipped' else first,
                      'file counts',len(legs[0][0]),len(legs[1][0]),'all rows and order equal, x3 files identical',same)
                n+=1
            if mode=='as shipped':
                # only groups 2 and 5 need rerunning
                n=3
        assert n==5

if __name__=='__main__':
    verify([str(Path(p).resolve()) for p in sys.argv[1:]])
