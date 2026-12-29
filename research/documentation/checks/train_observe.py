"""Count generator calls made by the locked trainer in the artificial run."""
import collections,json,sys,runpy
from pathlib import Path
import torch

original=torch.multinomial
counts=collections.Counter()
def observe(*args,**kwargs):
    who=sys._getframe(1)
    if who.f_code.co_name=='draws':
        source='training' if who.f_locals['rows'] is None else 'held'
        assert kwargs['replacement']
        counts[source]+=1
    return original(*args,**kwargs)
torch.multinomial=observe
sys.argv=sys.argv[1:]
sys.path.insert(0,str(Path(sys.argv[0]).resolve().parent))
runpy.run_path(sys.argv[0],run_name='__main__')
Path('draws.json').write_text(json.dumps(counts))
