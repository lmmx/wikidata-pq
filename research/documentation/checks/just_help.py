"""Compare both literal help and the parser's complete non-doc output. Executes no recipe."""
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from propose import help_text, HERE, original

def command(path,*args):
    return subprocess.check_output(['just',*args],cwd=path,text=True)

def get(path,files):
    for p,s in files.items():
        dest=path/p
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(s)
        if p.endswith('.sh'):
            subprocess.run(['bash','-n',p],cwd=path,check=True)
    parsed=json.loads(command(path,'--dump','--dump-format','json'))
    assert parsed.pop('source')==str(path/'Justfile')
    assert parsed['first']=='lint' and not parsed['warnings']
    lines=command(path,'--list')
    docs={k:r.pop('doc') for k,r in parsed['recipes'].items()}
    assert all((v in lines) for v in docs.values() if v)
    return parsed,docs,lines

if __name__=='__main__':
    edits=help_text(['help_commands']).edits
    with TemporaryDirectory() as d:
        tmp=Path(d).resolve()
        a,b,_=get(tmp/'old',{p:original(p) for p in edits})
        c,e,out=get(tmp/'new',edits)
        assert a==c and len(b)==len(e)==40
        assert all(e.values())
        assert 'submit' in e['bench-i9-ladder'] and 'promote' in e['release']
        assert all('suspend' in e[k] for k in ('submit-when-ready','workstation-queue'))
        assert 'without promotion' in e['overlap-release']
        with (HERE/'evidence/just.tsv').open('w') as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n')
            w.writerow(('recipe','old --list','proposed --list'))
            w.writerows((k,b[k] or '—',e[k]) for k in sorted(e))
        print(command(tmp,'--version').strip(),'- parsed recipes, bodies, defaults and dependencies identical')
        print('40 recipes, descriptions before and after',sum(map(bool,b.values())),sum(map(bool,e.values())))
        print('bash -n on both versions of',', '.join(k for k in edits if k.endswith('.sh')))
        print(out.strip())
