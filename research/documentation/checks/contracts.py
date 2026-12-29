"""Check command dispatch with dummy executables and inventory public signatures."""
import ast, csv, inspect, os, re, json, shutil, subprocess, sys, tempfile, tomllib
from pathlib import Path
from importlib import import_module
from importlib.metadata import distribution
from release import config, main, dump, item, line
import wikidata_reshape as native

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
BASE='d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72'
def signatures():
    scripts=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['scripts']
    entry={e.name:e for e in distribution('wikidata').entry_points if e.group=='console_scripts'}
    assert entry.keys()==scripts.keys()
    for k,v in scripts.items():
        assert entry[k].value==v and callable(entry[k].load())
        inspect.signature(entry[k].load()).bind()
    print(len(entry),'installed console entry points load and bind without Python arguments')
    names=set()
    files=[ROOT/'Justfile',*(ROOT/'src/wikidata').rglob('*.py'),*(ROOT/'reshape/src').rglob('*.rs')]
    for p in files:names.update(re.findall(r'\bWIKIDATA_([0-9A-Z_]+)',p.read_text()))
    cfg=(HERE/'drafts/docs/reference/config.md').read_text()
    rows=re.findall(r'^\| ([A-Z0-9_ ,]+) \|',cfg,re.M)
    recorded={x for row in rows for x in row.split(', ')}
    assert names==recorded,(names-recorded,recorded-names)
    print(len(names),'distinct WIKIDATA_* names match configuration tables')
    with (HERE/'evidence/api.tsv').open('w') as out:
        w=csv.writer(out,delimiter='\t',lineterminator='\n').writerow
        w(('interface','path','line','name','parameters','docstring'))
        count=0
        for f in sorted((ROOT/'src/wikidata').rglob('*.py')):
            rel=f.relative_to(ROOT)
            m='.'.join(rel.with_suffix('').parts[1:])
            root=ast.parse(f.read_text())
            if m.endswith('.__init__'):
                mod=import_module(m[:-9])
                for name in getattr(mod,'__all__',[]):
                    o=getattr(mod,name)
                    w(('export',str(rel),'-',name,'see '+getattr(o,'__module__','constant'),'-'))
            for obj in root.body:
                if not isinstance(obj,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) or obj.name.startswith('_'): continue
                meths=[o for o in getattr(obj,'body',[]) if isinstance(obj,ast.ClassDef) and isinstance(o,ast.FunctionDef) and not o.name.startswith('_')]
                for node in [obj,*meths]:
                    name=obj.name if node is obj else obj.name+'.'+node.name
                    arg=ast.unparse(node.args) if hasattr(node,'args') else '(class)'
                    entry_name=next((k for k,v in scripts.items() if v==f'{m}:{name}'),None)
                    w((entry_name or 'module',str(rel),node.lineno,name,arg.replace('\n',' '),'yes' if ast.get_docstring(node) else '—'))
                    count+=1
        print(count,'publicly named top-level definitions and methods, excluding private classes')
        for name in sorted(dir(native)):
            if name.startswith('_'): continue
            o=getattr(native,name)
            if inspect.ismodule(o): continue
            for sub,fn in [(name,o)]+([(name+'.'+k,v) for k,v in vars(o).items() if not k.startswith('_')] if inspect.isclass(o) else []):
                try: sig=str(inspect.signature(fn))
                except (TypeError,ValueError):sig='(descriptor or type)'
                w(('extension','wikidata_reshape','-',sub,sig,'yes' if fn.__doc__ else '—'))

def recipes():
    just=shutil.which('just')
    assert just,'supply just on PATH'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'bin').mkdir()
        shutil.copy2(ROOT/'Justfile',d)
        shutil.copytree(ROOT/'.just',d/'.just')
        stub=d/'bin/stub'
        stub.write_text("""#!/usr/bin/env bash
printf '%s|%s|%s|%s|%s|%s\\n' "${0##*/}" "$WIKIDATA_RELEASE" "$WIKIDATA_SCHOLAR" "$WIKIDATA_PREVIOUS_RELEASE" "$WIKIDATA_FOLLOW_SPLIT" "$WIKIDATA_WORKERS" >>calls
""".replace('\\$', '$'))
        stub.chmod(0o755)
        for name in [*tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['scripts'],'python']:
            (d/'bin'/name).symlink_to(stub)
        (d/'bin/just').symlink_to(just)
        def run(*args, fail=False, **over):
            log=d/'calls'
            log.unlink(missing_ok=True)
            # Deliberately no project executables on PATH.
            p=subprocess.run([just,*args],env={'PATH':f'{d}/bin:/usr/bin:/bin','HOME':str(d),'TMPDIR':str(d),**over},cwd=d,capture_output=True,text=True)
            assert bool(p.returncode)==fail,p.stderr
            return [r.split('|') for r in log.read_text().splitlines()] if log.exists() else []
        rel='20990101'
        rows=run('release',rel,'20981212')
        assert [r[0] for r in rows]==['process-wikidata']*2+['finalise-release-runs']+['promote-release']*2
        assert [r[2] for r in rows]==['1','','','','1'] and all(r[1]==rel for r in rows)
        assert [r[3] for r in rows[-2:]]==['20981212']*2
        serial=run('release',rel,'20981212',WIKIDATA_FINALISE_CROSS_RUN='0')
        assert [r[:3] for r in serial[2:5]]==[['finalise-wikidata',rel,s] for s in ('','1','')]
        assert run('run-release',rel,'bad',fail=True)==[]
        overlap=run('overlap-release',rel)
        assert sorted(r[0] for r in overlap)==sorted(['process-wikidata']*2+['finalise-release-runs','download-dump','split-dump'])
        assert all(r[4:]==['1','2'] for r in overlap if r[0]=='process-wikidata')
        assert all(r[4:]==['',''] for r in overlap if r[0]=='finalise-release-runs')
        assert not any(r[0].startswith('finalise') for r in run('overlap-release',rel,WIKIDATA_FINALISE_EARLY='0'))
        assert run('split-dump',rel)==[['split-dump',rel,'','','','']]
        print('Justfile executed against logging stubs: default, serial, overlap, early off, split and invalid set')

if __name__=='__main__':
    signatures()
    recipes()
