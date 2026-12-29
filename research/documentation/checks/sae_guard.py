"""Local publication preflight, all outbound commands replaced by an argv recorder.
Run using the CPU environment and a successful fixture from sae_run.py.
"""
import os,sys,json,subprocess,re,shutil,tempfile,struct
from pathlib import Path
from inventory import HERE,ROOT
from propose import help_text
import pyarrow.parquet as pq

def verify_notes():
    original=json.loads((ROOT/'sae/runs.json').read_text())
    draft=json.loads((HERE/'drafts/sae/runs.json').read_text())
    for old,new in zip(original,draft,strict=True):
        assert old.pop('note')
        note=new.pop('note')
        assert old==new
        ratio=100**new['alpha']
        assert str(round(ratio))+' times' in note and str(new['samples']//10**6)+' million' in note
        assert ('about' in note)==(ratio!=round(ratio))
    print('runs.json notes only, counts and weight ratios independently recomputed')

def perform(root,source):
    overlay=help_text(['help_sae']).edits
    cli=root/'bin'
    cli.mkdir()
    for name in ('python','python3'):
        (cli/name).write_text('#!/bin/bash\nexec '+__import__('shlex').quote(sys.executable)+' "$@"\n')
        (cli/name).chmod(0o755)
    for name in ('bash','dirname','cp','rm','mktemp','cat','touch'):
        (cli/name).symlink_to(shutil.which(name))
    (root/'sitecustomize.py').write_text("""
import sys
def block(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.bind'):raise AssertionError(event)
sys.addaudithook(block)
""")
    # No system commands on this PATH except the above. Replace the external
    # call sites before executing. Record argument lists, never run a client.
    assert shutil.which('hf',path=str(cli)) is None
    recorder=cli/'record-arguments'
    recorder.write_text("""#!/usr/bin/env python
import pathlib,json,sys,os
out=pathlib.Path(os.environ['CAPTURE'])
with out.open('a') as f:f.write(json.dumps(sys.argv[1:])+'\\n')
if os.environ.get('FAIL_SECOND') and len(out.read_text().splitlines())==2:sys.exit(19)
""")
    recorder.chmod(0o755)
    for k in ('sae','space'):(root/k).mkdir()
    for p,n in [('sae/upload.sh',2),('sae/default.sh',1),('space/upload.sh',2)]:
        s=overlay.get(p,(ROOT/p).read_text())
        s,count=re.subn('^hf ','record-arguments ',s,flags=re.M)
        assert count==n
        (root/p).write_text(s)
        subprocess.run(['/bin/bash','-n',p],cwd=root,check=True)
    for p in ('sae/runs.json','sae/dataset_card.md'):shutil.copy(HERE/'drafts'/p,root/p)
    folder=root/'sae/output/v0/publish'
    shutil.copytree(source,folder)
    record=root/'actions.jsonl'
    def run(p='sae/upload.sh',run='v0',fail='',fail_second=False):
        record.unlink(missing_ok=True)
        env=dict(PATH=str(cli),TMPDIR=str(root),CAPTURE=str(record),RUN=run,HOME=str(root),
                 PYTHONPATH=str(root),HF_HUB_OFFLINE='1',POLARS_MAX_THREADS='2',OPENBLAS_NUM_THREADS='1')
        if fail_second:env['FAIL_SECOND']='1'
        proc=subprocess.run(['/bin/bash',p],cwd=root,capture_output=True,env=env,text=True,timeout=30)
        calls=[json.loads(l) for l in record.read_text().splitlines()] if record.exists() else []
        if fail:
            assert proc.returncode and fail in proc.stderr and not calls,(proc,calls)
        elif fail_second:assert proc.returncode==19 and len(calls)==2
        else:assert not proc.returncode,(proc.stdout,proc.stderr)
        return calls
    run(run='unknown',fail='add unknown')
    table=folder/'items.parquet'
    payload=table.read_bytes()
    table.write_bytes(payload[:-12])
    run(fail='Not uploading')
    table.write_bytes(payload)
    pt=folder/'model/ae.pt'
    weights=pt.read_bytes()
    pt.unlink()
    run(fail='missing')
    print('missing run, truncated footer, missing weights rejected before either call')
    pt.write_bytes(b'')
    footer=struct.unpack('<I',payload[-8:-4])[0]
    start=len(payload)-8-footer
    table.write_bytes(payload[:4]+bytes(start-4)+payload[start:])
    assert pq.read_metadata(table).num_rows>0
    try:pq.read_table(table)
    except Exception as e:assert 'page' in str(e).lower() or 'thrift' in str(e).lower(),e
    else:raise AssertionError('control still readable')
    calls=run()
    assert [c[0] for c in calls]==['upload','upload'] and [c[3] for c in calls]==['v0','.']
    print('unreadable data pages under a valid footer and zero-byte weights passed preflight')
    table.write_bytes(payload)
    pt.write_bytes(weights)
    calls=run(fail_second=True)
    assert calls[0][2]=='sae/output/v0/publish'
    assert calls[1][3]=='.'
    print('first recorded target v0. Simulated second step failure leaves first step intact')
    before=json.loads((root/'sae/runs.json').read_text())
    c,=run('sae/default.sh')
    assert c[2:4]==['sae/runs.json','runs.json']
    assert json.loads((root/'sae/runs.json').read_text())==before[::-1]
    create,copy=run('space/upload.sh')
    assert create[:2]==['repos','create'] and copy[0]=='upload' and copy[2:4]==['space','.']
    print('default moves existing run to end. Space uses two separate commands. All arguments captured locally')
if __name__=='__main__':
    verify_notes()
    with tempfile.TemporaryDirectory() as d:perform(Path(d),Path(sys.argv[1]).resolve()/'sae/output/fixture/publish')
