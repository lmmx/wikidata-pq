"""Workstation retry checks. All git effects in an isolated temporary fixture.
Use the repository's own fake gh and bare file remote. No remote services.
"""
from pathlib import Path
import sys,os,tempfile,shutil,hashlib,subprocess,tarfile
from unittest.mock import patch
from inventory import ROOT
from propose import help_text
sys.path.insert(0,str(ROOT/'bench'))
import test_submit as t

def submit(d,edits):
    p=d/'submit.sh'
    p.write_text(edits['bench/submit.sh'])
    t.SUBMIT=p
    cli=t.Submit()
    try:
        cli.setUp()
        assert cli.remote.is_absolute() and cli.remote.is_relative_to(d)
        script=Path(cli.env['GH'])
        assert script.read_text()==t.FAKE_GH
        script.write_text(t.FAKE_GH.replace('body = open(','''if os.environ.get("FAIL_NOTE"):
    sys.exit(23)
body = open('''))
        cli.env.update(FAIL_NOTE='1')
        b=cli.bundle('INCOMPLETE: setup',extra='env TEST_LABEL=local\n')
        digest=hashlib.sha256(b.read_bytes()).hexdigest()
        repo=lambda *args:t.git(cli.remote,*args)
        r=cli.submit(b)
        assert r.returncode and b.exists() and 'archived' in r.stdout and not Path(cli.env['FAKE_COMMENTS']).exists(),r
        tip=repo('rev-parse','evidence')
        path=b.parent.name+'/'+b.name
        assert repo('show','evidence:'+path+'.sha256')==digest+'  '+b.name
        assert repo('rev-parse','evidence:'+path)==t.git(cli.work,'hash-object',str(b))
        print('Notice failure left one archive with matching SHA-256. No notice. Original retained.')
        del cli.env['FAIL_NOTE']
        r=cli.submit(b)
        assert r.returncode==0 and 'already archived' in r.stdout
        assert repo('rev-parse','evidence')==tip
        note,=cli.comments()
        assert note['issue']==219 and 'env TEST_LABEL=local' in note['body']
        assert digest in note['body'] and 'INCOMPLETE: setup' in note['body']
        assert cli.submit(b).returncode==0
        assert repo('rev-parse','evidence')==tip and len(cli.comments())==1
        print('Retry used same archive, submitted once to recorder 219. Environment line included. Further retry skipped both.')
        renamed=b.with_name('other.tar.gz')
        shutil.copyfile(b,renamed)
        r=cli.submit(renamed)
        assert r.returncode==0 and len(cli.comments())==2
        note=cli.comments()[-1]
        assert note['issue']==97 and '(no outcome.txt' in note['body'] and digest in note['body']
        print('Rename identical archive only. New path treated as another run. Internal directory no longer matched. Fallback 97.')
        for i,pr in enumerate(('pr 00\npr 219','pr 0219','pr -')):
            z=cli.bundle('COMPLETE',stamp='case'+str(i),pr=pr)
            assert cli.submit(z).returncode==0 and cli.comments()[-1]['issue']==97
        print('First pr field malformed or nonpositive, even with later valid line. Fallback 97.')
        tip=repo('rev-parse','evidence')
        z=b.with_name('size.tar.gz')
        for n in (95*2**20-1,95*2**20):
            with z.open('wb') as f:f.truncate(n)
            r=cli.submit(z)
            assert r.returncode!=0 and ('over 95 MB' in r.stderr)==(n==95*2**20)
        assert repo('rev-parse','evidence')==tip
        print('One byte below 95 MiB reached gzip test. Exactly 95 MiB stopped at size test.')
        src=d/'probe'
        src.mkdir()
        (src/'data').write_text('one')
        (src/'ln').symlink_to('data')
        bg=d/'bundle.sh'
        bg.write_text(edits['bench/bundle.sh'])
        for s in ('one','two'):
            (src/'data').write_text(s)
            subprocess.run(['bash',str(bg),str(src)],cwd=d,capture_output=True,check=True)
            with tarfile.open(d/'probe.tar.gz') as arc:
                assert arc.getnames()==['probe/data']
                assert arc.extractfile('probe/data').read().decode()==s
        print('Same directory repacked. Second tarball replaced first. Symbolic link omitted.')
    finally:
        if hasattr(cli,'tmp') and cli.tmp.is_relative_to(d):shutil.rmtree(cli.tmp,ignore_errors=True)

if __name__=='__main__':
    h=help_text(['help_workstation'])
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp).resolve()
        assert ROOT not in [d,*d.parents]
        with patch.dict(os.environ,dict(PATH=os.defpath,HOME=tmp,GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM='1',
                GIT_ALLOW_PROTOCOL='file',GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='core.hooksPath',
                GIT_CONFIG_VALUE_0=os.devnull,TMPDIR=tmp),clear=True),patch.object(tempfile,'tempdir',tmp):
            submit(d,h.edits)
