"""Check two included recipe tests with the imported file supplied, command stand-ins only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os, shutil, subprocess, sys
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'scripts'))
import test_finalise_early, test_finalise_cross_run

just=Path(shutil.which('just')).absolute()
with TemporaryDirectory() as tmp:
    p=Path(tmp)
    shutil.copyfile(root/'Justfile',p/'Justfile')
    got=subprocess.run([just,'--list'],cwd=p,capture_output=True,text=True)
    assert got.returncode!=0 and 'submit.just' in got.stderr,got
    print('Bare Justfile fails to load. Missing .just/submit.just.')
    (p/'just').symlink_to(just)
    # Keep the real project commands off PATH. Both scripts add local command stand-ins.
    os.environ.update(PATH=f'{p}:/bin:/usr/bin',HF_HUB_OFFLINE='1')
    assert shutil.which('just') and not any(shutil.which(cmd) for cmd in [
        'download-dump','split-dump','process-wikidata','finalise-wikidata',
        'finalise-release-runs','promote-release'])
    copy=shutil.copyfile
    def imports(src,dst,*args,**kwargs):
        ok=copy(src,dst,*args,**kwargs)
        if Path(src)==root/'Justfile':
            assert Path(dst).is_relative_to(p)
            shutil.copytree(root/'.just',Path(dst).parent/'.just',copy_function=copy)
        return ok
    with patch.object(shutil,'copyfile',imports):
        for mod in (test_finalise_cross_run,test_finalise_early):
            assert mod.recipe(p/mod.__name__)
