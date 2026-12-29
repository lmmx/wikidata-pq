"""Validate the draft's complete command lines without sending jobs."""
import re,shlex,sys,subprocess
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'bench/full'))
import run,report
src=(ROOT/'research/documentation/drafts/bench/full/README.md').read_text()
commands=re.findall(r'```sh\n(.*?)\n```',src,re.S)
assert len(commands)==4
for body in commands:
    subprocess.run(['bash','-n','-c',body],check=True)
    for s in body.replace('\\\n',' ').splitlines():
        argv=shlex.split(s)
        if argv[0]=='just':
            cmd=subprocess.run(['just','--dry-run',*argv[1:]],cwd=ROOT,check=True,text=True,capture_output=True)
            assert shlex.split(cmd.stderr.strip())==['uv','run','--frozen','python','bench/full/run.py',*argv[2:]]
            with ExitStack() as stack:
                fetch=stack.enter_context(patch.object(run,'fetch'))
                submit=stack.enter_context(patch.object(run,'run'))
                build=stack.enter_context(patch.object(report,'build'))
                compare=stack.enter_context(patch.object(report,'compare',return_value='comparison parsed'))
                run.main(argv[2:])
                if argv[2]=='report':
                    assert build.call_count==2 and compare.call_count==1
                else:
                    assert submit.call_count+fetch.call_count==1
                    a=(submit if submit.called else fetch).call_args.args[0]
                    print(argv[2],a.release,run.label_of(a),getattr(a,'source','-'),getattr(a,'orchestration','-'))
        else:
            assert argv[:2]==['python','bench/full/report.py'] and len(argv)==4
            cmd=subprocess.run([sys.executable,*argv[1:]],cwd=ROOT,text=True,capture_output=True,check=True)
            assert '58%' in cmd.stdout and '+36.2 s' in cmd.stdout
            print('compared retained results with report.py:',cmd.stdout.splitlines()[-1])
