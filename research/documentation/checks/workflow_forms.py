"""Inspect manual inputs and check command routing offline. The only commands
allowed inside the selected shell blocks are recorders and a few file/text tools.
Do not evaluate any GitHub expression from a remote event or contact a service.
"""
import os,re,json,sys,yaml,tempfile,subprocess,shutil,tomllib,shlex
from pathlib import Path
from unittest.mock import patch
from inventory import BASE,ROOT,git
from propose import workflows,original
sys.path[:0]=[str(ROOT/'bench'),str(ROOT/'bench/full')]
import run,bz2threads

def stub(d,name,body):
    p=d/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
    p.chmod(0o700)
def setup(d):
    for c in ('cat','head','grep','awk'):(d/c).symlink_to(shutil.which(c))
    script=r"""printf '%s\0' "${WIKIDATA_GROUP_SOURCE_GB:-/}" "$@" >> arguments"""
    stub(d,'uv',script)
    stub(d,'.venv/bin/python',script)
    stub(d,'gh','echo "$SUBJECT"')
    stub(d,'git',r"""
echo "$*" >> calls
case "$1" in
config|tag) ;;
cat-file) test "$3" = "$SHA^{commit}" ;;
push) if [[ "$*" == *--delete* && "$REJECT" == yes ]];then exit 23;fi ;;
ls-remote) if [[ "$SIGNAL" != clear || "$REJECT" == yes ]];then
    printf "%s\trefs/tags/ready/%s\n" "$ECHO_SHA" "$RECIPE"
  fi ;;
*) exit 86 ;;
esac
""")
    (d/'results').mkdir()
    (d/'results/summary.md').write_text('recorded\n')
def shell(d,s,rc=0,**env):
    for name in ['output','arguments','calls','notes']:(d/name).unlink(missing_ok=True)
    assert '${{' not in s
    p=subprocess.run(['/bin/bash','-e','-o','pipefail','-c',s],cwd=d,
            env=dict(PATH=str(d),HOME=str(d),GITHUB_OUTPUT=str(d/'output'),GITHUB_STEP_SUMMARY=str(d/'notes'),**env),
            capture_output=True,text=True,timeout=5)
    assert p.returncode==rc,(p.returncode,rc,p.stdout,p.stderr)
    return p.stdout
def observed(d):
    return (d/'arguments').read_bytes().decode().split('\0')[:-1]
def step(config,job,match):
    return next(x for x in config['jobs'][job]['steps'] if match in x.get('name',''))

def compute(d,c):
    argv=c['on']['workflow_dispatch']['inputs']
    assert c['jobs']['bench-full']['runs-on']=='${{ inputs.runner }}'
    assert argv['runner']['default']=='self-hosted' and argv['release']['required']=='true'
    assert set(c['on'])=={'workflow_dispatch'}
    fetch=step(c,'bench-full','Fetch')
    assert fetch['if']=="inputs.source == 'local'"
    call=step(c,'bench-full','Run')['run']
    count=0
    for source in argv['source']['options']:
        for template in ['', '--windows 24 --window-mb 25','--prefix-gb 1']:
            for order in argv['orchestration']['options']:
                env=dict(RELEASE='20261019',SOURCE=source,ORCHESTRATION=order,SCALE=template,CACHE=argv['cache']['default'])
                for text,mode in ([(fetch['run'],'fetch')] if source=='local' else [])+[(call,'run')]:
                    shell(d,text,**env)
                    group,*args=observed(d)
                    assert group=='/' and args[:4]==['run','--frozen','python','bench/full/run.py']
                    with patch.object(run,'fetch') as f,patch.object(run,'run') as g:
                        run.main(args[4:])
                    assert [f.call_count,g.call_count]==([1,0] if mode=='fetch' else [0,1])
                    a=(f if mode=='fetch' else g).call_args.args[0]
                    assert a.cache==d/'.cache/wikidata-pq/bench-full' and a.release=='20261019'
                    if mode=='run':
                        assert a.orchestration==order and a.source==source and a.out==Path('results')
                        assert a.cards==bool(not template)
                    assert run.scale_args(a)==template.split()
                    count+=1
    assert c['jobs']['bench-full']['steps'][-1]['if']=='always()'
    print(count,'fetch/run argument vectors passed the shipped parser for local, stream, three input sizes and both schedules.')

def threads(d,c):
    argv=c['on']['workflow_dispatch']['inputs']
    assert c['jobs']['sweep']['strategy']['matrix']['job']==['1','2']
    before=step(c,'sweep','Fetch')
    assert before['if']=="inputs.full != ''"
    call=step(c,'sweep','Sweep')['run']
    for full in ['','--release 20261019 --windows 24 --window-mb 25']:
        if full:
            shell(d,before['run'],FULL=full)
            _,file,op,*argv1=observed(d)
            assert file=='bench/full/run.py' and op=='fetch'
            with patch.object(run,'fetch') as f,patch.object(run,'run') as g:
                run.main([op,*argv1])
                assert f.call_count==1 and not g.called
        for rounds in ('','3'):
            shell(d,call,FULL=full,GROUP_SOURCE_GB='0.03',THREADS=argv['threads']['default'],ROUNDS=rounds)
            group,script,*args=observed(d)
            assert script=='bench/bz2threads.py' and group==('0.03' if full else '/')
            with patch.object(bz2threads,'sweep') as quick,patch.object(bz2threads,'full') as dump:
                bz2threads.main(args)
            assert (quick.call_count,dump.call_count)==(int(not full),int(bool(full)))
            a=(dump if full else quick).call_args.args[0]
            assert a.threads=='auto,1,2,4' and (a.rounds or 0)==int(rounds or 0)
            if full:
                assert a.full==full
                with patch.object(run,'fetch') as f,patch.object(run,'run') as g:
                    run.main(['run',*shlex.split(a.full),'--out','recorded'])
                    assert g.call_args.args[0].source=='local' and g.call_args.args[0].orchestration=='overlap'
    print('Two thread cases with and without explicit rounds. Group override reaches full only. Example arguments accepted by fetch and run.')
def benchmark(d,c):
    gate=c['jobs']['gate']['steps'][0]['run']
    on=c['on']
    assert on['push']['paths']==on['pull_request']['paths']
    assert on['schedule']==[{'cron':'17 3 * * *'}]
    defaults=on['workflow_dispatch']['inputs']
    assert defaults['tier']['default']=='quick' and defaults['suite']['default']=='full'
    for (subject,label,draft,expected) in [
            ('update','',False,True),('edit','',True,False),('wIp: one','',False,False),('wiping','',False,True),
            ('WIP_rework','',False,True),('follow up [WIP]','',False,False),(' wip','',False,True),
            ('add unit','bench:full',False,True),('add unit','help',False,False)]:
        shell(d,gate.replace('${{ github.event_name }}','pull_request').replace('${{ github.repository }}','fixture/project'),
              SUBJECT=subject,LABEL=label,DRAFT=str(draft).lower(),HEAD='0'*40,ACTION='labeled' if label else 'synchronize')
        assert (d/'output').read_text().strip()=='run='+str(expected).lower()
    end=c['jobs']['finish']['steps']
    assert end[-1]['if']==end[-2]['if'] and "env.SUITE == 'full'" in end[-1]['if']
    assert "(github.event_name == 'push' || inputs.tier == 'full')" in end[-1]['if']
    print('Nine PR gate fixtures. wIp: and [WIP] excluded. WIP_rework and a leading space before wip accepted. Store conditions match.')
def signal(d,c):
    action=step(c,'signal','Set the signal')['run']
    a='a'*40;b='b'*40
    def test(mode,entry='bench-i9.pr230',sha=a,out=a,rc=0,reject='no'):
        text=shell(d,action,rc,SIGNAL=mode,RECIPE=entry,SHA=sha,ECHO_SHA=out,REJECT=reject)
        return text,(d/'calls').read_text() if (d/'calls').exists() else ''
    for recipe in ('bad.entry.name','bad_name','TEST','-test','a.-x'):
        assert test('ready',entry=recipe,rc=1)[1]==''
    for bad in ['a'*39,'A'*40,'']:
        assert 'push' not in test('ready',sha=bad,rc=1)[1]
    assert 'tag -f ready/bench-i9.pr230' in test('ready')[1]
    assert 'tag -f hold/' in test('hold',entry='bench-i9-ladder',sha='')[1]
    assert 'error' in test('ready',out=b,rc=1)[0]
    log,actions=test('clear',reject='yes')
    assert '--delete' in actions and 'refs/tags/ready/' in log
    print('Mock run signals. Invalid names and ids refused. Moved ready detected. Failed clear and remaining ready can still exit zero.')
def main(lock):
    proposal=workflows()
    from workflow_copy import fields
    assert sum(map(len,fields.values()))==18
    base={p.stem:yaml.load(original(str(p.relative_to(ROOT))),Loader=yaml.BaseLoader) for p in (ROOT/'.github/workflows').glob('*.yml')}
    assert set(fields)=={k for k,c in base.items() if (c['on'].get('workflow_dispatch') or {}).get('inputs')}
    q=tomllib.loads(lock.read_text())
    assert git('hash-object',str(lock)).decode().strip()=='1e0e306edf7355dbaca3e36ef9753042fc62de2e'
    assert [p['version'] for p in q['package'] if p['name']=='mibz2']==['0.5.6']
    assert '0.5.6 (head d284b127)' in original('bench/workstation-queue.txt')
    print(len(base),'workflows and 18 inputs. Parsed YAML differs only in input descriptions. Queue note agrees with d284b127 lock.')
    site=base['site']['jobs']
    assert 'legacy' in site['preview']['if'] and 'head.repo.full_name == github.repository' in site['preview']['if']
    assert 'refs/heads/master' in site['deploy-branch']['if']
    assert base['site']['on']['workflow_run']==dict(workflows=['Benchmark'],types=['completed'],branches=['master'])
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        setup(d)
        benchmark(d,base['bench']);compute(d,base['bench-full']);threads(d,base['bz2-threads']);signal(d,base['run-signal'])
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
