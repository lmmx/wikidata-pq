"""Exercise queue and waiter from proposed text using a command allowlist.
Never look up a ref, change a checkout, wait in real time, post or suspend.
"""
import sys,tempfile,shutil,os,subprocess
from pathlib import Path
from inventory import ROOT
from propose import help_text
SHA='a'*40

def scripts(d,edits):
    d.mkdir()
    for cmd in ('bash','tee','grep','awk','mkdir','sed','head','date','cat'):
        (d/cmd).symlink_to(shutil.which(cmd))
    def put(cmd,body):
        f=d/cmd
        f.write_text('#!/bin/bash\nset -eu\n'+body+'\n')
        f.chmod(0o700)
    put('mktemp','f="$PWD/tmp-waiter.sh"; : >"$f"; printf "%s\\n" "$f"')
    put('just','printf "%s\\n" "$*" >> commands; exit "$STATUS"')
    put('sleep','echo "$1" >> sleeps; exit 85')
    put('systemctl','echo "$*" >> denied; exit 86')
    put('gh','echo "$*" >> denied; exit 86')
    put('git',r"""
case "$1" in
rev-parse) [[ "$2" == "--show-toplevel" ]] && echo "$PWD" || echo "$ID" ;;
ls-remote)
    n=0; if [[ -f queries ]];then read -r n <queries;fi
    n=$((n+1)); echo "$n" > queries
    entry=${4#refs/tags/ready/}
    if [[ "$MODE" == absent ]];then exit 0;fi
    if [[ "$MODE" == held || "$MODE" == late && $n -eq 2 ]];then
        printf "%s\trefs/tags/hold/%s\n" "$ID" "$entry"
    fi
    if [[ $n -eq 2 ]];then
        case $MODE in
          fail) echo "lookup failed" >&2; exit 79 ;;
          removed) exit 0 ;;
          moved) ID=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb ;;
        esac
    fi
    if [[ $MODE == annotated ]];then
      printf "%s\trefs/tags/ready/%s\n" "cccccccccccccccccccccccccccccccccccccccc" "$entry"
      entry="$entry^{}"
    fi
    printf "%s\trefs/tags/ready/%s\n" "$ID" "$entry"
    ;;
show)
    case "$2" in
    origin/master:bench/await-submit.sh) cat "$WAITER";;
    origin/master:bench/workstation-queue.txt)
        if [[ "$MODE" == cycle ]];then
            n=0; if [[ -f reads ]];then read -r n <reads;fi
            n=$((n+1));echo "$n" >reads
            echo "bench-i9.p$n main args=$n Example"
        else
            echo 'bench-i9.pr230 main args=230 Example'
        fi
        ;;
    *) echo "$*" >> denied;exit 90;;
    esac
    ;;
checkout) echo "$*" >> checkouts;;
merge) echo "$*" >> integrations; exit 23 ;;
merge-base) [[ "$3" == "$ID" && "$MODE" != wrong ]];;
fetch|status) ;;
*) echo "$*" >> denied; exit 94;;
esac
""")
    for p,t in edits.items():
        if p.endswith('.sh'):
            script=d/Path(p).name
            script.write_text(t)
            subprocess.run(['/bin/bash','-n',str(script)],cwd=d,check=True)
def execute(d,mode,queue=False,status=0,rc=0,state='state',entry='bench-i9.pr230',more=()):
    work=d/mode
    work.mkdir(exist_ok=True)
    base=d/'bin'
    cmd=['/bin/bash',str(base/('run-queue.sh' if queue else 'await-submit.sh'))]
    if not queue:cmd.extend([entry,'main','--hours','0','--args','230,base'])
    cmd.extend(['--no-suspend',*more])
    env=dict(HOME=str(work),PATH=str(base),XDG_STATE_HOME=str(work/state) if state else 'relative',
             AWAIT_SUBMIT_NOTICES='0',AWAIT_SUBMIT_COPY='1',RUN_QUEUE_COPY='1',
             ID=SHA,MODE=mode,WAITER=str(base/'await-submit.sh'),STATUS=str(status))
    result=subprocess.run(cmd,cwd=work,env=env,text=True,capture_output=True,timeout=15)
    assert result.returncode==rc,(mode,rc,result.returncode,result.stdout[-800:],result.stderr[-500:])
    assert not (work/'denied').exists() and not (work/'sleeps').exists()
    return result.stdout,(work/'commands').read_text().splitlines() if (work/'commands').exists() else []
def test(d):
    scripts(d/'bin',help_text(['help_workstation']).edits)
    for mode in ['annotated','moved','removed','fail']:
        log,actions=execute(d,mode)
        assert actions==['submit bench-i9 230 base'] and (d/mode/'queries').read_text().strip()=='2'
        assert (d/mode/'checkouts').read_text().strip()=='checkout --quiet --detach '+SHA
        assert 'lookup failed' not in log and 'could not read' not in log
        assert (d/mode/'state/wikidata-pq/workstation/ran'/('bench-i9.pr230-'+SHA)).is_dir()
    print('Annotated ready peeled. Later ready moved, removed or unavailable, command recorder still ran on first target.')
    for mode,rc in [('held',3),('late',3),('absent',4),('wrong',5)]:
        _,commands=execute(d,mode,rc=rc)
        assert not commands
        assert (d/mode/'checkouts').exists()==(mode=='late')
    print('Early hold, second hold, timeout, wrong ancestry. No command. Only second hold after checkout.')
    execute(d,'bad',rc=2,entry='bench.foo.other')
    assert len(execute(d,'reserved',rc=1,status=19)[1])==1
    assert len(execute(d,'reserved',rc=5)[1])==1
    assert len(execute(d,'reserved',state=None)[1])==2
    assert (d/'reserved/.local/state/wikidata-pq/workstation/ran'/('bench-i9.pr230-'+SHA)).is_dir()
    print('Failure retained marker. Same entry refused in same state directory, allowed with another. Relative state root fell back to HOME.')
    assert execute(d,'ladder',entry='bench-i9-ladder')[1]==['bench-i9-ladder 230 base']
    print('Ladder called directly. Recipe.label runs submit with comma-separated arguments.')
    for mode in ['held','absent','wrong']:
        log,commands=execute(d,mode,queue=True)
        assert not commands and 'not run' in log
    assert len(execute(d,'failedqueue',queue=True,status=19,rc=1)[1])==1
    log,actions=execute(d,'cycle',queue=True)
    assert actions==['submit bench-i9 '+str(i) for i in range(1,11)]
    assert 'pass 10' in log and (d/'cycle/integrations').is_file()
    print('Queue exit 0 on held, absent and refused. Exit 1 after failed command. 10 passes with changing entries. Failed final merge did not affect result.')
    log,_=execute(d,'short',queue=True,more=['--wait','0.001'])
    assert 'nothing new for 0.001 h' in log
    print('A 3.6-second window allowed no 300-second polls. No suspension, live repository or service.')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:test(Path(tmp).resolve())
