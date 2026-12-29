"""Distinguish a missing Linux children file from genuinely small memory use.
Only the processes created here are observed. The test child and grandchild
hold known allocations until the parent finishes the measurements.
"""
import builtins,os,sys,json,subprocess,tempfile,io
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from inventory import ROOT
sys.path[:0]=[str(ROOT/'bench/full'),str(ROOT/'bench')]
import monitor,standin,timeline,pipeline

grandchild="""
import os,sys,time
data=bytearray(48<<20)
until=time.process_time()+0.12
while time.process_time()<until: pass
print(os.getpid(),flush=True)
sys.stdin.readline()
"""
child="""
import os,sys,subprocess
data=bytearray(32<<20)
print(os.getpid(),flush=True)
subprocess.run([sys.executable,'-I','-c',%r],check=True)
"""%grandchild
def rss(pid):
    return int(next(l for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith('VmRSS:')).split()[1])
@contextmanager
def proc(children,missing):
    def wrapper(opener):
        def call(name,*args,**kw):
            if not str(name).endswith('/children'):return opener(name,*args,**kw)
            if missing:raise FileNotFoundError(name)
            pid=int(Path(name).parts[2])
            tid=int(Path(name).parts[4])
            return io.StringIO(str(children[pid]) if pid==tid and pid in children else '')
        return call
    with patch('builtins.open',wrapper(builtins.open)),patch('io.open',wrapper(io.open)):
        yield

def processes(path):
    record=path/'wrap.json'
    cmd=[sys.executable,'-I',str(ROOT/'bench/full/wrap.py'),str(record),'--',sys.executable,'-I','-c',child]
    watch=monitor.Monitor(path,path/'samples.jsonl')
    with subprocess.Popen(cmd,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as w:
        try:
            p,q=w.pid,int(w.stdout.readline())
            g=int(w.stdout.readline())
            watch.register('fixture',p)
            ids=[p,q,g]
            values=list(map(rss,ids))
            assert values[1]>32*1024 and values[2]>48*1024
            stats=[Path(f'/proc/{k}/stat').read_text().rsplit(')',1)[1].split() for k in ids]
            assert list(map(lambda s:int(s[1]),stats))==[os.getpid(),p,q]
            found=monitor.tree(p)
            assert found in (ids,ids[:1],ids[:2])
            print('Known process chain. /proc/PID/stat confirms all parent ids.')
            print('Native task children file present',Path(f'/proc/{p}/task/{p}/children').exists(),'of three processes observed',len(found))
            assert timeline._tree(p)==found
            assert abs(pipeline.tree_rss_mb(p)-sum(values[:min(len(found),2)])//1024)<=1
            cpu={}
            for missing in [True,False]:
                with proc({os.getpid():p,p:q,q:g},missing):
                    assert monitor.tree(p)==timeline._tree(p)==(ids[:1] if missing else ids)
                    rec=watch.sample()
                    s=rec['rss_total']
                    assert rec['rss']['fixture']==s
                    assert abs(s//1024-sum(values[:1] if missing else values))<1024
                    direct=pipeline.tree_rss_mb(p)
                    assert abs(direct-sum(values[:1] if missing else values[:2])//1024)<=1
                    cpu[missing]=standin._tree_cpu()
                    print('children hidden' if missing else 'known child ids supplied',
                          'monitor and timeline processes',len(monitor.tree(p)),
                          'pipeline processes',1 if missing else 2)
            assert cpu[False]-cpu[True]>=.09
            print('Without children, omitted at least 0.09 live CPU seconds from the span counter.')
        finally:w.stdin.write('\n');w.stdin.flush()
        assert w.wait(timeout=10)==0
    r=json.loads(record.read_text())
    assert r['rc']==0 and r['cpu']>.09 and r['maxrss_mb']>48
    print('wait4 still sees CPU and a largest process over 48 MiB.')

def manifests(path):
    a=path/'lines'
    w=monitor.Monitor(path,path/'samples')
    count=lambda:w._count('m',a)
    a.write_bytes(b'a\nbc')
    assert count()==1
    with open(a,'ab') as f:f.write(b'\n')
    assert count()==2
    other=path/'other'
    other.write_bytes(b'abcd\n')
    other.replace(a)
    assert count()==2 and len(a.read_text().splitlines())==1
    a.write_bytes(b'a\n')
    assert count()==1
    print('Manifest newline counts on partial line, append, same-size replacement and shorter replacement: 1 2 2 1 (true 1 2 1 1).')
    d=path/'du'
    d.mkdir()
    file=d/'f'
    file.write_bytes(b'a'*15000)
    (d/'link').hardlink_to(file)
    assert monitor.du(d)==file.stat().st_blocks*512
    print('Two hard links to one regular file contribute allocated blocks once.')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        processes(Path(tmp))
        manifests(Path(tmp))
