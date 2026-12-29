"""Run with locked Python and one local extension, then a rebuilt copy with proposed help.
    timeout 60 python checks/native_contracts.py /path/to/mibz2-0.5.35.crate [--draft]
"""
import bz2
import hashlib
from pathlib import Path
import random
import re
import sys
import tarfile
import threading
import tomllib

from inventory import HERE, ROOT
import wikidata_reshape as n

def fails(exception, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exception as e:
        return str(e)
    raise AssertionError((fn, exception))

def crate(path):
    item, = [e for e in tomllib.loads((ROOT / 'reshape/Cargo.lock').read_text())['package']
             if e['name'] == 'mibz2']
    assert item['version'] == '0.5.35' and item['checksum'] == hashlib.sha256(path.read_bytes()).hexdigest()
    with tarfile.open(path) as f:
        rs = f.extractfile('mibz2-0.5.35/src/parallel.rs').read().decode().splitlines()
    for a,b,key in [(640,665,'window('),(967,985,'ok_or(Stopped)'),(1002,1033,'r.done || buf.is_empty()'),
                    (1209,1216,'self.cancel();'),(3576,3582,'Plan::Teams')]:
        assert key in '\n'.join(rs[a-1:b]),key
    print('mibz2',item['version'],item['checksum'],'Cargo.lock and decoder source agree')

def example():
    md = (HERE / 'drafts/docs/reference/dump.md').read_text()
    script, = re.findall(r'^```python\n(.*?)^```$',md,re.M|re.S)
    exec(compile(script,'reference/dump.md','exec'),{})
    print('dump.md example OK')
    if '--draft' in sys.argv:
        for obj, phrase in [(n.Bz2Decoder,'plan can adjust'),(n.Bz2Decoder.readinto,'empty buffer'),
                            (n.Bz2Decoder.cancel,'current block'),(n.Bz2Decoder.join,'Cancel'),
                            (n.Lines,'Negative indices'),(n.Lines.release,'Blocks can be shared')]:
            assert phrase in obj.__doc__,(obj,obj.__doc__)
        print('rebuilt extension exposes the proposed text')
    else:
        assert '0\nonly at the end' in n.Bz2Decoder.readinto.__doc__
        print('original extension exposes the unqualified zero claim')

def single():
    fails(ValueError,n.Bz2Decoder,0)
    fails(ValueError,n.Bz2Decoder,1,backend='lbzip2')
    body=b'[\n{"a":1},\n{"b":2}\n]\n'
    blob=bz2.compress(body)
    d=n.Bz2Decoder(threads=1)
    try:
        assert d.threads==1 and d.backend=='native'
        with d as writer:
            assert d is writer and d.readinto(bytearray()) == 0
            for a in [bytearray(blob),memoryview(blob)]:fails(TypeError,d.write,a)
            assert d.write(blob)==len(blob)
        fails(BrokenPipeError,d.write,blob)
        for b in [b'x',memoryview(bytearray(4))[::2]]:fails(ValueError,d.readinto,b)
        buf=bytearray(5)
        out=bytearray()
        while k:=d.readinto(buf):out+=buf[:k]
        assert out==body and d.readinto(buf)==0
        d.cancel()
        assert d.readinto(buf)==0  # already read to end
    finally:d.join()
    print('empty buffer before write → 0, nonempty buffers →',len(out),'bytes then 0, cancel after EOF → 0')
    for mix in [False,True]:
        d=n.Bz2Decoder(1)
        try:
            with d:d.write(blob)
            fails(ValueError,d.lines,0)
            a=d.lines(1)
            retained=a[0]
            assert list(a)==[retained]==[b'{"a":1}']
            for k,err in [(-1, OverflowError),(slice(1),TypeError),(1,IndexError)]:
                fails(err,lambda:a[k])
            a.release()
            a.release()
            assert len(a)==1 and a.nbytes==7 and retained==b'{"a":1}'
            fails(RuntimeError,lambda:a[0])
            if mix:assert d.readinto(bytearray(64))==0
            d.cancel()
            assert d.lines(1)[0]==b'{"b":2}'
            if mix:
                assert d.lines(1) is None
                print('mixed reads → first line, 0 bytes, cancel, second line, None')
            else:
                assert 'cancel' in fails(RuntimeError,d.lines,1)
                print('line reads → first line, cancel, second line, RuntimeError')
        finally:d.join()
    d=n.Bz2Decoder(1)
    try:
        with d:d.write(bz2.compress(b'[\r\n {}\n{},,,\r\n{bad}, \n]\n{end}'))
        a=d.lines(4)
        assert list(a)==[b'{}',b'{bad}, ',b'{end}'] and a.nbytes==14
        assert d.lines(1) is None
        print('exact filter',list(a),len(a),a.nbytes)
    finally:d.join()
    d=n.Bz2Decoder(1)
    try:
        with d:d.write(blob[:-2])
        failed=fails(RuntimeError,d.lines,100)
        assert 'bz2' in failed
        print('truncated stream →',failed)
    finally:d.join()

def split_line():
    # bz2 level 1. Even one hex line exceeds a block after run-length coding.
    rng=random.Random(107)
    rows=[b'{"id":"'+rng.randbytes(size).hex().encode()+b'"}' for size in [1,180000,101,73000,10]]
    text=b'[\n'+b',\n'.join(rows)+b'\n]\n'
    blob=bz2.compress(text,1)
    d=n.Bz2Decoder(2,slots=1)
    counts=[]
    def produce():
        with d:
            for j in range(0,len(blob),1229):
                counts.append(d.write(blob[j:j+1229]))
    t=threading.Thread(target=produce)
    t.start()
    try:
        chunks=[]
        while (part:=d.lines(2)) is not None:
            chunks.append(part)
        assert [len(x) for x in chunks]==[2,2,1]
        assert [row for x in chunks for row in x]==rows
        assert sum(len(row) for row in rows)==sum(x.nbytes for x in chunks)
        for x in chunks:x.release()
    finally:
        d.join()
        t.join()
    assert sum(counts)==len(blob)
    print('separate writer',len(counts),'writes, lines',list(map(len,rows)),'→ 2/2/1, byte equality')
if __name__=='__main__':
    assert __debug__
    crate(Path(sys.argv[1]))
    example()
    single()
    split_line()
