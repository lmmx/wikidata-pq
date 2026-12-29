"""Test local splicing by standard-library bzip2, hash the output independently
and compare each decompressed line and each purportedly kept block."""
import bz2, hashlib, sys, json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'bench/full'))
from splice import plan,splice

def tags(p):
    with bz2.open(p,'rb') as z:
        assert z.readline()==b'[\n'
        ids={}
        for row in z:
            if row==b']\n':break
            raw=row.rstrip(b',\n')
            q=int(json.loads(raw)['id'][1:])
            assert q not in ids
            ids[q]=hashlib.sha256(raw).digest()
        assert row==b']\n' and not z.read()
    return ids

def scan(data,end=False):
    # An intentionally slow oracle for the small test files. No reuse of
    # splice.find, bits or blocks. Prefixing one byte keeps leading zeros.
    stream=bin(int.from_bytes(b'\x01'+data,'big'))[3:]
    markers=[match.start() for match in re.finditer(format(0x314159265359,'048b'),stream)]
    if end:
        j=stream.rfind(format(0x177245385090,'048b'))
        assert j>markers[-1]
        markers.append(j)
    return [(b-a,hashlib.sha256(stream[a:b].encode()).digest()) for a,b in zip(markers,markers[1:])]

def check(p):
    size=p.stat().st_size
    inp=tags(p)
    assert sorted(inp)==list(range(1,50001))
    for args in ((None,2,1.),(None,4,9.),(size/1e9,None,None)):
        try:plan(size,*args)
        except AssertionError:pass
        else:raise AssertionError('unexpected acceptance')
    print('1.00 MB windows, overlapping windows and full-size prefix rejected')
    with TemporaryDirectory() as d:
        for args in ((.006,None,None),(None,2,6.)):
            label,ranges=plan(size,*args)
            out=Path(d)/label
            meta=splice(out,ranges,None,p)
            result=out.read_bytes()
            assert meta['bytes']==len(result) and meta['sha256']==hashlib.sha256(result).hexdigest()
            assert not out.with_name(out.name+'.part').exists()
            pick=tags(out)
            ids=list(pick)
            assert ids==sorted(ids) and all(inp[q]==h for q,h in pick.items())
            cuts=[i for i in range(1,len(ids)) if ids[i]!=ids[i-1]+1]
            assert len(cuts)==len(ranges)-1
            if args[0]:assert ids[0]==1
            # On these short lines the first nonzero-offset block
            # already contains a newline. Four tail blocks are withheld.
            # Re-encoding an unaltered block can reproduce the input bits.
            # Count deliberate copying separately from that coincidence.
            archive=p.read_bytes()
            spans=[scan(archive[a:b]) for a,b in ranges]
            result_blocks=scan(result,True)
            kept=[s[int(a>0):-4] for s,(a,b) in zip(spans,ranges)]
            position=0
            for run in kept:
                i=result_blocks.index(run[0],position)
                assert result_blocks[i:i+len(run)]==run
                position=i+len(run)
            assert sum(map(len,kept))==meta['blocks_kept']>0
            assert sum(n for s in kept for n,_ in s)//8==meta['blocks_kept_bytes']
            assert len(result_blocks)==meta['blocks_reencoded']+meta['blocks_kept']
            same=set(result_blocks).intersection(t for seq in spans for t in seq)
            print('matching original blocks incl. any re-encoded identically',len(same))
            print(label,[(ids[a],ids[b-1]) for a,b in zip([0]+cuts,cuts+[len(ids)])],
                  len(ids),'exact lines,',meta['blocks_kept'],'bit-identical interior blocks,',
                  meta['blocks_reencoded'],'re-encoded,',round(meta['blocks_reencoded_bytes']/len(result)*100,2),'% by output bytes')
if __name__=='__main__':
    check(Path(sys.argv[1]))
