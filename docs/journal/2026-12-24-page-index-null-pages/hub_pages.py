"""hub_pages.py OUT.jsonl REV TABLE...: check_page_index.py over published files, by anonymous range reads of
each file's footer and page indexes (GET alone, no token). A page is read only to confirm one marked null
that holds values, or one the page index cannot tell; every such read is recorded. Resumes."""
import sys,json,time,threading,struct; sys.path[:0]=['/home/user/wikidata-pq/scripts','/home/user/wikidata-pq/src']
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import httpx, check_page_index as cpi
H='https://huggingface.co'; out=Path(sys.argv[1]); rev=sys.argv[2]
cl=httpx.Client(headers={'User-Agent':'dataset-check/0.1'},timeout=60,limits=httpx.Limits(max_connections=16)); lock=threading.Lock(); pause=[0.0]; N={'requests':0,'bytes':0}
def get(url,**h):
    for k in range(8):
        time.sleep(max(0,pause[0]-time.time()))
        try: r=cl.get(url,headers=h)
        except httpx.TransportError: time.sleep(2**k); continue
        with lock: N['requests']+=1; N['bytes']+=len(r.content) if r.status_code<300 else 0
        if r.status_code==429:
            try: w=int(r.headers.get('ratelimit','').split('t=')[1])
            except (IndexError,ValueError): w=60
            pause[0]=time.time()+w+2; continue
        if r.status_code>=500: time.sleep(2**k); continue
        return r
    raise OSError('gave up: '+url[:120])
def files(repo,sha):
    u=f'{H}/api/datasets/{repo}/tree/{sha}?recursive=true&limit=1000'
    while u:
        r=get(u); r.raise_for_status(); yield from ((x['path'],x['size']) for x in r.json() if x['path'].endswith('.parquet')); u=r.links.get('next',{}).get('url')
def one(repo,sha,path,size,levels):
    link=f'{H}/datasets/{repo}/resolve/{sha}/{quote(path)}'; cdn=[None]; got=[]; data=[0,0]
    def fetch(a,n):
        for k in range(4):
            if cdn[0] is None:
                r=get(link,Range=f'bytes={a}-{a+n-1}')
                if r.status_code in(301,302,307,308): cdn[0]=str(httpx.URL(link).join(r.headers['location'])); continue
            else:
                r=get(cdn[0],Range=f'bytes={a}-{a+n-1}')
                if r.status_code==403: cdn[0]=None; continue
            if r.status_code!=206 or len(r.content)!=n: raise OSError(f'{r.status_code}, {len(r.content)} bytes of {n}')
            return r.content
        raise OSError('no answer')
    a=max(0,size-(1<<16)); tail=fetch(a,size-a); n=struct.unpack('<I',tail[-8:-4])[0]+8
    if n>size-a: tail=fetch(size-n,n-(size-a))+tail; a=size-n
    foot=cpi._struct(tail[-n:-8]); at=[c[k] for g in foot.get(4,[]) for c in g[1] for k in (4,6) if k in c]
    if at and min(at)<a: tail=fetch(min(at),a-min(at))+tail; a=min(at)
    def read(o,m):
        if o>=a: return tail[o-a:o-a+m]
        data[0]+=1; data[1]+=m; return fetch(o,m)
    r=cpi.check(read,size,False)
    if r.wrong: r=cpi.check(read,size,True)  # (confirmed by its pages)
    return dict(repo=repo,sha=sha,file=path,size=size,created_by=r.created_by,rows=r.rows,**r.n,wrong=[vars(w) for w in r.wrong],unknown=r.unknown,data_reads=data[0],data_bytes=data[1])
done={(d['repo'],d['sha'],d['file']) for d in map(json.loads,open(out))} if out.exists() else set()
for t in sys.argv[3:]:
    repo='permutans/wikidata-'+t; r=get(f'{H}/api/datasets/{repo}/refs')
    if r.status_code!=200: print(repo,'not readable anonymously:',r.status_code,flush=True); continue
    sha=next((x['targetCommit'] for k in('branches','tags') for x in r.json()[k] if x['name']==rev),None)
    if not sha: print(repo,'no',rev,flush=True); continue
    fs=[f for f in files(repo,sha) if (repo,sha,f[0]) not in done]; t0=time.time(); bad=0
    def job(f):
        try: return one(repo,sha,*f,None)
        except Exception as e: return e
    with ThreadPoolExecutor(12) as ex, open(out,'a') as o:
        for f,d in zip(fs,ex.map(job,fs)):
            if isinstance(d,Exception): bad+=1; print('FAILED',repo,f[0],repr(d)[:200],flush=True)
            else: o.write(json.dumps(d)+'\n'); o.flush()
    print(repo,sha[:8],len(fs),'files',bad,'failed',round(time.time()-t0),'s',dict(N),flush=True)
