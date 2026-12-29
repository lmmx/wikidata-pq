"""Use MarkdownIt and github-slugger for links at target paths. No external requests."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit,unquote
from markdown_it import MarkdownIt
from bs4 import BeautifulSoup as Soup
from inventory import BASE,ROOT,HERE,git,scope
import csv,json,re,subprocess,posixpath,sys
D=HERE/'drafts'
BROWSABLE={'hub','generated','repository','demo','measurement','site'}
with (HERE/'evidence/cap-history.tsv').open() as fp:
    CAP={r['ref']:r['cap_blob'] for r in csv.DictReader(fp,delimiter='\t')}
REPO='/lmmx/wikidata-pq/'
BENCH='f971eace9367b8917690d111225435b4c65ddea3'
DATA='e8c97e1d2b5f66c296e1b880deb66d31b4aeb006'
def tracked(s):
    return scope(s) in BROWSABLE or s.startswith(('docs/ops/','docs/pyarrow_bug_report/'))
def parser():
    return MarkdownIt('commonmark').enable(['strikethrough','table'])
@lru_cache(None)
def read(path,draft):
    f=D/path
    if not draft or not f.exists():f=ROOT/path
    raw=f.read_text()
    body=raw.split('\n---\n',1)[1] if raw.startswith('---\n') and '\n---\n' in raw else raw
    links=[];heads=[];anchors=set()
    def linktags(markup):
        h=Soup(markup,'html.parser')
        for t in h.select('a[href], img[src]'):
            links.append(t.get('href',t.get('src')))
        for t in h.select('[id],a[name]'):anchors.add(t.get('id',t.get('name')))
    if path.endswith('.html'):linktags(body)
    else:
        tokens=parser().parse(body)
        for j,t in enumerate(tokens):
            if t.type=='heading_open':
                heads.append(''.join(x.content for x in tokens[j+1].children
                                      if x.type in ('text','code_inline')))
            if t.type=='html_block':linktags(t.content)
            if t.type=='inline':
                for x in t.children:
                    if x.type=='link_open':links.append(x.attrGet('href'))
                    if x.type=='image':links.append(x.attrGet('src'))
                    if x.type=='html_inline':linktags(x.content)
    return heads,anchors,links
def slugger(batch,path):
    script="""import Slugger from '"""+path.as_uri()+"""'
        import {readFileSync} from 'node:fs'
        console.log(JSON.stringify(JSON.parse(readFileSync(0,'utf8')).map(
          a=>{let s=new Slugger();return a.map(v=>s.slug(v))})))"""
    out=subprocess.check_output(['node','--input-type=module','-e',script],input=json.dumps(batch).encode())
    return json.loads(out)
def on_disk(target,draft):
    ds=D/target
    return ds if draft and ds.exists() else ROOT/target
def check(root,files,gfm,draft):
    issues=[];counts=Counter()
    for path in files:
        for url in read(path,draft)[2]:
            p=urlsplit(url)
            dest=unquote(p.path)
            fragment=unquote(p.fragment)
            rev=''
            if p.netloc or p.scheme:
                if p.hostname=='github.com' and dest.startswith(REPO) and dest.split('/')[3] in ('blob','tree'):
                    m=dest.split('/',5)
                    rev=m[4]
                    dest=m[5] if len(m)>5 else ''
                    if rev in ('master','main'):rev=''
                    counts['hosting']+=1
                else:
                    counts['outside paths']+=1
                    continue
            else:
                dest=posixpath.normpath(posixpath.join(posixpath.dirname(path),dest)) if dest else path
                counts['relative']+=1
            if dest.startswith(('../','/')):
                issues.append((path,'outside repo',url));continue
            if not rev:
                item=on_disk(dest,draft)
                exists=item.exists()
            elif rev in CAP and dest=='bench/bz2cap.sh':
                item=root/'sources'/rev/dest
                exists=item.exists() and git('hash-object',str(item)).decode().strip()==CAP[rev]
                counts['PR-only blobs']+=1
            elif rev in ('bench-results',BENCH):
                item=root/'results'/dest
                exists=item.exists()
            elif rev in ('bench-data',DATA):
                item=root/'benchdata'/dest
                exists=item.exists()
            else:
                assert re.fullmatch(r'[a-f0-9]{7,40}',rev)
                exists=subprocess.run(['git','cat-file','-e',f'{rev}:{dest}'],cwd=ROOT,stderr=subprocess.DEVNULL).returncode==0
            if not exists:
                issues.append((path,'missing',url));continue
            if not fragment:continue
            counts['fragments']+=1
            if rev:
                l=re.fullmatch(r'L(\d+)(?:-L(\d+))?',fragment)
                assert l and 1<=int(l[1])<=int(l[2] or l[1])<=len(git('show',f'{rev}:{dest}').splitlines())
                continue
            if item.is_dir():dest=posixpath.join(dest,'README.md')
            if fragment not in gfm[dest,draft]:
                issues.append((path,'fragment',url))
    print('proposed' if draft else 'original','files',len(files),dict(sorted(counts.items())),'issues',len(issues))
    for row in issues:print(*row)
    return issues
def main(scratch):
    files=[x for x in git('ls-tree','-r','--name-only',BASE).decode().splitlines() if x.endswith(('.md','.html'))]
    docs=[s for s in files if tracked(s)]
    overlay=sorted(set(docs)|{p.relative_to(D).as_posix() for p in D.rglob('*') if p.suffix in ('.md','.html')})
    keys=[(p,draft) for draft,paths in enumerate([docs,overlay]) for p in paths]
    sets=slugger([read(*k)[0] for k in keys],scratch/'gfm/node_modules/github-slugger/index.js')
    gfm={key:set(slugs)|read(*key)[1] for key,slugs in zip(keys,sets,strict=True)}
    check(scratch,docs,gfm,0)
    issues=check(scratch,overlay,gfm,1)
    old=0;removed=0
    for p in docs:
        if scope(p) not in ('measurement','repository','demo') or p.endswith('.html'):continue
        old+=len(gfm[p,0])
        gap=gfm[p,0]-gfm[p,1]
        if gap:
            removed+=len(gap)
            print('changed bookmarks',p,sorted(gap))
    print('incoming non-site anchors retained',old-removed,'of',old)
    assert not issues and removed==0
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
