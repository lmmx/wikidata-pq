"""Check two pre-built directory-URL sites. No HTTP. Verify the export separately."""
from bs4 import BeautifulSoup as Soup
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin,urlsplit,unquote
from markdown_it import MarkdownIt
import sys,re,json
from inventory import HERE,ROOT
base="https://lmmx.github.io/wikidata-pq/"
def pages(d):
    return sorted(p.relative_to(d).as_posix()[:-len('index.html')] for p in d.rglob('index.html'))
def links(raw):
    for t in MarkdownIt().enable('table').parse(raw):
        if t.type=='inline':
            for c in t.children:
                if c.type=='link_open':yield c.attrGet('href')
def audit(d,source,baseline=None):
    counts=Counter()
    issues=set()
    paths=pages(d)
    print('pages',len(paths))
    assert len(paths)==26
    if baseline:assert sorted(baseline)==paths
    headings={}
    ids={}
    html={}
    for rel in paths:
        p=d/rel/'index.html'
        s=Soup(p.read_text(),'html.parser')
        html[rel]=s
        assert s.find('link',rel='canonical')['href']==base+rel
        assert len(s.select('article h1'))==1
        hs=[h['id'] for h in s.select('article :is(h1,h2,h3,h4,h5,h6)[id]')]
        headings[rel]=set(hs)
        assert len(hs)==len(set(hs))
        idlist=[t['id'] for t in s.select('[id]')]
        ids[rel]=set(idlist)
        for i,n in Counter(idlist).items():
            if n>1:issues.add((rel,'duplicate id',i))
        if baseline:
            for k in sorted(baseline[rel]-ids[rel]):
                issues.add((rel,'missing original heading',k))
        a=s.article
        counts['headings']+=len(hs)
        counts['tables']+=len(a.select('table'))
        counts['pre']+=len(a.select('pre'))
        counts['mermaid']+=len(a.select('pre.mermaid'))
        raw=source/(rel+'index.md')
        if not raw.exists():raw=source/(rel.rstrip('/')+'.md')
        md=raw.read_text()
        assert '```' not in a.get_text()
        nf=len(re.findall('^```[^`]*?$',md,re.M))
        assert nf%2==0 and nf//2<=len(a.select('pre')),(rel,nf,len(a.select('pre')))
        for t in a.select('table'):
            n=len(t.select('thead th'))
            assert n>0 and len(t.select('tbody tr'))>0
            for tr in t.select('tbody tr'):
                assert len(tr.select('td'))==n
        if '??? info "Documented against"' in md:
            assert a.select('details table') and 'Documented against' in a.get_text(),rel
            counts['stamp']+=1
    def check(page,url,kind):
        full=urljoin(base+page,url)
        if not full.startswith(base):
            if urlsplit(full).netloc==urlsplit(base).netloc:
                issues.add((page,"outside site",url))
            counts['offsite']+=1
            return
        path=urlsplit(full[len(base):])
        dest=unquote(path.path)
        if len(dest) and not dest.endswith('/') and (d/dest).is_dir():dest+='/'
        if dest in ids:dest+='index.html'
        counts[kind]+=1
        if not (d/dest).is_file():issues.add((page,"missing target",dest))
        elif path.fragment and dest.endswith(('index.html','index.md')):
            counts['fragment']+=1
            if unquote(path.fragment) not in ids[dest.rsplit('index.',1)[0]]:
                issues.add((page,"missing fragment",url))
    for rel,s in html.items():
        for tag in s.select('a[href], link[href], script[src], img[src], [data-src]'):
            for attr in ['href','src','data-src']:
                if tag.has_attr(attr):check(rel,tag[attr],'html')
    search=json.load(open(d/'search/search_index.json'))['docs']
    for entry in search:
        check('',entry['location'],'search')
    assert {e['location'] for e in search if '#' not in e['location']}==set(paths)
    sm=(d/'sitemap.xml').read_text()
    assert set(re.findall(r'<loc>(.+?)</loc>',sm))=={base+p for p in paths}
    exported={t.relative_to(d).as_posix() for t in d.rglob('*.md')}
    need={r+'index.md' for r in paths}
    index=(d/'llms.txt').read_text()
    full=(d/'llms-full.txt').read_text()
    urls=list(links(index))
    assert len(urls)==len(set(urls))
    for url in urls:check('',url,'index')
    assert set(x.removeprefix(base) for x in urls)==exported
    for t in need-exported:issues.add((t,'missing text edition',''))
    for t in exported:
        raw=(d/t).read_text().strip()
        if raw not in full:issues.add((t,'missing full text',''))
        if "Loading the benchmark history" in raw:issues.add((t,'waiting for JS',''))
        for url in links(raw):check(t,url,'text')
    for url in links(full):
        if not url.startswith('https://') and not url.startswith('http://'):
            issues.add(('llms-full.txt','relative link',url))
        check('llms-full.txt',url,'full')
    print('exported',len(exported),'counts',dict(sorted(counts.items())))
    print('issues',len(issues))
    for r in sorted(issues):print(*r)
    if baseline:assert not issues
    return headings
if __name__=='__main__':
    original,overlay=map(Path,sys.argv[1:])
    print('baseline')
    old=audit(original,ROOT/'docs')
    print('proposed')
    audit(overlay,HERE/'drafts/docs',old)
