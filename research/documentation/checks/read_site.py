"""Navigate a built site in an isolated Chromium. Check that wide code can be read and that the dependency diagram renders."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
from isolated_browser import isolated
import os,shutil,sys
prefix='/wikidata-pq/'
@contextmanager
def live(root):
    class Local(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs,directory=root)
        def log_message(self,*a):pass
        def do_GET(self):
            if not self.path.startswith(prefix):return self.send_error(404)
            self.path='/'+self.path[len(prefix):]
            return super().do_GET()
    with ThreadingHTTPServer(('127.0.0.1',0),Local) as http:
        t=Thread(target=http.serve_forever,daemon=True)
        t.start()
        try:yield 'http://127.0.0.1:'+str(http.server_port)+prefix
        finally:
            http.shutdown()
            t.join()
# Keep the page readable without having to pan the entire document. Check containers
# separately: a long pre or reference table should scroll within its own wrapper.
layout=r"""() => {
 const issues=[],counts=[0,0]
 const width=window.innerWidth
 if(document.documentElement.scrollWidth>width+1)issues.push('page '+document.documentElement.scrollWidth)
 const article=document.querySelector('article')
 for(const el of article.querySelectorAll('h1,h2,h3,p,li,pre,table')) {
    if(!el.offsetWidth)continue
    const r=el.getBoundingClientRect()
    const isCode=el.tagName==='PRE'
    let scroll=null
    for(let p=isCode? el.querySelector("code")||el:el;p&&p!==article.parentElement;p=p.parentElement){
       const style=getComputedStyle(p)
       if(p.scrollWidth>p.clientWidth+2&&['auto','scroll'].includes(style.overflowX)){
           if(p.getBoundingClientRect().right<=width+1) {scroll=p;break}
       }
    }
    if(scroll){
       const x=scroll.scrollLeft
       scroll.scrollLeft=scroll.scrollWidth
       if(scroll.scrollLeft+scroll.clientWidth<scroll.scrollWidth-1)issues.push('cannot pan '+el.innerText.slice(0,50))
       counts[isCode?0:1]++
       scroll.scrollLeft=x
    } else if(r.right>width+2||r.left<-1||(el.scrollWidth>el.clientWidth+2&&el.tagName==='PRE')){
       issues.push([el.tagName,Math.round(r.left),Math.round(r.right),el.innerText.slice(0,45)])
    }
 }
 return {issues,counts}
}"""
def capture(page,url,output,width):
    page.locator('article h1').wait_for()
    if url=='':
        svg=page.locator('article div.mermaid')
        svg.wait_for(state='attached')
        summary=svg.evaluate(r"""host=>{const el=window.diagrams.get(host).querySelector("svg");return ({
          nodes:[...el.querySelectorAll('g.node')].map(g=>g.textContent.trim()),
          edges:[...el.querySelectorAll('.edgePaths path')].map(g=>g.id.replace(/^__mermaid_\d+-/,"")),
          width:el.clientWidth, height:el.clientHeight,
          font:Math.round(parseFloat(getComputedStyle(el.querySelector('.nodeLabel')).fontSize)*el.getScreenCTM().a)
        })}""")
        print('mermaid',width,summary)
        assert len(summary['nodes'])==6 and len(summary['edges'])==6
        assert {e.rsplit('_',1)[0] for e in summary['edges']}=={
            'L_D_S','L_S_M','L_S_A','L_M_F','L_A_F','L_F_P'}
        assert summary['font']>=12
        text=page.locator('article pre code').first.text_content().splitlines()
        assert [[l[i] for i in (23,30)] for l in text[2:]]==[list(x) for x in ('●·','·●','●●','●●')]
        svg.screenshot(path=output/f'mermaid-{width}.png')
    elif url=='guide/bench-history/':
        page.locator('#bench-hero svg polyline').first.wait_for(state='attached')
    page.evaluate("document.querySelectorAll('article details').forEach(e=>e.open=true)")
    return page.evaluate(layout)
def review(browser,base,urls,width,output,sitemap):
    context=browser.new_context(viewport={'width':width,'height':900})
    page=context.new_page()
    # Material inserts Mermaid into a closed shadow root. Log only the rendered
    # diagram roots, leaving the mode and all layout and painting unmodified.
    page.add_init_script("""window.diagrams=new WeakMap()
        const attach=Element.prototype.attachShadow
        Element.prototype.attachShadow=function(options) {
          const root=attach.call(this,options)
          if(this.matches('div.mermaid'))window.diagrams.set(this,root)
          return root
        }""")
    page.set_default_timeout(18000)
    failed=[]
    page.on('pageerror',lambda e:failed.append(('page',str(e)[:160])))
    page.on('response',lambda r:failed.append((urlparse(r.url).path,r.status)) if r.status>=400 else None)
    counts=[0,0]
    problem=[]
    for url in urls:
        assert page.goto(base+url,wait_until='load').status==200
        result=capture(page,url,output,width)
        counts=[x+y for x,y in zip(counts,result['counts'],strict=True)]
        if result['issues']:problem.append((url,result['issues'][:3]))
    print(width,'page visits',len(urls),'scrollable code and other contents',*counts,'issues',problem[:12])
    # Material's map of eligible links retains the sitemap's port. For just the
    # instant-navigation test, serve the canonical URLs at our temporary origin.
    page.route('**/sitemap.xml',lambda r:r.fulfill(content_type='application/xml',
       body=sitemap.replace('https://lmmx.github.io/wikidata-pq/',base)))
    # Select real anchors for the history page and leave it using instant navigation.
    with page.expect_response('**/sitemap.xml') as sitemap_reply:
        page.goto(base+'guide/',wait_until='load')
    sitemap_reply.value.finished()
    page.evaluate('window.demoSentinel=17')
    page.locator('article a[href$="bench-history/"]').first.click()
    page.wait_for_url(base+'guide/bench-history/')
    page.locator('#bench-hero svg polyline').first.wait_for(state='attached')
    page.locator('article a[href$="performance/"]').first.click()
    page.wait_for_url(base+'guide/performance/')
    page.locator('#a-change-we-can-follow-through-the-figures').wait_for()
    page.go_back()
    page.locator('#bench-hero svg polyline').first.wait_for(state='attached')
    assert page.evaluate('window.demoSentinel')==17
    print(width,'instant navigation ↔ dashboard, failed assets or unhandled exceptions',failed[:4])
    context.close()
    return problem+failed
def main(root,output):
    output.mkdir(parents=True,exist_ok=True)
    assert Path(os.environ['MERMAID_LOCAL']).is_file()
    urls=sorted(p.relative_to(root).as_posix()[:-len('index.html')] for p in root.rglob('index.html'))
    assert len(urls)==26
    with live(root) as base,isolated(),sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which('chromium'),headless=True)
        print('Chromium',browser.version)
        problems=[]
        for w in (390,1366):problems+=review(browser,base,urls,w,output,(root/"sitemap.xml").read_text())
        browser.close()
    assert not problems
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
