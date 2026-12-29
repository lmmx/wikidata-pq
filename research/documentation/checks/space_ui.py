"""Test existing and proposed copy using headless Chromium and wholly synthetic responses.
No server, real browser profile, Hub or Wikidata. Bundle pinned modules locally first.
"""
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from playwright.sync_api import sync_playwright,expect
import sys,re,os,shutil,json,subprocess
from propose import help_text
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
source=Path(sys.argv[1]).resolve()/'sae/output/fixture/publish'
mods=Path(sys.argv[2]).resolve()
domain='https://fixture.invalid/'
runs=[dict(run=r,groups=[8,8,16,32],alpha=.75,k=4,samples=52000) for r in ('earlier','fixture')]
reader=(ROOT/'space/data.js').read_text()
edited=help_text(['help_sae']).edits['space/data.js']
def canonical(js):
    return subprocess.run([str(mods/'node_modules/.bin/esbuild'),'--loader=js','--format=esm','--minify','--legal-comments=none'],input=js,text=True,capture_output=True,check=True).stdout
assert canonical(reader)==canonical(edited)
def check(browser,version,width,metadata=False):
    draft=version=='draft'
    content=((HERE/'drafts' if draft else ROOT)/'space/index.html').read_text()
    records=json.loads(((HERE/'drafts' if draft else ROOT)/'sae/runs.json').read_text()) if metadata else runs
    errors=[]
    ctx=browser.new_context(viewport={'width':width,'height':900},service_workers='block')
    page=ctx.new_page()
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_default_timeout(7000)
    fetches,attempts=[],[]
    def handle(route):
        url=route.request.url
        parsed=urlparse(url)
        p=parsed.path
        q=parse_qs(parsed.query)
        h={'access-control-allow-origin':'*','access-control-expose-headers':'content-range,content-length'}
        def reply(x):
            route.fulfill(status=200,headers=h,content_type='application/json',body=json.dumps(x))
        if url.startswith(domain):
            if p=='/data.js':route.fulfill(body=edited if draft else reader,content_type='text/javascript')
            elif p=='/':route.fulfill(body=content,content_type='text/html')
            else:route.fulfill(status=204)
        elif parsed.hostname=='cdn.jsdelivr.net':
            m=re.fullmatch(r'/npm/(hyparquet|hyparquet-compressors)@(1.31.2|1.1.2)/\+esm',p)
            assert m,p
            route.fulfill(path=mods/(m[1]+'.js'),content_type='text/javascript',headers=h)
        elif parsed.hostname=='huggingface.co':
            assert '/resolve/main/' in p
            if p.endswith('/runs.json'):return reply(records)
            if metadata:
                assert p.split('/')[-2] in ('v0','v1')
                return  # leave all data requests pending until we close the metadata-only context
            name=p.split('/')[-1]
            assert p.split('/')[-2] in ('earlier','fixture')
            raw=(source/name).read_bytes()
            a,b=route.request.headers['range'][6:].split('-')
            start=int(a) if a else max(0,len(raw)-int(b))
            end=int(b)+1 if a else len(raw)
            fetches.append((name,start,end))
            route.fulfill(status=206,headers=h|{'content-range':f'bytes {start}-{end-1}/{len(raw)}'},body=raw[start:end],content_type='application/octet-stream')
        elif parsed.hostname=='www.wikidata.org':
            if q['action']==['query']:
                return reply({'query':{'searchinfo':{'totalhits':1},'search':[{'title':'Q13'}]}})
            ids=q['ids'][0].split('|')
            if q['props'][0]=='claims' and len(ids)>1:attempts.extend(ids)
            names={'P31':'instance of','Q9001':'Test class'}
            claim={'rank':'normal','mainsnak':{'datavalue':{'value':{'id':'Q9001'}}}}
            return reply({'entities':{i:{'claims':{'P31':[claim]},'labels':{'en':{'value':names.get(i,'Live label '+i)}},'descriptions':{'en':{'value':'test description'}}} for i in ids}})
        else:
            errors.append('blocked unexpected request')
            route.abort()
    ctx.route('**/*',handle)
    def visible(sel):page.locator(sel).first.wait_for(state='visible')
    def enter(s):
        page.fill('#q',s)
        visible('#suggest button')
        page.locator('#q').press('Enter')
    try:
        if metadata:
            for suffix,i in [('',1),('?run=v0',0)]:
                page.goto(domain+suffix,wait_until='domcontentloaded')
                visible('#runs')
                assert page.locator('#run').input_value()==records[i]['run']
                assert page.locator('#run-note').get_attribute('title')==records[i]['note']
                note=page.locator('#run-note').inner_text()
                assert '2026-05-07' in note and 'items^'+str(records[i]['alpha']) in note and str(100*(1+i))+'M' in note
                assert ('target draws' in note)==draft
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            assert not errors,errors
            print(version,width,'real runs.json. v1 default, v0 query. Date fallback, alpha, targets, tooltip. No published data read.')
            return
        page.goto(domain+'?run=unknown')
        visible('.grid .feat')
        assert page.locator('.grid .feat').count()==8
        assert page.locator('#run').input_value()=='fixture'
        if draft:assert 'first 8' in page.locator('#view h3').first.inner_text()
        page.locator('details.how summary').click()
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.locator('#use-aliases').check()
        enter('Spectral')
        visible('#neighbours .sim')
        assert page.url.endswith('#item=Q846780')
        assert page.locator('#same-kind').is_checked()
        assert page.locator('#neighbours .row:not(.head-row):not(.other)').count()==40
        # The seed on this fixture has <=8 features. All eligible Q ids have the same kind.
        # Compare to the CLI's unquantised best match including display precision.
        cli=(source.parent/'neighbours_Q846780.stdout').read_text()
        top=max(float(x) for x in re.findall(r'^│ Q\d+[^┆]+┆[^┆]+┆ ([0-9.]+)',cli,re.M))
        shown=float(page.locator('.sim').first.inner_text())
        assert abs(top-shown)<0.0056,(top,shown)
        page.locator('#same-kind').uncheck()
        visible('#linked a.v')
        page.locator('#linked a.v').first.click()
        page.locator('.vmenu [data-act=pin]').click()
        visible('#pin-note')
        assert len(attempts)==200,len(attempts)
        if draft:assert 'requested' in page.inner_text('#pin-note')
        page.locator('[data-unpin]').click()
        page.locator('#linked a.v').first.click()
        page.locator('a[href^="#with="]').click()
        visible('.withlist a')
        if draft:assert '1,000' in page.inner_text('#view')
        page.locator('#run').select_option('earlier')
        page.wait_for_url('**?run=earlier#with=P31=Q9001')
        visible('.withlist a')
        enter('Q846780')
        visible('#neighbours .sim')
        assert not page.locator('#same-kind').is_checked()
        page.locator('#what .feat:visible').first.click()
        visible('#strongest a')
        if draft:assert 'decoder weights' in page.inner_text('#view')
        enter('Thin case')
        visible('#u-name')
        if draft:assert 'No code found' in page.inner_text('#view')
        else:assert 'fewer than two' in page.inner_text('#view')
        enter('Q9001')
        visible('#u-under .row')
        assert page.locator('#u-under .row').count()==200
        assert not errors,errors
        assert len(set(p[0] for p in fetches))==6
        print(version,width,'home, alias, item, 40 rows, 200 pin candidates, live-search stub, run switch, remembered kind, feature, no code, 200 member rows, six Parquet tables')
    except Exception:
        print(page.url,page.inner_text('body')[:500],errors,file=sys.stderr)
        raise
    finally:ctx.close()
with sync_playwright() as pw:
    b=pw.chromium.launch(executable_path=shutil.which('chromium'),headless=True,args=['--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND'])
    print('Chromium',b.version,'all responses substituted locally')
    check(b,'base',1366)
    check(b,'draft',1366)
    check(b,'draft',390)
    check(b,'base',1366,True)
    check(b,'draft',390,True)
    b.close()
