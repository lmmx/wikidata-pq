"""Local rendering only. Never navigate to a public site with this helper."""
import sys,os
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch
from contextlib import contextmanager
from playwright.sync_api import Browser,BrowserType
ROOT=Path(__file__).resolve().parents[3]
real_context=Browser.new_context
real_launch=BrowserType.launch
def launch(self,*args,**kwargs):
    kwargs['args']=[*kwargs.get('args',[]),'--disable-background-networking','--disable-sync',
                    '--disable-component-update','--disable-features=MediaRouter',
                    '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1']
    return real_launch(self,*args,**kwargs)
outbound=set()
def intercept(route):
    url=urlsplit(route.request.url)
    if url.hostname in ['127.0.0.1','localhost'] and url.scheme=='http':
        return route.continue_()
    outbound.add((url.hostname,route.request.resource_type))
    if url.hostname=='api.github.com':
        return route.fulfill(status=200,json={'stargazers_count':0,'forks_count':0})
    if 'mermaid' in url.path and url.hostname in ('unpkg.com','cdn.jsdelivr.net') and os.environ.get('MERMAID_LOCAL'):
        return route.fulfill(status=200,path=os.environ['MERMAID_LOCAL'],content_type='text/javascript')
    if route.request.resource_type=='stylesheet':
        return route.fulfill(status=200,body='',content_type='text/css')
    return route.fulfill(status=204,body='')
def context(self,*args,**kwargs):
    c=real_context(self,*args,**kwargs,service_workers='block')
    c.route('**/*',intercept)
    return c
@contextmanager
def isolated():
    with patch.object(Browser,'new_context',context),patch.object(BrowserType,'launch',launch):
        yield
    print('Intercepted locally instead of going out:',sorted(outbound))
if __name__=='__main__':
    assert '--url' not in sys.argv
    sys.path.insert(0,str(ROOT/'scripts'))
    import check_bench_history
    with isolated():check_bench_history.main()
