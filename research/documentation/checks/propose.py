"""Describe copy changes in memory against the base. No writes to the checkout.
The distribution builder calls these routines to create optional review patches.
"""
from pathlib import Path
import ast, csv, difflib, importlib,io, re, sys, textwrap, tokenize
from inventory import BASE,HERE,ROOT,git
sys.path.insert(0,str(HERE/'fragments'))
@__import__('functools').lru_cache(maxsize=None)
def original(path):
    assert path!='src/wikidata/hub.py' and '..' not in Path(path).parts
    s=git('show',BASE+':'+path).decode()
    assert (ROOT/path).read_bytes()==s.encode(),path
    return s
def tree(path,text):
    return ast.parse(text,filename=path)
def find_doc(path,s,symbol):
    n=tree(path,s)
    if symbol:
        for k in symbol.split('.'):
            found=[x for x in n.body if getattr(x,'name',None)==k]
            assert len(found)==1,(path,symbol)
            n=found[0]
    assert ast.get_docstring(n) is not None,(path,symbol)
    return n.body[0].value
def show_doc(s,sym,col):
    t=textwrap.dedent(s).strip('\n').replace(chr(92),chr(92)*2)
    if not sym:
        return '"""'+t+'\n"""'
    if len(t.splitlines())==1:
        return '"""'+t+'"""'
    return '"""'+textwrap.indent(t,' '*col).lstrip()+'\n'+' '*col+'"""'
def without_docs(path,s,helps=()):
    t=tree(path,s)
    for x in ast.walk(t):
        if isinstance(x,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and ast.get_docstring(x) is not None:
            del x.body[0]
    seen=set()
    for x in ast.walk(t):
        if not (isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='add_argument'):continue
        if x.args and isinstance(x.args[0],ast.Constant) and x.args[0].value in helps:
            flag=x.args[0].value
            k,=[a.value for a in x.keywords if a.arg=='help']
            assert flag not in seen
            if isinstance(k,ast.JoinedStr):
                # Restrict the change to the literal part of this f-string.
                assert flag=='--disk-factor'
                assert ast.get_source_segment(s,k)[2:-1] in helps[flag]
                before,field,after=k.values
                assert isinstance(field,ast.FormattedValue)
                assert isinstance(before,ast.Constant) and isinstance(after,ast.Constant)
                before.value=after.value='<help>'
            else:
                assert isinstance(k,ast.Constant) and k.value in helps[flag]
                k.value='<help>'
            seen.add(flag)
    assert seen==set(helps),(seen,helps)
    return ast.dump(t)
def lines(s,lo,hi):
    assert 0<lo<=hi<=len(s.splitlines())
    return '\n'.join(s.splitlines()[lo-1:hi])
class Proposal:
    def __init__(self,start=None):
        self.start=dict(start or {})
        self.edits={}
        self.rows=[]
        self.helps={}
    def before(self,path):
        return self.start[path] if path in self.start else original(path)
    def now(self,path):
        return self.edits[path] if path in self.edits else self.before(path)
    def change(self,path,old,new,what):
        s=self.now(path)
        assert old!=new and s.count(old)==1,(path,what,s.count(old),old[:120])
        self.edits[path]=s.replace(old,new)
        self.rows.append((path,what))
    def by_line(self,path,lo,hi,new,what):
        self.change(path,lines(original(path),lo,hi),textwrap.dedent(new).strip('\n'),what)
    def doc(self,path,symbol,text):
        s=self.now(path)
        current=find_doc(path,s,symbol)
        old=ast.get_source_segment(s,current)
        new=show_doc(text,symbol,current.col_offset)
        self.change(path,old,new,symbol or 'module')
        found=find_doc(path,self.now(path),symbol)
        assert textwrap.dedent(text).strip('\n')==__import__('inspect').cleandoc(found.value),symbol
    def comments(self,path,lo,hi,text,prefix='# '):
        old=lines(original(path),lo,hi)
        assert all(l.lstrip().startswith(prefix.strip()) for l in old.splitlines() if l.strip()),(path,lo,hi)
        self.change(path,old,'\n'.join((prefix+l).rstrip() for l in textwrap.dedent(text).strip('\n').splitlines()),f'comments {lo}-{hi}')
    def arg_help(self,path,option,old,new):
        self.change(path,'"'+old+'"','"'+new+'"','help '+option)
        self.helps.setdefault(path,{})[option]=(old,new)
    def validate(self):
        for p,s in self.edits.items():
            if p.endswith('.py'):
                options=self.helps.get(p,{})
                assert without_docs(p,self.before(p),options)==without_docs(p,s,options),(p,'non-docstring change')
                compile(s,p,'exec')
            if p.endswith(('.just','.sh')) or p in ('Justfile','bench/workstation-queue.txt','bench/i9-ladder.tsv'):
                code=lambda t:[l.split('  # ',1)[0] for l in t.splitlines() if l.strip() and (not l.lstrip().startswith('#') or l.lstrip().startswith('#!'))]
                assert code(self.before(p))==code(s),p
            if p.endswith(('.rs','.js')):
                code=lambda t:[l.split('  // ',1)[0] for l in t.splitlines() if l.strip() and not l.lstrip().startswith('//')]
                assert code(self.before(p))==code(s),p
            if p=='pyproject.toml':
                import tomllib
                old,new=map(tomllib.loads,[self.before(p),s])
                old['project']['description']=new['project']['description']
                assert old==new
    def patch(self):
        return ''.join(diff(self.before(p),s,p) for p,s in sorted(self.edits.items()))
def diff(before,after,path):
    if before==after:return ''
    chunks=difflib.unified_diff(before.splitlines(True),after.splitlines(True),
        'a/'+path if before else '/dev/null','b/'+path,n=3)
    return f'diff --git a/{path} b/{path}\n'+('' if before else 'new file mode 100644\n')+''.join(
        c if c.endswith('\n') else c+'\n\\ No newline at end of file\n' for c in chunks)
def renderer():
    """Only the three coverage constants change, with their original enum keys."""
    import card_copy
    p='src/wikidata/cards.py'
    pr=Proposal()
    table={'labels':'LABEL','descriptions':'DESC','aliases':'ALIAS','claims_labels':'CLAIMS_LABELS'}
    value=(HERE/'fragments/card_copy.py').read_text().split('COVERAGE_TEXT = ',1)[1]
    for name,k in table.items():value=value.replace(f'    "{name}":',f'    Table.{k}:')
    s=original(p)
    a=s.index('COVERAGE_TEXT = ')
    b=s.index('\n\ndef _default_config',a)
    pr.change(p,s[a:b],'COVERAGE_TEXT = '+value,'coverage paragraphs')
    before,after=map(lambda x:tree(p,x),[s,pr.edits[p]])
    names={'COVERAGE_TEXT','MUL_TEXT','NO_MUL_TEXT'}
    changed=set()
    for x,y in zip(before.body,after.body,strict=True):
        if ast.dump(x)==ast.dump(y):continue
        assert isinstance(x,ast.Assign) and isinstance(y,ast.Assign)
        k=x.targets[0].id
        assert k==y.targets[0].id and k in names
        changed.add(k)
        if k!='NO_MUL_TEXT':
            assert [ast.dump(f) for f in x.value.keys]==[ast.dump(f) for f in y.value.keys]
            assert all(isinstance(f,ast.Constant) and isinstance(f.value,str) for f in y.value.values)
            assert [f.value for f in y.value.values]==list(getattr(card_copy,k).values())
        else:assert y.value.value==card_copy.NO_MUL_TEXT
    assert changed==names
    compile(pr.edits[p],p,'exec')
    return pr
def review_summary(key,a,b):
    """Permit different display literals. Leave tests, format specs, arguments,
    subscripts, dictionary keys, iteration and all numbers comparable in the AST.
    """
    if key=='render_bz2native':
        for node,unit in ((a,' MB'),(b,' MiB')):
            mark,=[x for x in ast.walk(node) if isinstance(x,ast.Call)
                  and getattr(x.func,'id',None)=='vs' and len(x.args)==4]
            assert mark.args[3].value==unit
            mark.args[3].value=' MiB'
    if key=='shape':
        # A 0.46% spill was shown as 0%. These two format strings now
        # preserve the two decimal places available in the recorded share.
        for node,label in ((a,'.0%'),(b,'.2%')):
            seen=[]
            for x in ast.walk(node):
                if isinstance(x,ast.FormattedValue) and getattr(x.value,'id',None) in ('sp','sp3'):
                    field,=x.format_spec.values
                    assert field.value==label
                    field.value='.2%'
                    seen.append(x.value.id)
            assert sorted(seen)==['sp','sp3']
    def shape(x):
        if not isinstance(x,ast.AST):return x
        if isinstance(x,ast.JoinedStr):
            return ('interpolations',tuple(shape(f) for f in x.values if isinstance(f,ast.FormattedValue)))
        if isinstance(x,ast.FormattedValue):
            if isinstance(x.value,ast.IfExp):
                return (shape(x.value),x.conversion,ast.dump(x.format_spec) if x.format_spec else None)
            return ast.dump(x)
        if isinstance(x,(ast.Subscript,ast.Compare,ast.Dict,ast.Call,ast.keyword)):
            # A call can contain an interpolated row or a label passed to append,
            # arms_row, join or missing. Only descend for those builders.
            if not isinstance(x,ast.Call):return ast.dump(x)
            if (getattr(x.func,'id','') or getattr(x.func,'attr','')) not in ('append','arms_row','join','missing'):
                return ast.dump(x)
        if isinstance(x,ast.Constant) and isinstance(x.value,str):
            if key=='SIZES':return '<unit>'
            t=x.value
            if (' ' in t or t in {'**new**','**gone**','wall','≈','≈, within noise'}) and t.strip():return '<words>'
        return type(x).__name__,tuple((k,tuple(map(shape,v)) if isinstance(v,list) else shape(v)) for k,v in ast.iter_fields(x))
    if shape(a)!=shape(b):
        def why(u,v):
            if isinstance(u,tuple) and isinstance(v,tuple) and len(u)==len(v):
                for x,y in zip(u,v,strict=True):
                    if x!=y:return why(x,y)
            return repr(u)[:130],repr(v)[:130]
        raise AssertionError((key,why(shape(a),shape(b))))

def reports(start=None):
    """Validate the optional generated-text overlay separately from help."""
    import report_copy,summary_copy
    pr=Proposal(start)
    report_copy.populate(pr)
    summary_copy.populate(pr)
    for p,s in pr.edits.items():
        compile(s,p,'exec')
        a,b=(tree(p,t) for t in (pr.before(p),s))
        targets={'bench/record.py':{'HEAD'},'bench/full/report.py':{'CI_MODEL','build','summary','compare'},
                 'bench/bz2threads.py':{'report'},
                 'bench/combine.py':set("""METRICS SIZES measured_line stages_table PHASE_SPANS render_phases
                    shape release_notes claims_notes base_notes files_notes tables_notes starts_notes
                    render_gz render_misfit render_evolve render_census render_bz2native NOT_RUN not_run
                    render_timeline render_suite render_latency_warning render_durations render_intended render
                    render_pending render_overlap render_link render_wall wall_line local_line link_line change_of
                    critical render_lost""".split())}[p]
        changed=set()
        for left,right in zip(a.body,b.body,strict=True):
            if ast.dump(left)==ast.dump(right):continue
            key=left.targets[0].id if isinstance(left,ast.Assign) else left.name
            assert key in targets,key
            changed.add(key)
            if p=='bench/combine.py':
                review_summary(key,left,right)
                continue
            for node in (left,right):
                if key=='HEAD':
                    assert isinstance(node.value,ast.Constant) and node.value.value.startswith('# Records')
                    node.value.value=''
                elif key in ('CI_MODEL','build'):
                    seen=[]
                    for d in ast.walk(node):
                        if isinstance(d,ast.Dict):
                            for k,v in zip(d.keys,d.values,strict=True):
                                if isinstance(k,ast.Constant) and k.value=='what':
                                    assert isinstance(v,ast.Constant) and isinstance(v.value,str)
                                    v.value=''
                                    seen.append(v)
                    assert len(seen)==1
                else:
                    # Keep each interpolated expression, field name, format,
                    # comparison and numerical literal in its original place.
                    for x in ast.walk(node):
                        if not isinstance(x,ast.Constant) or not isinstance(x.value,str):continue
                        if any(c in x.value for c in (' ','#','·','–')) and not x.value.isspace():
                            x.value='<text>'
            assert ast.dump(left)==ast.dump(right),key
        assert changed==targets,(p,changed^targets)
    return pr
def help_text(which,start=None):
    proposal=Proposal(start)
    for mod in which:
        importlib.import_module(mod).populate(proposal)
    proposal.validate()
    return proposal
def workflows():
    """Optional text for manual Actions inputs. Never write the workflow paths."""
    import yaml,workflow_copy
    proposal=Proposal()
    workflow_copy.populate(proposal)
    for key,s in proposal.edits.items():
        before,after=[yaml.load(t,Loader=yaml.BaseLoader) for t in [original(key),s]]
        for k,v in workflow_copy.fields.get(Path(key).stem,{}).items():
            args=before['on']['workflow_dispatch']['inputs']
            assert args[k]['description']!=v
            args[k]['description']=v
        assert before==after,key
    return proposal

if __name__=='__main__':
    r=renderer()
    print('renderer coverage',len(r.patch()),'characters')
    pr=help_text(sys.argv[1:],r.edits)
    print(len(pr.edits),'paths',len(pr.rows),'edits',len(pr.patch()),'characters')
