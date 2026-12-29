"""Verify the revised reader examples against local fixtures. Use the reader environment."""
from readers import *
from tempfile import TemporaryDirectory
from contextlib import chdir
import readers, shutil, fnmatch, csv, subprocess, shlex
readers.expected=None
text=(DRAFTS/'README.md').read_text()
root=HERE.parents[1]
metadata=json.loads((root/'docs/dataset_cards_metadata.json').read_text())
n=0
for table,keys in metadata.items():
    sizes=sum(k['bytes'] for k in keys.values())
    n+=sizes
    rows=sum(k['rows'] for k in keys.values())
    assert f'| {table} | {rows:,} | {sizes/1e9:.1f} |' in text
files=list(csv.DictReader((root/'scripts/source_size/chunk_totals.csv').open()))
original=sum(int(r['size_bytes']) for r in files)
print('Historical input files, bytes, output bytes, ratio',len(files),original,n,round(original/n,4))
assert f'{n:,} bytes ({n/1e9:.1f} GB, {n/2**30:.1f} GiB)' in text
assert f'{len(files):,} input files' in text and f'{original/1e9:.2f} GB' in text
assert f'about {original/n:.0f} times' in text
assert len(re.findall(r'https://huggingface.co/datasets/permutans/wikidata-(?:scholar-)?[a-z_]+\)',text))==14
assert text.split('## Background')[1]==(root/'README.md').read_text().split('## Background')[1]
calls=[]
signature=inspect.signature(hf.snapshot_download)
def fetch(repo_id,repo_type,revision,allow_patterns,local_dir):
    signature.bind(repo_id,repo_type=repo_type,revision=revision,allow_patterns=allow_patterns,local_dir=local_dir)
    p=resolve(repo_id,revision)
    assert repo_type=='dataset' and local_dir==Path('wikidata')/revision/p.name
    keys=set()
    for q in p.glob('*/*.parquet'):
        name=str(q.relative_to(p))
        if any(fnmatch.fnmatch(name,pat) for pat in allow_patterns):
            (local_dir/q.parent.name).mkdir(parents=True,exist_ok=True)
            shutil.copy2(q,local_dir/name)
            keys.add(q.parent.name)
    calls.append((p.name,sorted(keys)))
    return str(local_dir.resolve())
label,stream,one,download=blocks(text)
assert execute(label)[1][-1][0]['id'].to_list()==['Q42']
assert execute(stream)[1][-1][0]['language']=='fr'
def validate(ns):
    st=ns['statements']
    assert st.height==ns['claims'].height==9
    assert st['statement_id'].n_unique()==9
    r={row['property']:row for row in st.to_dicts()}
    assert r['P31']['property_name']=='instance of' and r['P31']['target_name']=='a person'
    assert r['P99']['target_name']=='instance of'
    assert r['P20']['target_lang']=='mul'
    assert r['P2048']['unit_name']=='metre' and r['P2048']['unit'].endswith('/Q11573')
    assert r['P450']['property_name'] is None and r['P450']['snaktype']=='novalue'
    assert r['P700']['snaktype']=='somevalue' and r['P17']['datavalue']['language']=='fr'
    assert ns['entity']['datatype'][0] is None
    assert len(ns['wikipedia'])==1
    assert st.filter((pl.col('datatype')!='external-id').fill_null(True)).height==9
    assert st.filter(pl.col('datatype')!='external-id').height==8
    return st.sort('statement_id')
with TemporaryDirectory() as tmp,chdir(tmp):
    first=validate(execute(one)[0])
    with patch.object(hf,'snapshot_download',fetch):
        execute(download)
    print('Mirror downloads, checked unprefixed directories',calls)
    second=validate(execute(one.replace('local = None','local = Path("wikidata") / revision'))[0])
    assert first.equals(second)
    print('4 Python fences and local substitution, 9 of 9 statements, nullable item, 2 roles, one mul fallback, exact unit and null-safe predicate')
    code=one.replace('item = "Q42"','item = "Q0"')
    assert execute(code)[0]['statements'].height==0
    print('No match for absent subject. Empty result.')
    # Same seven folders used by the documented demo, with literal CLI arguments.
    command=re.search(r'\x60{3}sh\n(.*?)\n\x60{3}',text)[1]
    args=shlex.split(command)
    assert args[:2]==['python','demos/item.py']
    result=subprocess.run([sys.executable,root/args[1],*args[2:]],text=True,capture_output=True,check=True)
    assert '7 statements' in result.stdout
    print('item.py CLI from downloaded folders, 7 of 9 for the more selective display')
    # Ref-only join multiplies the P31 row in this exact input. Original filter loses
    # both null datatype and a non-selected text language.
    ns=execute(one)[0]
    left=ns['claims'].filter(pl.col('property')=='P31')
    assert left.join(ns['names'],left_on='property',right_on='ref',how='left').height==2
    original_blocks=blocks((root/'README.md').read_text())
    for code in original_blocks:ast.parse(code)
    original_example=original_blocks[2].replace('/wikidata-{table}/{key}', '/wikidata-{table}@20260928/{key}')
    prev=execute(original_example)[0]
    assert prev['claims'].height==7
    print('Original query (date inserted) retains 7 of 9. A join on just ref duplicates P31.')
