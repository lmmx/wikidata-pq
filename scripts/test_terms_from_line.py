"""The term and sitelink tables built in the scan of the dump's lines (reshape/src/scan.rs,
fused.write_built) against those built from the text the reshape writes of them, the path a
chunk takes when the scan finds a term it does not expect (fused.write_one_file).

Each chunk goes through dump.write_chunk twice, the scan's tables let and not, and every file
(parts, claims, entities, tables, indexes) must be the same byte for byte, and the manifest
entry the same. The chunks: slices of the lines of the dump slices given, their terms as they
are; and small ones of which a line or two have their terms, sitelinks or keys changed: fields
missing, added or in another order, a language that is not its key's, repeated keys, values that
are not strings, empty and null maps and lists, escapes of every kind and broken ones, keys that
are no path component, many badges, descriptions given again and near copies of them, and some
of them scholarly, so that a chunk's rows are of both sets. Both ways
must be taken: the script fails if no changed chunk was built in the scan, or none left it.

Usage: python scripts/test_terms_from_line.py [DUMP-SLICE.json.bz2 ...]
"""

import hashlib
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("WIKIDATA_RELEASE", "20261012")

import orjson  # noqa: E402

from wikidata import claims_build, dump  # noqa: E402

ROUNDS = int(os.environ.get("ROUNDS") or 1500)
scan = claims_build.entity_rows_built
taken = [0, 0]  # chunks built in the scan, and those that left it


def watched(*args, terms=False):
    out = scan(*args, terms=terms)
    if terms:
        taken[out[0] is None or out[3] is None] += 1
    return out


def without(*args, terms=False):
    return scan(*args)


def written(lines: list[bytes], work: Path, call) -> tuple:
    """write_chunk's entry and files, or its error"""
    claims_build.entity_rows_built = call
    sets = [work / "main", work / "scholar"]
    for d in sets:
        (d / dump.ROUTED).mkdir(parents=True, exist_ok=True)
    try:
        entry = dump.write_chunk(0, lines, *sets)
        entry = {k: v for k, v in entry.items() if k != dump.CENSUS}
    except Exception as e:
        entry = f"{type(e).__name__}: {e}"
    files = {}
    for f in sorted(work.rglob("*")):
        if f.is_file():
            files[str(f.relative_to(work))] = hashlib.sha256(f.read_bytes()).hexdigest()
            f.unlink()
    return entry, files


def check(lines: list[bytes], tmp: Path, what) -> None:
    a, b = written(lines, tmp / "scan", watched), written(lines, tmp / "text", without)
    if isinstance(a[0], str) and isinstance(b[0], str):
        assert a[0] == b[0], (what, a[0], b[0])  # (what an error leaves is written again)
        return
    assert a == b, (what, a[0], b[0], [k for k in a[1].keys() | b[1].keys() if a[1].get(k) != b[1].get(k)])


def term(lang, value):
    return '{"language":%s,"value":%s}' % (lang, value)


STRINGS = ['""', '"plain"', '"caf\\u00e9 \\u65e5\\u672c"', '"\\ud83d\\ude00!"', '"a\\/b\\\\c\\"d\\n\\t\\b\\f\\r\\u0000\\u001f"',
           '"%s"' % ("long " * 30), '"日本"', '"\\u00E9"']
BROKEN = ['"\\ud83d"', '"\\ude00"', '"\\ud83dx"', '"\\ud83d\\u0041"', '"\\u12g4"', '"\\x"', "null", "5", '["a"]', '{"a":1}', "true"]
KEYS = ["en", "de", "zh-hant", "é", "be-x-old", "x"]
COLUMNS = ["labels", "descriptions", "aliases", "sitelinks"]
# Claims that put an entity in the scholarly set, whose tables and counts are its own
SCHOLARLY = ('{"P31":[{"mainsnak":{"snaktype":"value","property":"P31","hash":"%s","datavalue":{"value":{"entity-type":"item",'
             '"numeric-id":13442814,"id":"Q13442814"},"type":"wikibase-entityid"},"datatype":"wikibase-item"},'
             '"type":"statement","id":"Q1$A","rank":"normal"}]}' % ("0" * 40))
BAD_KEYS = ["", ".", "..", "a/b", "\\u0065n", "\\u0000"]


def cell(rng: random.Random, column: str, bad: bool) -> str:
    """A column's JSON, as the dump writes it or (`bad`) mostly not quite"""
    if rng.random() < 0.1:
        return rng.choice(["{}", "[]"] + (["null", "5", '"x"', "[1]"] if bad else []))
    keys = rng.sample(KEYS, rng.randint(1, len(KEYS)))
    odd = rng.randrange(len(keys)) if bad else -1
    if bad and rng.random() < 0.3:  # (a key at fault, and nothing else: repeated, or no path component)
        keys.insert(rng.randint(0, len(keys)), rng.choice(keys if rng.random() < 0.5 else BAD_KEYS))
        odd = -1
    out = []
    for i, k in enumerate(keys):
        q, value = f'"{k}"', rng.choice(STRINGS)
        how = rng.randrange(8) if i == odd else -1
        if how == 0:
            value = rng.choice(BROKEN)
        if column == "sitelinks":
            badges = '["Q17437796","Q17437798"]' if rng.random() < 0.3 else rng.choice(["[]", '["Q1"]'])
            fields = [f'"site":{q}', f'"title":{value}', f'"badges":{badges}']
            if how == 1:
                rng.shuffle(fields)
            elif how == 2:
                fields.pop(rng.randrange(3))
            elif how == 3:
                fields.append('"url":"u"')
            elif how == 4:
                fields[0] = '"site":"other"'
            elif how == 5:
                fields[2] = '"badges":' + rng.choice(["null", "5", '["\\u0051"]', "[5]", '{"0":"Q1"}'])
            item = "{%s}" % ",".join(fields)
        else:
            item = term(q, value)
            if how == 1:
                item = '{"value":%s,"language":%s}' % (value, q)
            elif how == 2:
                item = rng.choice(['{"language":%s}' % q, '{"value":%s}' % value, "{}", "[]", '"x"'])
            elif how == 3:
                item = item[:-1] + ',"for":"x"}'
            elif how == 4:
                item = term('"other"', value)
            elif how == 5:
                item = item.replace(":", ": ", 1)
            elif how == 6:
                item = '{"language":%s,"value":%s,"value":%s}' % (q, value, value)
            if column == "aliases":
                items = [term(q, rng.choice(STRINGS)) for _ in range(rng.randint(0, 3))] + [item]
                item = "[]" if how == 7 else "[%s]" % ",".join(items)
        out.append(f"{q}:{item}")
    return "{%s}" % ",".join(out)


def changed(rng: random.Random, lines: list[bytes]) -> list[bytes]:
    """A few lines, their columns written again, in one of them perhaps not as the dump does"""
    lines, bad = rng.sample(lines, min(len(lines), rng.randint(1, 12))), rng.random() < 0.6
    odd, out, before = rng.randrange(len(lines)), [], None
    wrong = rng.choice(COLUMNS)  # (one column at a time, so that no other's fault hides it)
    for i, line in enumerate(lines):
        e = orjson.loads(line)
        parts = []
        for k, v in e.items():
            text = orjson.dumps(v).decode()
            if k == "claims" and rng.random() < 0.3:
                text = SCHOLARLY
            elif k in COLUMNS and (rng.random() < 0.8 or bad and i == odd and k == wrong):
                if k == "descriptions" and before and rng.random() < 0.5:
                    text = before if rng.random() < 0.7 else before.replace("long", rng.choice(["Long", "lon"]), 1)
                else:
                    text = cell(rng, k, bad and i == odd and k == wrong)
                    before = text if k == "descriptions" else before
                if bad and i == odd and k == wrong and rng.random() < 0.05:
                    continue  # (no such column)
            parts.append(f'"{k}":{text}')
        out.append(("{%s}" % ",".join(parts)).encode())
    return out


def main(dumps: list[Path]) -> None:
    rng, few = random.Random(7), []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for path in dumps:
            n = 0
            for lines in dump._dump_chunks(path, [0], 2500):
                lines = list(lines)
                few += [x for x in rng.sample(lines, min(40, len(lines))) if len(x) < 20_000]
                check(lines, tmp, (path, n))
                n += 1
            print(f"{path.name}: {n} chunks the same, {taken[0]} built in the scan, {taken[1]} not", flush=True)
            assert taken[0] == n, "a real chunk left the scan"
            taken[:] = 0, 0
        few = few or [orjson.dumps({"type": "item", "id": f"Q{i}", "labels": {}, "descriptions": {}, "aliases": {}, "claims": {},
                                    "sitelinks": {}, "pageid": i, "ns": 0, "title": f"Q{i}", "lastrevid": i,
                                    "modified": "2026-01-01T00:00:00Z"}) for i in range(1, 40)]
        for i in range(ROUNDS):
            check(changed(rng, few), tmp, f"changed {i}")
        print(f"{ROUNDS} changed chunks the same, {taken[0]} built in the scan, {taken[1]} not")
        assert min(taken) > ROUNDS // 20, "one way was hardly taken"


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
    print("all passed")
