"""What the reshape does not decode again (reshape/src/claims_arrow.rs Refs, a batch's
repeated references, held once and cited by number; lib.rs Cells, a chunk's repeated
descriptions) against what decodes every one: the claims' text path
(test_claims_from_line.check) and dump.entity_row. On chunks made at random (seeded):

- entities citing references from a small pool of their own, the chunk's or both over and
  over, their P31 before or after them, with near copies beside them (the same hash over
  another body, a body cut short or longer, one field changed), long lists of snaks (past
  57, the bits copied at once), values of every shape (so the references' columns hold runs
  of nulls), rows of both sets, and batches from 1 byte up;
- the same with one byte or token of a line changed, near its references;
- descriptions from a small pool, near copies, terms whose language is another's
  (counted a line at a time), and lines left to entity_row after their descriptions were
  scanned, whose cells are taken back out of the column;
- small chunks of every mix of a line without claims and statements without references,
  with an empty list of them and with some, taken as far as their claims' file and their refs: a
  batch none of whose statements has a reference holds no value of its numbered column,
  which pyarrow cannot make an empty one of.

    WIKIDATA_RELEASE=20261012 .venv/bin/python scripts/test_repeats.py
"""

import collections
import itertools
import random
import tempfile
from pathlib import Path

import orjson
import polars as pl
import pyarrow as pa
from test_claims_from_line import ITEM, SCHOLARLY, SNAK, check, why_left

from wikidata import claims_build, claims_refs, dump
from wikidata.claims_numeric import canonical_coordinates
from wikidata.partitioning.claims import statements
from wikidata_reshape import entity_rows

VALUES = [
    '{"value":{"entity-type":"item","numeric-id":%d,"id":"Q%d"},"type":"wikibase-entityid"}',
    '{"value":"http:\\/\\/x.org\\/%d?\\u00e9=%d","type":"string"}',
    '{"value":{"time":"+20%d-01-01T00:00:00Z","timezone":0,"before":0,"after":%d,"precision":11,"calendarmodel":"c"},"type":"time"}',
    '{"value":{"text":"t%d \\ud83d\\ude00","language":"l%d"},"type":"monolingualtext"}',
    '{"value":{"amount":"+%d","unit":"%d"},"type":"quantity"}',
    '{"value":{"latitude":1.%d,"longitude":-2.0e-%d,"altitude":null,"precision":0.1,"globe":"g"},"type":"globecoordinate"}',
]


STATEMENT = '{"mainsnak":%s,"type":"statement","id":"Q1$1","rank":"normal"%%s}' % (SNAK % ("P1", ITEM % (5, "Q5")))
REFERENCE = '{"hash":"%s","snaks":{"P248":[%s]},"snaks-order":["P248"]}' % ("a" * 40, SNAK % ("P248", ITEM % (7, "Q7")))
SHAPES = {
    "no claims": "{}",
    "claims as a list": "[]",
    "no references": '{"P1":[%s]}' % STATEMENT % "",
    "empty references": '{"P1":[%s]}' % STATEMENT % ',"references":[]',
    "a reference": '{"P1":[%s]}' % STATEMENT % (',"references":[%s]' % REFERENCE),
}


def written(lines: list[bytes], tmp: Path) -> tuple[bytes, dict] | None:
    """The claims' file and refs the split writes of a chunk's lines, all of the main set,
    built from the lines and from their text: each (the file, the refs); None if the lines
    are left to the text path"""
    ids = pl.Series("id", [orjson.loads(line)["id"] for line in lines])
    got = claims_build.reshape_built(lines)
    if got is None:
        return None
    b = got[1]
    out = []
    text = dump_text(lines)
    for name in ("built", "text"):
        dst, refs = tmp / f"{name}.parquet", claims_refs.Refs()
        if name == "built":
            claims_build.write_built(ids, b.claims["main"], dst, b.version, b.schema)
            schema = b.schema.set(1, b.schema.field(1).with_type(b.claims["main"].type))
            table = pa.Table.from_arrays([ids.to_arrow(compat_level=pl.CompatLevel.oldest()), b.claims["main"]], schema=schema)
        else:
            assert claims_build.write_claims(ids, text, None, dst) is None
            table, why = claims_build.claims_arrays(ids, text, None)
            assert table is not None, why
        refs.add(statements(canonical_coordinates(table)))
        out.append((dst.read_bytes(), {f: sorted(set().union(*(p.to_pylist() for p in ps))) for f, ps in refs.parts.items()}))
    return tuple(out)


def dump_text(lines: list[bytes]) -> pa.Array:
    d, o = entity_rows(lines)[0][dump.COLUMNS.index("claims")]
    return pa.Array.from_buffers(pa.large_string(), len(lines), [None, pa.py_buffer(o), pa.py_buffer(d)])


def check_written() -> int:
    failed = n = 0
    size = claims_build.BATCH_TEXT_BYTES
    with tempfile.TemporaryDirectory() as tmp:
        for k in (1, 2, 3):
            for names in itertools.product(SHAPES, repeat=k):
                lines = [b'{"type":"item","id":"Q%d","labels":{},"claims":%s}' % (i + 1, SHAPES[s].encode())
                         for i, s in enumerate(names)]
                for claims_build.BATCH_TEXT_BYTES in (size, 1):
                    n += 1
                    try:
                        got = written(lines, Path(tmp))
                        why = None if got and got[0] == got[1] else "left to the text path" if got is None else "not the text path's"
                    except Exception as e:  # noqa: BLE001
                        why = f"raised {type(e).__name__}: {str(e)[:100]}"
                    if why:
                        failed += 1
                        if failed <= 20:
                            print(f"FAIL the claims' file of {names}, batches of {claims_build.BATCH_TEXT_BYTES}: {why}")
    claims_build.BATCH_TEXT_BYTES = size
    print(f"{n:,} small chunks written with and without references, {failed} not as from their text")
    return failed


def snak(rng, prop: str) -> str:
    if rng.random() < 0.1:
        return '{"snaktype":"somevalue","property":"%s","datatype":"x"}' % prop
    return SNAK % (prop, rng.choice(VALUES) % (rng.randint(10, 12), rng.randint(1, 9)))


def reference(rng, digest: str) -> str:
    props = rng.sample(["P143", "P248", "P813", "P854", "P31"], rng.randint(1, 4))
    n = rng.choice([1, 2, 60, 130]) if rng.random() < 0.1 else rng.choice([1, 1, 2])
    snaks = ",".join('"%s":[%s]' % (p, ",".join(snak(rng, p) for _ in range(n))) for p in props)
    return '{"hash":"%s","snaks":{%s},"snaks-order":[%s]}' % (digest, snaks, ",".join('"%s"' % p for p in props))


def pool(rng) -> list[str]:
    refs = [reference(rng, "%040x" % rng.getrandbits(160)) for _ in range(rng.randint(1, 5))]
    # near copies: another body under the same hash, its order longer, empty; a short hash
    return refs + [reference(rng, refs[0][9:49]), refs[0][:-2] + ',"P9"]}', refs[0][:refs[0].index(',"snaks-order"')] + ',"snaks-order":[]}',
                   refs[0].replace(refs[0][9:49], "h")]


def entity(rng, i: int, shared: list[str]) -> bytes:
    # its own references, the chunk's (other entities cite them too), or some of both
    refs = rng.choice([pool(rng), shared, pool(rng) + shared])
    groups = []
    for p in ["P31", *rng.sample(["P1", "P2", "P3", "P4"], rng.randint(0, 4))]:
        statements = []
        for s in range(rng.randint(1, 4)):
            value = (SCHOLARLY if rng.random() < 0.4 else ITEM % (5, "Q5")) if p == "P31" else rng.choice(VALUES) % (7, 8)
            cited = ",".join(rng.choice(refs) for _ in range(rng.choice([0, 1, 1, 1, 2, 5])))
            statements.append('{"mainsnak":%s,"type":"statement","id":"Q%d$%d","rank":"normal"%s}'
                              % (SNAK % (p, value), i, s, ',"references":[%s]' % cited if cited or rng.random() < 0.2 else ""))
        groups.append('"%s":[%s]' % (p, ",".join(statements)))
    if rng.random() < 0.3:  # (the class that says which set the entity is of, after references)
        rng.shuffle(groups)
    return ('{"type":"item","id":"Q%d","labels":{},"claims":{%s}}' % (i, ",".join(groups))).encode()


def mutate(rng, s: bytes) -> bytes:
    at = [i for i in range(len(s)) if s.startswith(b'"references"', i)]
    i = rng.randrange(rng.choice(at) if at else 0, len(s))
    return s[:i] + rng.choice([b"", b"0", b"1", b"a", b'"', b"}", b"]", b",", b"\\u0031", b"null"]) + s[i + rng.randint(0, 2):]


def claims(rounds: int) -> int:
    rng, failed, stats = random.Random(11), 0, collections.Counter()
    batch = claims_build.BATCH_TEXT_BYTES
    for r in range(rounds):
        shared = pool(rng)
        lines = [entity(rng, i, shared) for i in range(rng.randint(1, 40))]
        claims_build.BATCH_TEXT_BYTES = rng.choice([1, 2000, 20_000, batch])
        if why := why_left(lines):
            print(f"FAIL chunk {r} is not built: {why}")
            failed += 1
        failed += check(lines, f"repeated references, chunk {r}", stats)
        k = rng.randrange(len(lines))
        failed += check([*lines[:k], mutate(rng, lines[k]), *lines[k + 1:]], f"a line changed in chunk {r}", stats)
    claims_build.BATCH_TEXT_BYTES = batch
    print(f"{rounds:,} chunks of repeated references, and each with a line changed: {stats['built']:,} built,"
          f" {stats['rows']:,} rows, {stats['scholarly rows']:,} scholarly")
    return failed


def descriptions(rounds: int) -> int:
    rng, failed, copies, left_lines = random.Random(12), 0, 0, 0
    for r in range(rounds):
        cells = []
        for _ in range(rng.randint(1, 4)):
            langs = rng.sample(["en", "de", "fr", "nl", "zh", "ar", "pt-br"], rng.randint(1, 7))
            cells.append("{" + ",".join('"%s":{"language":"%s","value":"%s \\u00e9\\/ %d"}'
                                        % (g, g if rng.random() < 0.9 else "xx", rng.choice(["article", 'a \\"},\\"aliases\\":']), rng.randint(1, 2))
                                        for g in langs) + "}")
        cells += [cells[0].replace("article", "Article", 1), "[]", "{}", cells[0][:-1] + ',"it":{"language":"it","value":"z"}}']
        lines = []
        for i in range(rng.randint(2, 30)):
            tail = rng.choice([',"claims":{}'] * 5 + [',"claims":{"P1":[{"mainsnak":%s}]}' % (SNAK % ("P1", VALUES[1] % (1, 2))),
                                                    ',"sitelinks":{"enwiki" :{}}', ',"labels":{"e\\u006e":{"language":"en","value":"x"}}'])
            aliases = rng.choice([',"aliases":{}'] * 4 + [""])
            lines.append(('{"type":"item","id":"Q%d","descriptions":%s%s%s}' % (i, rng.choice(cells), aliases, tail)).encode())
        columns, mismatched, _, _, left = entity_rows(lines)
        counted, fields = [0], {"entity": set(), "sitelink": set()}
        want = [dump.entity_row(orjson.loads(ln), [0] if i in left else counted, fields) for i, ln in enumerate(lines)]
        got = []
        for data, offsets in columns:
            o = memoryview(offsets).cast("B").cast("q")
            got.append([bytes(memoryview(data).cast("B")[o[i]:o[i + 1]]).decode() for i in range(len(lines))])
        same = all(got[c][i] == want[i][c] for i in range(len(lines)) if i not in left for c in range(7))
        if not same or mismatched != counted[0]:
            print(f"FAIL descriptions, chunk {r}: cells the same {same}, mismatched {mismatched} for {counted[0]}")
            failed += 1
        copies += len(lines) - len({ln[ln.index(b'"descriptions"'):] for ln in lines})
        left_lines += len(left)
    print(f"{rounds:,} chunks of repeated descriptions: at least {copies:,} cells repeated, {left_lines:,} lines left to entity_row")
    return failed


if __name__ == "__main__":
    if failed := check_written() + claims(1500) + descriptions(3000):
        raise SystemExit(f"{failed} failed")
    print("all passed")
