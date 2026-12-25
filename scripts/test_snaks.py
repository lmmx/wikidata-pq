"""The claims' snaks kept as records (reshape/src/snaks.rs): a snak in one of the layouts
the dump writes is read by its layout, any other by the decoder, and both must give the
text path's claims (test_claims_from_line.check). Checked here at the layouts' edges, where
a snak is nearly in one: its keys in another order, one missing or added, an escape in any
string, ids and numbers at and past the lengths a record holds, more datatypes than are
numbered, a hash of another length, and the same for statements' and references' fields;
in chunks that mix them with usual snaks, whole and in batches of a few rows, so that
columns are written part by part and rows moved between the sets.

    WIKIDATA_RELEASE=20261012 .venv/bin/python scripts/test_snaks.py [ROUNDS]
"""
import collections
import json
import random
import sys

from test_claims_from_line import check, claims_build, why_left

HASHES = [f"{i:040x}" for i in range(5)]


def text(rng: random.Random, usual: str) -> str:
    """A string's content as in a line: mostly `usual`, else empty, escaped or long"""
    if rng.random() < 0.85:
        return usual
    return rng.choice(["", usual + "\\u00e9", "\\/" + usual, "\\\"}", usual * 9, "é" * 11, "}{", "x" * 23, "x" * 24,
                       "x" * 25, "x" * 31, "x" * 32, "x" * 33, "x" * 47, "x" * 48, "x" * 49, "\\u0000", "\\ud83d\\ude00"])


def number(rng: random.Random, usual: int) -> str:
    return str(usual if rng.random() < 0.9 else rng.choice(
        [0, 7, -5, 999_999_999, 10**9, 2**31, 10**17, 10**18 - 1, 10**18, 2**63 - 1, -2**63]))


def obj(rng: random.Random, fields: list[tuple[str, str]]) -> str:
    """The object of `fields`, now and then in another order or one of them left out"""
    fields = [f for f in fields if f[1] is not None]
    if rng.random() < 0.03:
        rng.shuffle(fields)
    if rng.random() < 0.02 and len(fields) > 1:
        del fields[rng.randrange(len(fields))]
    return "{" + ",".join(f'"{k}":{v}' for k, v in fields) + "}"


def value(rng: random.Random) -> tuple[str, str, str]:
    """A datavalue's value, its type and a datatype"""
    s = lambda usual: f'"{text(rng, usual)}"'
    n = rng.randrange(1, 10**rng.randint(1, 9))
    kind = rng.randrange(7)
    if kind <= 1:
        return obj(rng, [("entity-type", rng.choice(['"item"'] * 9 + ['"property"'])), ("numeric-id", number(rng, n)),
                         ("id", s(f"Q{n}"))]), "wikibase-entityid", "wikibase-item"
    if kind == 2:
        return s(rng.choice(["10.1000/abc", "plain", "x" * rng.randint(0, 70)])), "string", rng.choice(["string", "external-id", "url"])
    if kind == 3:
        return obj(rng, [("time", s("+2001-02-03T00:00:00Z")), ("timezone", number(rng, 0)), ("before", number(rng, 0)),
                         ("after", number(rng, 0)), ("precision", number(rng, 11)),
                         ("calendarmodel", s("http:\\/\\/www.wikidata.org\\/entity\\/Q1985727"))]), "time", "time"
    if kind == 4:
        bounds = [("upperBound", s("+2")), ("lowerBound", s("+0"))] if rng.random() < 0.3 else []
        return obj(rng, [("amount", s("+1")), ("unit", s("1")), *bounds]), "quantity", "quantity"
    if kind == 5:
        return obj(rng, [("text", s("title")), ("language", s("en"))]), "monolingualtext", "monolingualtext"
    return obj(rng, [("latitude", "1.5"), ("longitude", "2.5"), ("altitude", "null"), ("precision", "0.1"),
                     ("globe", s("http:\\/\\/www.wikidata.org\\/entity\\/Q2"))]), "globecoordinate", "globe-coordinate"


def snak(rng: random.Random, prop: str, hashed: bool, many: bool) -> str:
    v, kind, datatype = value(rng)
    if many:  # (a datatype of its own, so that a chunk has more than are numbered)
        datatype += str(rng.randrange(200))
    there = rng.random() < 0.95
    h = f'"{rng.choice(HASHES) if rng.random() < 0.95 else rng.choice(["", "ab", "a" * 39, "a" * 41])}"' if hashed else None
    return obj(rng, [("snaktype", '"value"' if there else rng.choice(['"novalue"', '"somevalue"'])),
                     ("property", f'"{prop}"'), ("hash", h),
                     ("datavalue", obj(rng, [("value", v), ("type", f'"{kind}"')]) if there else None),
                     ("datatype", f'"{text(rng, datatype)}"')])


def snaks(rng: random.Random, many: bool) -> tuple[str, str]:
    props = rng.sample(["P248", "P854", "P813", "P123456", "P1234567", "P12345678"], rng.randint(1, 3))
    of = ",".join(f'"{p}":[{",".join(snak(rng, p, True, many) for _ in range(rng.randint(1, 2)))}]' for p in props)
    return "{" + of + "}", json.dumps(props, separators=(",", ":"))


def statement(rng: random.Random, prop: str, k: int, many: bool) -> str:
    main = snak(rng, prop, False, many)
    if prop == "P31" and rng.random() < 0.9:
        n = rng.choice([13442814, 5])
        main = ('{"snaktype":"value","property":"P31","datavalue":{"value":{"entity-type":"item","numeric-id":%d,"id":"Q%d"}'
                ',"type":"wikibase-entityid"},"datatype":"wikibase-item"}' % (n, n))
    quals = snaks(rng, many) if rng.random() < 0.4 else (None, None)
    refs = []
    for _ in range(rng.randint(0, 3)):
        s, order = snaks(rng, many)
        refs.append(obj(rng, [("hash", f'"{rng.choice(HASHES)}"'), ("snaks", s), ("snaks-order", order)]))
    if refs and rng.random() < 0.3:
        refs.append(refs[0])
    return obj(rng, [("mainsnak", main), ("type", '"statement"'), ("qualifiers", quals[0]), ("qualifiers-order", quals[1]),
                     ("id", f'"Q1${k}"'), ("rank", f'"{text(rng, "normal")}"'),
                     ("references", "[" + ",".join(refs) + "]" if refs or rng.random() < 0.2 else None)])


def line(rng: random.Random, i: int, many: bool) -> bytes:
    props = rng.sample(["P31", "P50", "P577", "P1476", "P356"], rng.randint(0, 5))
    claims = ",".join(f'"{p}":[{",".join(statement(rng, p, k, many) for k in range(rng.randint(1, 3)))}]' for p in props)
    return ('{"type":"item","id":"Q%d","labels":{},"claims":{%s},"lastrevid":7}' % (i, claims)).encode()


def main(rounds: int) -> None:
    rng, failed, stats, batch = random.Random(21), 0, collections.Counter(), claims_build.BATCH_TEXT_BYTES
    alone = collections.Counter()
    for r in range(rounds):
        # each line by itself, and those that are built together: one left to the text path
        # leaves its chunk to it
        lines = [line(rng, i, r % 4 == 0) for i in range(rng.randint(5, 60))]
        failed += sum(check([ln], f"chunk {r}, line {i}", alone) for i, ln in enumerate(lines))
        together = [ln for ln in lines if not why_left([ln])]
        claims_build.BATCH_TEXT_BYTES = rng.choice([1, 3000, 30_000, batch])
        # (now and then enough snaks that their columns are written in several parts)
        failed += check(together * rng.choice([1, 1, 12]), f"chunk {r}", stats)
        claims_build.BATCH_TEXT_BYTES = batch
    left = sum(n for why, n in alone.items() if why.startswith("text path"))
    print(f"{rounds} chunks: {alone['built']:,} lines built alone, {left:,} left to the text path; "
          f"{stats['built']} chunks built, {stats['rows']:,} rows, {stats['scholarly rows']:,} scholarly")
    if stats["built"] < rounds * 0.95 or alone["built"] < left:
        raise SystemExit(f"too few built: {dict(alone)}")
    if failed:
        raise SystemExit(f"{failed} failed")
    print("all passed")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
