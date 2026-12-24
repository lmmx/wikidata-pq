"""The split's claims writer (claims_build.write_statements: pq-glue's with shared_levels)
against the same writer without them:

- every leaf column of the claims' tables is of a type whose levels it shares: a claims
  schema with one it does not would still be written right, but slowly, and say nothing;
- each row group written for claims made to probe the edges (test_claims_build's), and for
  each chunk file given, is the same file byte for byte with shared_levels and without.

The other partition files are written by polars-genson (partitioning.core.write_table), which may
be built with another arrow-rs and so write other bytes for the same claims: it is not compared.

    WIKIDATA_RELEASE=20261012 .venv/bin/python scripts/test_claims_shared.py [chunk.parquet ...]
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("WIKIDATA_RELEASE", "20261012")

import polars as pl  # noqa: E402
import pq_glue  # noqa: E402
from test_claims_build import EDGES, claims, statement  # noqa: E402

from wikidata import claims_build  # noqa: E402

shared, write_parquet, groups = claims_build.write_statements, pq_glue.write_parquet, 0


def unshared_write(*args, shared_levels: bool, **options) -> None:
    assert shared_levels, "write_statements does not share the levels"
    write_parquet(*args, shared_levels=False, **options)


def compared(table, dst: Path) -> None:
    global groups
    unshared = pq_glue.unshared_columns(table.schema)
    assert not unshared, f"the claims have columns whose levels are not shared: {unshared}"
    shared(table, dst)
    whole = dst.with_suffix(".whole")
    pq_glue.write_parquet = unshared_write
    try:
        shared(table, whole)
    finally:
        pq_glue.write_parquet = write_parquet
    assert dst.read_bytes() == whole.read_bytes(), f"{dst.name}: another file"
    whole.unlink()
    groups += 1


def check(name: str, part: pl.DataFrame) -> None:
    with tempfile.TemporaryDirectory() as d:
        why = claims_build.write_claims(part["id"], claims_build.text_of(part), None, Path(d) / "claims.parquet")
        assert why is None, f"{name}: not built ({why})"


if __name__ == "__main__":
    claims_build.write_statements = compared
    texts = [text.decode() for text in EDGES.values()]
    built = [t for t in texts if claims_build.claims_arrays(pl.Series(["Q1"]), claims_build.text_of(pl.DataFrame({"claims": [t]})))[0]]
    assert len(built) > len(texts) // 2, f"{len(built)} of {len(texts)} edges built"
    # (a file of them all, and of each beside a plain statement)
    check("the edges", pl.DataFrame({"id": [f"Q{i}" for i in range(len(built))], "claims": built}))
    for text in built:
        check(text, pl.DataFrame({"id": ["Q1", "Q2"], "claims": [text, claims(statement()).decode()]}))
    for f in sys.argv[1:]:
        check(f, pl.read_parquet(f, columns=["id", "claims"]))
    assert groups > len(built), "write_statements was not called"
    print(f"{groups} row groups: all their columns' levels shared, and the same files as without")
