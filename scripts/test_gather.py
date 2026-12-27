#!/usr/bin/env python3
"""Test the sort's gather and its row-group-at-a-time writes (sort_by_id, SORT_STREAM_BYTES),
on random tables of the types the published tables have (nested lists and structs, nulls and
empty lists at every level, sliced chunks, chunks of no rows) and on a few of the real claims'
row groups if a claims directory is given.

- ChunkedTable (the extension's gather) gives pyarrow's take of the same table, exactly, for
  a sorted order, a random one, repeats, one row and none; and refuses an index out of range
  or null.
- _check_gathered passes those, and catches a gather with two rows swapped, a row short, a
  row repeated, and one value changed in a compared row.
- _write_and_check_indexed writes the rows `take` gives, and the same bytes however many
  workers write them; leaves no scratch directory, after a failure too; and stops when what
  is written is not what was gathered.

Usage: python scripts/test_gather.py [claims key dir] [random tables, default 60]
"""

import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATUM = pa.struct([("id", pa.string()), ("amount", pa.float64()), ("n", pa.int64()), ("ok", pa.bool_())])
SNAK = pa.struct([("property", pa.string()), ("values", pa.large_list(DATUM))])
TYPES = {
    "rank": pa.string(), "big": pa.large_string(), "n": pa.int64(), "x": pa.float64(), "ok": pa.bool_(),
    "none": pa.null(), "datum": DATUM, "tags": pa.list_(pa.string()), "refs": pa.large_list(pa.struct([("hash", pa.string()), ("snaks", pa.list_(SNAK))])),
}


def value(rng, t: pa.DataType, nulls: float):
    if pa.types.is_null(t) or rng.random() < nulls:
        return None
    if pa.types.is_struct(t):
        return {t.field(i).name: value(rng, t.field(i).type, nulls) for i in range(t.num_fields)}
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return [value(rng, t.value_type, nulls) for _ in range(rng.integers(0, 4))]
    if pa.types.is_boolean(t):
        return bool(rng.integers(0, 2))
    if pa.types.is_integer(t):
        return int(rng.integers(-(2**62), 2**62))
    if pa.types.is_floating(t):
        return float(rng.normal())
    return "é" * int(rng.integers(0, 3)) + str(rng.integers(0, 50))


def random_table(rng) -> pa.Table:
    nulls = float(rng.choice([0, 0.05, 0.5]))
    chunks = []
    for _ in range(rng.integers(1, 6)):
        n, cut = int(rng.integers(0, 80)), int(rng.integers(0, 5))
        cols = [pa.array([f"Q{rng.integers(0, 40)}" if rng.random() > nulls / 2 else None for _ in range(n + 2 * cut)], pa.string())]
        cols += [pa.array([value(rng, t, nulls) for _ in range(n + 2 * cut)], t) for t in TYPES.values()]
        chunks.append(pa.table(cols, names=["id", *TYPES]).slice(cut, n))
    return pa.concat_tables(chunks)


def check(name: str, ok: bool) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    if not ok:
        sys.exit(1)


def raises(f, words: str) -> bool:
    try:
        f()
    except (RuntimeError, ValueError) as e:
        return words in str(e)
    return False


def main() -> None:
    claims = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    n_tables = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        os.environ["WIKIDATA_RELEASE"] = "gathertest"
        from wikidata import sort_by_id as sbi
        from wikidata.config import Table

        rng = np.random.default_rng(0)
        tables = [random_table(rng) for _ in range(n_tables)]
        real = []
        if claims:
            pf = pq.ParquetFile(sorted(claims.glob("*.parquet"))[0])
            groups = np.unique(np.linspace(0, pf.metadata.num_row_groups - 1, 3).astype(int)).tolist()
            real = [pa.concat_tables(pf.read_row_group(g).replace_schema_metadata().slice(0, 20_000) for g in groups)]
        taken = 0
        for t in [*tables, *real]:
            n = t.num_rows
            ct = sbi._try_chunked_table(t)
            if ct is None:
                check("every table is one the extension gathers", False)
            orders = [np.arange(0)] + ([rng.permutation(n), rng.integers(0, n, 2 * n), rng.integers(0, n, 1)] if n else [])
            if n:
                orders.append(sbi._sorted_ids(t, "id", "t")[0].to_numpy())
            for order in orders:
                idx = pa.array(order.astype(np.uint64))
                got = sbi._take_batch(ct, t.columns, t.schema, idx)
                got.validate(full=True)
                if not got.equals(t.take(idx)):
                    check("the gather is pyarrow's take", False)
                taken += 1
        check(f"the gather is pyarrow's take, on {len(tables)} random tables and {len(real)} of claims, {taken} orders", True)

        t = max(tables, key=lambda t: t.num_rows)
        ct, n = sbi._try_chunked_table(t), t.num_rows
        check("an index out of range is refused", raises(lambda: ct.take_indices(pa.array([n], pa.uint64())), "out of bounds"))
        check("a null index is refused", raises(lambda: ct.take_indices(pa.array([0, None], pa.uint64())), "null index"))

        idx, ids = sbi._sorted_ids(t, "id", "t")
        starts = np.cumsum([0, *(len(c) for c in t.column(0).chunks)])[:-1]
        got = t.take(idx).combine_chunks()

        def checked(g: pa.Table):
            return lambda: sbi._check_gathered("t", t, starts, idx, g, ids, "id")

        checked(got)()
        order = np.arange(n)
        a = next(i for i in range(n - 1) if ids[i].as_py() != ids[i + 1].as_py())
        order[[a, a + 1]] = order[[a + 1, a]]
        check("the check of a gather catches two rows of other ids swapped", raises(checked(got.take(pa.array(order))), "not the sorted one"))
        check("... a row short", raises(checked(got.slice(0, n - 1)), "rows gathered"))
        check("... a row given twice", raises(checked(got.take(pa.array([0, *range(n - 1)]))), "is not"))
        x = got.column("n").to_pylist()
        x[0] = (x[0] or 0) + 1
        k = got.schema.get_field_index("n")
        check("... a value changed in a row it compares", raises(checked(got.set_column(k, got.schema.field(k), pa.array(x, pa.int64()))), "gathered row 0's n"))

        # The files written, by any number of workers
        t = real[0] if real else pa.concat_tables(tables).select([c for c in ("id", *TYPES) if c != "none"])
        idx, ids = sbi._sorted_ids(t, "id", "t")
        n, want = t.num_rows, t.take(idx)
        per = [n // 2, n - n // 2]
        seen = set()
        for workers in (1, 2, 3, 7):
            dsts = [Path(f"out-{workers}") / f"part-{i}.parquet" for i in range(2)]
            entries = sbi._write_and_check_indexed(Table.LABEL, "t", t, idx, ids, t.schema, per, dsts, max(1, n // 9), workers)
            seen.add(tuple(e["sha256"] for e in entries))
            if not pa.concat_tables(pq.read_table(d) for d in dsts).equals(want) or [e["rows"] for e in entries] != per:
                check(f"{workers} workers write the sorted rows", False)
            if [e["sha256"] for e in entries] != [hashlib.sha256(d.read_bytes()).hexdigest() for d in dsts]:
                check("each entry's sha256 is its file's", False)
            if len(list(dsts[0].parent.iterdir())) != 2:
                check("no scratch left beside the files", False)
        check("1, 2, 3 and 7 workers write the sorted rows, and the same bytes", len(seen) == 1)

        write = sbi.pq_glue.write_parquet
        sbi.pq_glue.write_parquet = lambda data, dst, **kw: write(data.slice(0, data.num_rows - 1) if "00003" in str(dst) else data, dst, **kw)
        dst = Path("bad") / "part.parquet"
        caught = raises(lambda: sbi._write_and_check_indexed(Table.LABEL, "t", t, idx, ids, t.schema, [n], [dst], max(1, n // 9), 3), "00003.parquet")
        sbi.pq_glue.write_parquet = write
        check("a row group written a row short is caught by its readback, no part file made, no scratch left",
              caught and not list(Path("bad").iterdir()))


if __name__ == "__main__":
    main()
