"""check_page_index.py against files whose pages are known:

- a file parquet-rs 60.0.0 wrote with the fault (kept here, so the check is tested whatever
  parquet-rs is installed);
- random nested tables written by pq-glue's writer, the one the published files are written
  by, a page to each column of a row group, so the pages at fault can be worked out from the
  Arrow data alone: exactly those with parquet-rs before 60.2.0, none from it on;
- the same tables written by pyarrow, with data pages of both versions: none;
- glued files (pq_glue.concat copies the page indexes it is given): as their inputs;
- a page counted by its own levels where its column index has no histogram, and not known
  where the file has no offset index to find it by;
- files cut short or not Parquet: refused, never passed as clean.

    .venv/bin/python scripts/test_page_index.py
"""

import base64
import contextlib
import io
import random
import re
import sys
import tempfile
import zlib
from pathlib import Path

import pq_glue
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_page_index as cpi  # noqa: E402

# Four rows of the list [null, 7]: 8 entries, 4 of them null, as many as the rows
FAULTY = (
    'c-n1J%}T>S5T2}|?xA2R&XR>7MKCD%Q<WAGJ*?H*YQ<U*(TkK4+CsIORHHtHN1wsFFX6L@K7rtDH>nqAm)ZIG=9`(2hH9>%jSkM$'
    'ks(Y2EWEG&<hcTv1S1GIi-je^IGDjqf|z;&V3eJBo6!2}3%H!NqziPBNx`MhxvT(i4$>19YzocAWWAbgh2bE+irU@ax`hmi%w>-e'
    'wa?VI2~)IPyWfk3ltFu*xsyRZxDIZHK%AcReDKhgMaVdElgdWW6oOgdh`xBS{EE*#m!~WIS%NS86V2s7F43OOs3#c=wio~A2k~Ly'
    'jCi$h9f+R$oLbBP?d4`wvw3p9Wp;5ttyL|hjv_f#Mvjz<Rk@=Mb*QXUyGiDhe5Gp2gwmH}f2=kd#P=9$^Ej#6-K)f7Xw?vDCoMYD'
    '&R$0~k`ZbN>4kC9-nF)V$|GKyBQ~jY=!DLc9`p;B=LHki^H;miq<6rTx2^E*J{T^CQT`zaqu$^qUn;E7k)B82_1gky&>!{-$a#8>'
)

NESTED = pa.struct([("a", pa.large_string()), ("b", pa.large_list(pa.struct([("c", pa.int64()), ("d", pa.float64())])))])
SCHEMA = pa.schema([("id", pa.int64()), ("s", pa.large_string()), ("xs", pa.large_list(pa.int64())), ("n", pa.large_list(NESTED))])


def some(rng, make, null):
    return None if rng.random() < null else make()


def table(rng: random.Random, rows: int) -> pa.Table:
    """Rows whose nulls, empty lists and lengths each have odds of their own, so a page's
    nulls are often its rows."""
    p, q, n = (rng.choice((0, 0.2, 0.5, 0.9, 1)) for _ in range(3))
    size = lambda: rng.randint(0, rng.choice((1, 2, 3)))  # noqa: E731
    leaf = lambda: {"c": some(rng, lambda: rng.randrange(9), p), "d": some(rng, rng.random, q)}  # noqa: E731
    item = lambda: {"a": some(rng, lambda: rng.choice("xyz"), q),  # noqa: E731
                    "b": some(rng, lambda: [some(rng, leaf, n / 2) for _ in range(size())], n / 2)}
    return pa.Table.from_pylist([{
        "id": i,
        "s": some(rng, lambda: rng.choice("xyz"), p),
        "xs": some(rng, lambda: [some(rng, lambda: rng.randrange(9), q) for _ in range(size())], n / 2),
        "n": some(rng, lambda: [some(rng, item, n / 2) for _ in range(size())], n / 2),
    } for i in range(rows)], schema=SCHEMA)


def counts(values: list, path: tuple) -> tuple[int, int]:
    """The entries and the values of a leaf of these rows: a list's items each count, and a
    null or an empty list, or a null struct, is one entry with no value."""
    entries = held = 0
    for v in values:
        if v is None or v == []:
            e, h = 1, 0
        elif isinstance(v, list):
            e, h = counts(v, path)
        elif isinstance(v, dict):
            e, h = counts([v[path[0]]], path[1:])
        else:
            e, h = 1, 1
        entries, held = entries + e, held + h
    return entries, held


LEAVES = {"id": ("id",), "s": ("s",), "xs.list.element": ("xs",), "n.list.element.a": ("n", "a"),
          "n.list.element.b.list.element.c": ("n", "b", "c"), "n.list.element.b.list.element.d": ("n", "b", "d")}


def expected(groups: list[pa.Table]) -> set:
    """The (row group, leaf) pages with as many nulls as rows that hold values all the same."""
    out = set()
    for g, t in enumerate(groups):
        for leaf, (column, *path) in LEAVES.items():
            entries, held = counts(t[column].to_pylist(), tuple(path))
            if held and entries - held == t.num_rows:
                out.add((g, leaf))
    return out


def found(r: cpi.Report) -> set:
    assert not r.unknown, r.unknown
    return {(w.row_group, w.column) for w in r.wrong}


def fixed(created_by: str) -> bool:
    return tuple(map(int, re.search(r"parquet-rs version (\d+)\.(\d+)", created_by).groups())) >= (60, 2)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        kept = tmp / "kept.parquet"
        kept.write_bytes(data := zlib.decompress(base64.b85decode(FAULTY)))
        for levels in (False, True):
            (w,) = cpi.check_file(kept, levels).wrong
            assert (w.column, w.page, w.first_row, w.rows, w.entries, w.nulls, w.values) == ("xs.list.element", 0, 0, 4, 8, 4, 4), w
        assert pq.read_table(kept)["xs"].to_pylist() == [[None, 7]] * 4
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert cpi.main([str(kept)]) == 1
        assert "holds 4 values (8 entries, 4 nulls, rows 0 to 3)" in out.getvalue()

        # No histogram: by the page's levels; no offset index either: told as not known
        parse = cpi._struct
        for offsets, wrong, unknown in (True, 1, 0), (False, 0, 1):

            def without(b, i=0):
                tree = parse(b, i)
                if isinstance(tree.get(7), list):  # (a column index's histograms)
                    del tree[7]
                for group in tree.get(4, []) if 2 in tree and isinstance(tree.get(4), list) else []:
                    for chunk in group[1] if not offsets else []:
                        chunk.pop(4)
                return tree

            cpi._struct = without
            try:
                r = cpi.check_file(kept)
            finally:
                cpi._struct = parse
            assert (len(r.wrong), len(r.unknown)) == (wrong, unknown), (offsets, r)
        for cut in (0, 3, 11, len(data) // 2, len(data) - 1):
            kept.write_bytes(data[:cut])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                assert cpi.main([str(kept)]) == 2, cut

        rng, faults, pages = random.Random(60), 0, 0
        for case in range(150):
            groups = [table(rng, 12) for _ in range(3)]
            t = pa.concat_tables(groups)
            ours, glued = tmp / "ours.parquet", tmp / "glued.parquet"
            pq_glue.write_parquet(t, ours, engine="parallel", row_group_size=12)
            assert pq.read_table(ours).cast(SCHEMA).equals(t), case
            r = cpi.check_file(ours, levels=True)
            want = expected(groups)
            assert found(r) == (set() if fixed(r.created_by) else want), (case, r.created_by, found(r) ^ want)
            faults, pages = faults + len(want), pages + r.n["pages"]
            pq_glue.concat([str(ours), str(ours)], str(glued))
            twice = found(r) | {(g + 3, leaf) for g, leaf in found(r)}
            assert found(cpi.check_file(glued, levels=True)) == twice, case
            for version in "1.0", "2.0":
                theirs = tmp / "theirs.parquet"
                pq.write_table(t, theirs, row_group_size=12, write_page_index=True, data_page_version=version)
                assert not found(cpi.check_file(theirs, levels=True)), (case, version)
        assert faults > 100, faults
    print(f"page index check: {faults} pages of {pages} have as many nulls as rows and hold values: "
          f"{'none marked null' if fixed(r.created_by) else 'each found'} ({r.created_by})")


if __name__ == "__main__":
    main()
