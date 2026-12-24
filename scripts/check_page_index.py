#!/usr/bin/env python3
"""Find Parquet pages whose page index says "all null" though they hold values.

parquet-rs before 60.2.0 marks a data page as null (ColumnIndex.null_pages) when its nulls
are as many as its *rows*, where the format means as many as its *values*. The two counts
are the same for a column with no list above it. Under a list they are not, so a page of
lists can hold values and be marked null all the same: a reader that prunes pages by their
min and max may then skip it, and silently lose its rows. The same comparison leaves the
opposite case, a page of nulls alone with more nulls than rows, without a column index at
all: nothing is lost by that but pruning.

For each data page marked null, its values are counted, from the first of these the file has:

- the page's definition level histogram in the column index (parquet-rs writes it): the
  entries at the greatest level are the values;
- the page's own definition levels, decoded, where it has none.

Never from a null count: writers differ in what they count (pyarrow leaves out a null or
empty list, parquet-rs does not), so a page's entries less its nulls need not be its values.

So a file parquet-rs wrote is told by its footer and page indexes alone, no page read.
`--levels` decodes every marked page's levels as well, and says if its histogram disagrees.

    python scripts/check_page_index.py FILE_OR_DIR... [--levels] [--json]

Exits 1 if any page is wrongly marked, 2 if none is but some could not be told or read.
"""

import argparse
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

if __name__ == "__main__":  # (from a checkout, installed or not)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402

from wikidata.partitioning.rowgroups import MAGIC, STRUCT, _value, _varint  # noqa: E402

REPEATED, REQUIRED = 2, 0  # FieldRepetitionType
CODECS = {1: "snappy", 2: "gzip", 4: "brotli", 6: "zstd", 7: "lz4_raw"}  # CompressionCodec
RLE = 3  # Encoding


def _struct(b: bytes, i: int = 0) -> dict:
    """A thrift struct's fields by id, nested structs and lists of them likewise."""
    return _tree(_value(b, i, STRUCT)[0], STRUCT)


def _tree(v, t):
    if t == STRUCT:
        return {fid: _tree(x, ft) for fid, ft, x in v}
    if isinstance(v, tuple):  # a list: its element type and its items
        return [_tree(x, v[0]) for x in v[1]]
    return v


@dataclass
class Wrong:
    """A page marked null that holds values."""

    row_group: int
    column: str
    page: int
    first_row: int
    rows: int
    entries: int | None
    nulls: int | None
    values: int


@dataclass
class Report:
    created_by: str | None = None
    rows: int = 0
    row_groups: int = 0
    n: Counter = field(default_factory=Counter)
    wrong: list[Wrong] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def _leaves(schema: list[dict]) -> list[tuple[str, int, int]]:
    """Each leaf column's path, greatest definition level and greatest repetition level."""
    out, i = [], 1

    def walk(path, d, r):
        nonlocal i
        e = schema[i]
        i += 1
        rep = e.get(3, REQUIRED)
        path = (*path, e[4].decode())
        d, r = d + (rep != REQUIRED), r + (rep == REPEATED)
        if children := e.get(5):
            for _ in range(children):
                walk(path, d, r)
        else:
            out.append((".".join(path), d, r))

    for _ in range(schema[0].get(5, 0)):
        walk((), 0, 0)
    return out


def _count(levels: bytes, entries: int, greatest: int) -> int:
    """How many of a page's `entries` levels (the RLE and bit-packing hybrid) are `greatest`."""
    width, i, n, found = greatest.bit_length(), 0, 0, 0
    while n < entries:
        head, i = _varint(levels, i)
        if head & 1:
            size = (head >> 1) * width
            bits = np.unpackbits(np.frombuffer(levels, np.uint8, size, i), bitorder="little").reshape(-1, width)
            run = (bits @ (1 << np.arange(width)))[: entries - n]
            n, found, i = n + len(run), found + int((run == greatest).sum()), i + size
        else:
            size = (width + 7) // 8
            run = min(head >> 1, entries - n)
            if not run:
                raise ValueError("an empty run of levels")
            n, found, i = n + run, found + run * (int.from_bytes(levels[i : i + size], "little") == greatest), i + size
    return found


def _by_levels(read, location: dict, codec: int, max_def: int, max_rep: int) -> tuple[int, int]:
    """A data page's entries and its values, by its definition levels."""
    page = read(location[1], location[2])
    fields, i = _value(page, 0, STRUCT)
    h, body = _tree(fields, STRUCT), page[i:]
    if v2 := h.get(8):  # (levels before the data, never compressed)
        entries, levels = v2[1], body[v2[6] : v2[6] + v2[5]]
    elif v1 := h.get(5):
        if max_def and v1[3] != RLE or max_rep and v1[4] != RLE:
            raise ValueError("levels not in RLE")
        entries = v1[1]
        if codec:
            body = pa.decompress(body, h[2], CODECS[codec], asbytes=True)
        at = 4 + struct.unpack_from("<I", body)[0] if max_rep else 0
        levels = body[at + 4 : at + 4 + struct.unpack_from("<I", body, at)[0]] if max_def else b""
    else:
        raise ValueError(f"no data page at {location[1]}")
    return entries, _count(levels, entries, max_def) if max_def else entries


def check(read, size: int, levels: bool = False) -> Report:
    """`read(offset, length)` gives a file's bytes; `size` is its length."""
    if size < 12:
        raise ValueError("not a Parquet file")
    tail = read(size - 8, 8)
    n = struct.unpack("<I", tail[:4])[0]
    if tail[4:] != MAGIC or n + 12 > size:
        raise ValueError("not a Parquet file, or its footer is encrypted or cut short")
    footer = _struct(read(size - 8 - n, n))
    leaves = _leaves(footer[2])
    groups = footer.get(4, [])
    out = Report(footer.get(6, b"").decode() or None, footer[3], len(groups))
    for g, group in enumerate(groups):
        if len(group[1]) != len(leaves):
            raise ValueError(f"row group {g}: {len(group[1])} columns, {len(leaves)} in the schema")
        for chunk, (name, max_def, max_rep) in zip(group[1], leaves):
            out.n["chunks"] += 1
            out.n["chunks_under_lists"] += max_rep > 0
            if 6 not in chunk:
                # An offset index alone: the writer gave the column index up
                out.n["chunks_offset_index_only"] += 4 in chunk
                out.n["chunks_no_page_index"] += 4 not in chunk
                continue
            index = _struct(read(chunk[6], chunk[7]))
            marked = index[1]
            nulls = index.get(5)
            pages = len(marked)
            where = _struct(read(chunk[4], chunk[5]))[1] if 4 in chunk else None
            if where is not None and len(where) != pages:
                raise ValueError(f"row group {g}, {name}: {pages} pages in its column index, {len(where)} in its offset index")
            hist = index.get(7)
            if hist and len(hist) != pages * (max_def + 1):
                raise ValueError(f"row group {g}, {name}: a definition level histogram of {len(hist)} for {pages} pages")
            out.n["pages"] += pages
            out.n["pages_under_lists"] += pages if max_rep else 0
            for p, null in enumerate(marked):
                if not null:
                    continue
                out.n["pages_marked_null"] += 1
                page_nulls = nulls[p] if nulls else None
                entries = values = None
                if hist:
                    of_page = hist[p * (max_def + 1) : (p + 1) * (max_def + 1)]
                    entries, values = sum(of_page), of_page[max_def]
                if where is not None and (levels or values is None):
                    decoded = _by_levels(read, where[p], chunk[3][4], max_def, max_rep)
                    if values is not None and decoded != (entries, values):
                        raise ValueError(f"row group {g}, {name}, page {p}: its levels and its histogram disagree")
                    out.n["pages_decoded"] += 1
                    entries, values = decoded
                if values is None:
                    out.unknown.append(f"row group {g}, {name}, page {p}")
                elif values:
                    first = where[p].get(3, 0) if where else -1
                    end = (where[p + 1][3] if p + 1 < pages else group[3]) if where else -1
                    out.wrong.append(Wrong(g, name, p, first, end - first, entries, page_nulls, values))
    return out


def check_file(path: Path, levels: bool = False) -> Report:
    with open(path, "rb") as f:

        def read(at: int, n: int) -> bytes:
            f.seek(at)
            b = f.read(n)
            if len(b) != n:
                raise ValueError(f"cut short at {at}")
            return b

        return check(read, path.stat().st_size, levels)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--levels", action="store_true", help="decode every marked page's levels too")
    ap.add_argument("--json", action="store_true", help="a line of JSON for each file")
    a = ap.parse_args(argv)
    files = [f for p in a.paths for f in (sorted(p.rglob("*.parquet")) if p.is_dir() else [p])]
    if not files:
        ap.error("no Parquet files there")
    total, writers = Counter(), Counter()
    for f in files:
        try:
            r = check_file(f, a.levels)
        except (ValueError, KeyError, IndexError, struct.error, OSError, pa.ArrowException) as e:
            total["files_unread"] += 1
            print(f"{f}: not read: {e!r}", file=sys.stderr)
            continue
        writers[r.created_by] += 1
        total.update(r.n)
        total.update(files=1, rows=r.rows, row_groups=r.row_groups, pages_wrong=len(r.wrong), pages_unknown=len(r.unknown))
        if a.json:
            print(json.dumps({"file": str(f), "created_by": r.created_by, "rows": r.rows, **r.n,
                              "wrong": [vars(w) for w in r.wrong], "unknown": r.unknown}))
        else:
            for w in r.wrong:
                print(f"{f}: row group {w.row_group}, {w.column}, page {w.page}: marked null, "
                      f"holds {w.values} values ({w.entries} entries, {w.nulls} nulls, rows {w.first_row} to {w.first_row + w.rows - 1})")
            for u in r.unknown:
                print(f"{f}: {u}: marked null, its values not known")
    out = sys.stderr if a.json else sys.stdout
    for k in ("files", "files_unread", "rows", "row_groups", "chunks", "chunks_under_lists", "chunks_no_page_index",
              "chunks_offset_index_only", "pages", "pages_under_lists", "pages_marked_null", "pages_decoded",
              "pages_wrong", "pages_unknown"):
        print(f"{k:26} {total[k]:>14,}", file=out)
    for w, c in writers.most_common():
        print(f"written by {w}: {c:,} files", file=out)
    return 1 if total["pages_wrong"] else 2 if total["pages_unknown"] or total["files_unread"] else 0


if __name__ == "__main__":
    sys.exit(main())
