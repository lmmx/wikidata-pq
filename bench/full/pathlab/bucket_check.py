"""Byte parity at fixed thresholds, plus ordered Arrow value parity across layouts."""
import gzip
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from campaign import identity


def branches(out):
    meta = json.loads((out / "meta.json").read_text())
    root = Path(meta["work"]) / "fakehub"
    keys = {}
    for path in sorted(root.glob(f"*/build-{meta['release']}/*/*.parquet")):
        keys.setdefault(str(path.parent.relative_to(root)), []).append(path)
    return keys


def batches(files):
    for f in files:
        yield from pq.ParquetFile(f).iter_batches(batch_size=16384, use_threads=False)


def compare(left, right):
    """Walk mismatched part and batch boundaries without sorting either side."""
    a, b = batches(left), batches(right)
    x, y = next(a, None), next(b, None)
    rows = 0
    while x is not None and y is not None:
        n = min(len(x), len(y))
        if not n or not x.slice(0, n).equals(y.slice(0, n), check_metadata=True):
            raise ValueError(f"schema or values differ near row {rows} of {left[0]}")
        rows += n
        x = next(a, None) if len(x) == n else x.slice(n)
        y = next(b, None) if len(y) == n else y.slice(n)
    if x is not None or y is not None:
        raise ValueError("different row counts")
    return rows


def check(original, folder):
    with gzip.open(folder / "base.json.gz") as f, gzip.open(folder / "both.json.gz") as g:
        ref, after = json.load(f), json.load(g)
    if not ref.get("bucketed") or not after.get("bucketed") or identity(ref) != identity(after):
        raise ValueError("multipart byte parity failed")
    old = json.loads((original / "result.json").read_text())
    if old["dump"]["sha256"] != ref["dump"]["sha256"] or old["outputs"] != ref["outputs"]:
        raise ValueError("different sample")
    a, b = branches(original), branches(folder / "both")
    if not a or a.keys() != b.keys():
        raise ValueError("different key sets")
    tables = {}
    for key in a:
        stats = tables.setdefault(key.split("/")[0], dict(keys=0, rows=0, before=0, after=0))
        stats["keys"] += 1
        stats["rows"] += compare(a[key], b[key])
        stats["before"] += len(a[key])
        stats["after"] += len(b[key])
    return dict(arrow=pa.__version__, original=old["post"]["published_digest"],
                multipart=after["summary"]["digest"], ordered_equal=tables)


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2))
