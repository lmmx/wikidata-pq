"""Independent full-output parity fingerprint over a bench/full stand-in Hub directory.

Computes Polars streaming ordered row+schema fingerprints for every published table and
partition key in both `main` and `scholar` repos under `fakehub/`, independent of Parquet
byte layout, compression, row-group splits, or page layout.

Usage:
    parity_full.py fingerprint <fakehub_dir> <release> <out.json>
    parity_full.py compare <a.json> <b.json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fingerprint(fakehub: Path, release: str) -> dict:
    import polars as pl
    import pyarrow.parquet as pq

    rev = f"build-{release}"
    tables: dict[str, dict] = {}
    for repo_dir in sorted(fakehub.iterdir()):
        if not repo_dir.is_dir() or repo_dir.name.startswith("."):
            continue
        rev_dir = repo_dir / rev
        if not rev_dir.is_dir():
            continue
        by_key: dict[str, list[Path]] = defaultdict(list)
        for p in sorted(rev_dir.rglob("*.parquet")):
            rel = p.relative_to(rev_dir)
            key = str(rel.parent)
            by_key[key].append(p)
        repo_name = repo_dir.name.split("__", 1)[-1]
        for key, files in sorted(by_key.items()):
            lf = pl.scan_parquet(files).with_row_index("_row")
            row = pl.struct(pl.all())
            df = (
                lf.select(
                    pl.len().alias("n"),
                    row.hash(seed=0).sum().alias("h0"),
                    row.hash(seed=1).sum().alias("h1"),
                )
                .collect(engine="streaming")
            )
            schemas = [_sha256_bytes(pq.read_schema(f).serialize().to_pybytes()) for f in files]
            if len(set(schemas)) != 1:
                raise RuntimeError(f"Mixed schemas inside {repo_name}/{key}: {schemas}")
            tables[f"{repo_name}/{key}"] = [
                int(df["n"][0]),
                int(df["h0"][0]),
                int(df["h1"][0]),
                schemas[0],
                len(files),
            ]
    return {
        "release": release,
        "polars": pl.__version__,
        "keys": len(tables),
        "tables": tables,
    }


def compare(a: dict, b: dict) -> dict:
    ta, tb = a["tables"], b["tables"]
    all_keys = sorted(set(ta) | set(tb))
    differing = []
    for k in all_keys:
        va, vb = ta.get(k), tb.get(k)
        if va is None or vb is None:
            differing.append({"key": k, "reason": "missing", "a": va, "b": vb})
        elif va[:4] != vb[:4]:
            # Compare rows/hashes/schema; file count is informative separately
            differing.append({"key": k, "reason": "data_or_schema", "a": va, "b": vb})
    part_count_diff = [
        {"key": k, "a_files": ta[k][4], "b_files": tb[k][4]}
        for k in sorted(set(ta) & set(tb))
        if ta[k][4] != tb[k][4] and ta[k][:4] == tb[k][:4]
    ]
    return {
        "ok": len(differing) == 0,
        "keys_a": len(ta),
        "keys_b": len(tb),
        "differing_count": len(differing),
        "differing": differing[:20],
        "part_count_diff_count": len(part_count_diff),
        "part_count_diff": part_count_diff[:20],
    }


def main(argv: list[str]) -> int:
    cmd = argv[1]
    if cmd == "fingerprint":
        fp = fingerprint(Path(argv[2]), argv[3])
        Path(argv[4]).write_text(json.dumps(fp, indent=1, sort_keys=True) + "\n")
        print(f"[parity_full] {fp['keys']} keys fingerprinted -> {argv[4]}")
        return 0
    if cmd == "compare":
        a = json.loads(Path(argv[2]).read_text())
        b = json.loads(Path(argv[3]).read_text())
        rep = compare(a, b)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
