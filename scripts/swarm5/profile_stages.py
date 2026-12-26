"""Read-only sub-stage micro-profiler for wikidata-pq swarm 5.

Supports:
  --capture-work DIR   Run split-dump on windows24x25m into DIR and glue unsorted
                       main_claims.parquet and scholar_claims.parquet (plus keep
                       routed term files for rowgroups.py profiling).
  --work DIR           Run all Suite C sub-stage micro-profiles against DIR:
                         a. In-memory claims sort (main_claims.parquet)
                         b. Bucketed claims sort (scholar_claims.parquet) + read/write variants
                         c. merge_group / rowgroups.py (1t vs 4t)
                         d. dump.write_chunk on 3 representative chunks
                         e. claims_labels helpers (_group_schema, _footer_decoded) & worker spawn

Does not modify production code. Uses monkey-patching inside this process only.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("WIKIDATA_RELEASE", "20261214")

import numpy as np
import polars as pl
import pq_glue
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from wikidata import claims_labels, compact, config, dump, sort_by_id
from wikidata.config import Table
from wikidata.partitioning import fused, rowgroups

DUMP_PATH = Path("/home/antigravity/.cache/wikidata-pq/swarm5/bench-full/20261214/windows24x25m.json.bz2")


def _rusage_total() -> tuple[float, float]:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime, r.ru_stime


def _rss_mb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _hwm_mb() -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class Timer:
    def __init__(self, stats: dict, name: str):
        self.stats = stats
        self.name = name

    def __enter__(self):
        self.t0 = time.monotonic()
        self.u0, self.s0 = _rusage_total()
        self.rss0 = _rss_mb()
        return self

    def __exit__(self, *exc):
        dt = time.monotonic() - self.t0
        u1, s1 = _rusage_total()
        rss1 = _rss_mb()
        rec = self.stats[self.name]
        rec["calls"] += 1
        rec["wall_s"] += dt
        rec["user_s"] += u1 - self.u0
        rec["sys_s"] += s1 - self.s0
        rec["rss_end_mb"] = max(rec["rss_end_mb"], rss1)
        rec["rss_delta_mb"] = round(rss1 - self.rss0, 1)


def _new_stats() -> dict:
    return defaultdict(
        lambda: {"calls": 0, "wall_s": 0.0, "user_s": 0.0, "sys_s": 0.0, "rss_end_mb": 0.0, "rss_delta_mb": 0.0}
    )


def _print_stats(title: str, stats: dict) -> None:
    print(f"\n=== {title} (peak VmHWM={_hwm_mb():.0f} MB) ===", flush=True)
    rows = sorted(stats.items(), key=lambda kv: kv[0])
    for name, r in rows:
        cpu = r["user_s"] + r["sys_s"]
        print(
            f"  {name:34s} calls={r['calls']:4d} wall={r['wall_s']:7.2f}s "
            f"cpu={cpu:7.2f}s (u={r['user_s']:6.2f} s={r['sys_s']:6.2f}) "
            f"rss_end={r['rss_end_mb']:7.0f}MB delta={r['rss_delta_mb']:+7.1f}MB",
            flush=True,
        )


def _check_written_split(stats: dict, prefix: str, outputs: list[Path], t: pa.Table, schema: pa.Schema, threads: bool) -> None:
    at = 0
    for out in outputs:
        with Timer(stats, f"{prefix}_open"):
            f = pq.ParquetFile(out)
            if not f.schema_arrow.remove_metadata().equals(schema):
                raise RuntimeError(f"{out.name} schema mismatch")
        for g in range(f.metadata.num_row_groups):
            with Timer(stats, f"{prefix}_read_rg"):
                got = f.read_row_group(g, use_threads=threads)
            with Timer(stats, f"{prefix}_equals"):
                if not got.equals(t.slice(at, got.num_rows)):
                    raise RuntimeError(f"{out.name} rg {g} mismatch")
            at += got.num_rows
            del got
            if threads:
                with Timer(stats, f"{prefix}_release"):
                    sort_by_id._release()


def capture_work(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = work_dir / "releases" / "20261214" / "dump"
    dump_dir.mkdir(parents=True, exist_ok=True)
    dst_dump = dump_dir / "wikidata-20261214-all.json.bz2"
    if not dst_dump.exists():
        try:
            os.link(DUMP_PATH, dst_dump)
        except OSError:
            dst_dump.symlink_to(DUMP_PATH)
    env = {
        **os.environ,
        "WIKIDATA_RELEASE": "20261214",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    env.pop("WIKIDATA_SCHOLAR", None)
    py_bin = Path(sys.executable).parent / "split-dump"
    print(f"[capture] running split-dump into {work_dir}", flush=True)
    t0 = time.monotonic()
    subprocess.run([str(py_bin)], cwd=work_dir, env=env, check=True)
    print(f"[capture] split-dump done in {time.monotonic() - t0:.1f}s", flush=True)

    for label, sub in (("main", "20261214"), ("scholar", "20261214-scholar")):
        claims_dir = work_dir / "releases" / sub / "results" / "claims"
        if not claims_dir.is_dir():
            claims_dir = work_dir / "releases" / sub / "data" / "claims"
        files = sorted(claims_dir.glob("chunk_*.parquet"), key=lambda p: int(p.stem.split("_")[1]))
        out = work_dir / f"{label}_claims.parquet"
        print(f"[capture] gluing {len(files)} {label} claims files -> {out}", flush=True)
        rows = pq_glue.concat([str(f) for f in files], str(out))
        meta = pq.read_metadata(out)
        print(f"[capture] {label}_claims.parquet: {rows:,} rows, {out.stat().st_size / 1e6:.1f} MB, {meta.num_row_groups} rgs", flush=True)


def profile_in_memory_claims(src: Path, tmp_dir: Path) -> dict:
    stats = _new_stats()
    plan = sort_by_id.plan_key(Table.CLAIMS, [src])
    meta = pq.read_metadata(src)
    print(
        f"\n--- In-memory claims: {src.name} ({src.stat().st_size / 1e6:.1f} MB, "
        f"{meta.num_rows:,} rows, {meta.num_row_groups} rgs) ---",
        flush=True,
    )
    print(f"Plan: {plan}", flush=True)
    col = sort_by_id.sort_column(Table.CLAIMS)
    out_dir = tmp_dir / "inmem"
    out_dir.mkdir(parents=True, exist_ok=True)

    with Timer(stats, "1_schema"):
        pf = pq.ParquetFile(src)
        schema = pf.schema_arrow.remove_metadata()
    with Timer(stats, "2_pq_glue_read"):
        t = sort_by_id._read_file(src)
    with Timer(stats, "3_sort_indices"):
        idx = pc.sort_indices(t, [(col, "ascending")])
    ids = t.column(col)
    columns = t.columns
    del t
    for k in range(len(columns)):
        c, columns[k] = columns[k], None
        with Timer(stats, "4a_combine_chunks"):
            a = c.chunk(0) if c.num_chunks == 1 else c.combine_chunks()
        del c
        with Timer(stats, "4b_release_pre_take"):
            sort_by_id._release()
        with Timer(stats, "4c_take"):
            columns[k] = a.take(idx)
        del a
    with Timer(stats, "4d_release_post_take"):
        sort_by_id._release()
    with Timer(stats, "4e_table_from_arrays"):
        st = pa.Table.from_arrays(columns, schema=schema)
    with Timer(stats, "4f_check_sort"):
        sort_by_id._check_sort(
            "claims/all", pa.Table.from_arrays([ids], schema=pa.schema([schema.field(col)])), idx, st, col
        )
    del idx, ids, columns
    with Timer(stats, "5_row_group_rows"):
        rg_rows = sort_by_id.row_group_rows(st)
    print(f"  row_group_rows = {rg_rows:,}", flush=True)
    dst = out_dir / "part-0-of-1.parquet"
    with Timer(stats, "6a_to_batches"):
        batches = list(st.to_batches(max_chunksize=rg_rows))
    with Timer(stats, "6b_write_file_parallel"):
        rows = compact._write_file_parallel(dst, schema, batches, rg_rows, sort_by_id._sorting(schema, col))
    del batches
    with Timer(stats, "7_entry_sha256"):
        sort_by_id._entry(dst, rows)
    _check_written_split(stats, "8a_cw_t", [dst], st, schema, threads=True)
    _check_written_split(stats, "8b_cw_1", [dst], st, schema, threads=False)
    del st
    sort_by_id._release()
    _print_stats(f"Suite C-a: In-memory claims ({src.name})", stats)
    return {k: dict(v) for k, v in stats.items()}


def profile_bucketed_claims(src: Path, tmp_dir: Path) -> dict:
    stats = _new_stats()
    plan = sort_by_id.plan_key(Table.CLAIMS, [src])
    meta = pq.read_metadata(src)
    print(
        f"\n--- Bucketed claims: {src.name} ({src.stat().st_size / 1e6:.1f} MB, "
        f"{meta.num_rows:,} rows, {meta.num_row_groups} rgs) ---",
        flush=True,
    )
    print(f"Plan: {plan}", flush=True)
    col = sort_by_id.sort_column(Table.CLAIMS)
    bdir = tmp_dir / "buckets"
    out_dir = tmp_dir / "bout"
    bdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Timer(stats, "b1_boundaries"):
        bounds, counted = sort_by_id._boundaries([src], col, plan.buckets, Table.CLAIMS)
    print(f"  buckets={len(counted)} rows={counted}", flush=True)
    schema = sort_by_id._schema([src], Table.CLAIMS)
    flush_rows = plan.rows_for(config.SORT_BUCKET_WRITE_BYTES)
    with Timer(stats, "b2_bucket_source"):
        entry = sort_by_id._bucket_source(Table.CLAIMS, src, 0, 1, bdir, bounds, schema, flush_rows)
    parts = sort_by_id._bucket_parts(
        bdir, [src], {"bounds": bounds, "rows": counted, "sources": [src.name], "fragments": 1}, {src.name: entry}
    )

    # Compare read methods on bucket 0's direct row groups
    i = 0
    lo = bounds[i - 1] if i else None
    hi = bounds[i] if i < len(bounds) else None
    direct_rgs = [g for _, _, _, groups in parts[i] for g, _, direct in groups if direct]
    print(f"  bucket 0: {len(direct_rgs)} direct rgs of {meta.num_row_groups}", flush=True)
    if direct_rgs:
        with Timer(stats, "r1_pyarrow_rg_threads"):
            pf = pq.ParquetFile(src)
            ts = [pf.read_row_group(g, use_threads=True) for g in direct_rgs]
            del ts
            sort_by_id._release()
        with Timer(stats, "r2_pyarrow_rg_1thread"):
            pf = pq.ParquetFile(src)
            ts = [pf.read_row_group(g, use_threads=False) for g in direct_rgs]
            del ts
            sort_by_id._release()
        with Timer(stats, "r3_pq_glue_row_groups"):
            t_pg = pq_glue.read_parquet(src, row_groups=direct_rgs)
            del t_pg
            sort_by_id._release()

    with Timer(stats, "b3_read_bucket_0"):
        bt = sort_by_id._read_bucket("claims/all b0", parts[i], schema, col, lo, hi, False)
    with Timer(stats, "b4_sorted_bucket_0"):
        st = sort_by_id._sorted([bt], col, "claims/all b0")
    with Timer(stats, "b5_rg_rows_bucket_0"):
        rg_rows = sort_by_id.row_group_rows(st)

    dst_par = out_dir / "final-par.parquet"
    dst_nat = out_dir / "final-nat.parquet"
    sorting = [(c.column_index, c.descending, c.nulls_first) for c in sort_by_id._sorting(schema, col)]
    enc = compact.column_encoding(schema)
    with Timer(stats, "b6a_write_parallel_default"):
        pq_glue.write_parquet(
            st, dst_par, engine="parallel", row_group_size=rg_rows, compression="zstd",
            compression_level=3, content_defined_chunking=True, sorting_columns=sorting, column_encoding=enc,
        )
    with Timer(stats, "b6b_write_native_1thread"):
        pq_glue.write_parquet(
            st, dst_nat, engine="native", row_group_size=rg_rows, compression="zstd",
            compression_level=3, content_defined_chunking=True, sorting_columns=sorting, column_encoding=enc,
        )
    _check_written_split(stats, "b7_cw_1", [dst_par], st, schema, threads=False)
    del st
    sort_by_id._release()
    _print_stats(f"Suite C-b: Bucketed claims ({src.name}, bucket 0)", stats)
    return {k: dict(v) for k, v in stats.items()}


def profile_rowgroups(work_dir: Path, tmp_dir: Path) -> dict:
    stats = _new_stats()
    data_dir = work_dir / "releases" / "20261214" / "data"
    if not data_dir.is_dir():
        print(f"[rowgroups] no data dir at {data_dir}", flush=True)
        return {}
    for table_name in ("labels", "descriptions", "aliases", "links"):
        tdir = data_dir / table_name
        if not tdir.is_dir():
            continue
        files = sorted(tdir.glob("chunk_*.parquet"), key=lambda p: int(p.stem.split("_")[1]))
        indexes = [fused.built_index(p.parent, p.name) for p in files]
        if not all(idx is not None for idx in indexes):
            print(f"[rowgroups] {table_name}: not all fused", flush=True)
            continue
        for threads in (1, 4):
            out_dir = tmp_dir / f"rg-{table_name}-{threads}t"
            out_dir.mkdir(parents=True, exist_ok=True)
            with Timer(stats, f"{table_name}_{threads}t_footers"):
                footers = [rowgroups.ChunkFooter(p) if keys else None for p, keys in zip(files, indexes)]
            parts: dict[str, list] = {}
            for footer, keys in zip(footers, indexes):
                for key, _, _, _, _, first, n in keys:
                    parts.setdefault(key, []).append((footer, first, n))
            for k in parts:
                (out_dir / k).mkdir(exist_ok=True)
            opened = [f for f in footers if f is not None]
            for f in opened:
                f.fd = os.open(f.path, os.O_RDONLY)
            try:
                with Timer(stats, f"{table_name}_{threads}t_merge"):
                    def do_key(k: str) -> None:
                        try:
                            rowgroups.merge_row_groups(out_dir / k / "g.parquet", parts[k], 1_000_000)
                        except ValueError:
                            rowgroups.copy_row_groups(out_dir / k / "g.parquet", [(rowgroups.Footer(f.path), first, n) for f, first, n in parts[k]])
                    if threads == 1:
                        for k in parts:
                            do_key(k)
                    else:
                        with ThreadPoolExecutor(threads) as pool:
                            list(pool.map(do_key, parts))
            finally:
                for f in opened:
                    os.close(f.fd)
                    f.fd = None
    _print_stats("Suite C-c: rowgroups.py (main set, 1t vs 4t)", stats)
    return {k: dict(v) for k, v in stats.items()}


def _noop_worker() -> int:
    import wikidata.sort_by_id  # noqa: F401
    return os.getpid()


def profile_misc() -> dict:
    stats = _new_stats()
    # claims_labels helpers
    df = pl.DataFrame({"field": ["labels"], "ref": ["Q1"], "language": ["en"], "label": ["test"]})
    for _ in range(400):
        with Timer(stats, "cl_group_schema_400x"):
            schema = claims_labels._group_schema(df)
        with Timer(stats, "cl_footer_decoded_400x"):
            claims_labels._footer_decoded(schema, 1000)
    # spawn+import cost of 1 worker
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    with Timer(stats, "spawn_import_sort_by_id_1x"):
        with ProcessPoolExecutor(1, mp_context=ctx, max_tasks_per_child=1) as pool:
            pool.submit(_noop_worker).result()
    _print_stats("Suite C-e: claims_labels helpers & worker spawn", stats)
    return {k: dict(v) for k, v in stats.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-work", type=Path, help="Capture split-dump + unsorted claims into DIR")
    ap.add_argument("--work", type=Path, help="Profile all Suite C sub-stages against DIR")
    ap.add_argument("--out", type=Path, help="Write JSON summary")
    args = ap.parse_args()

    if args.capture_work:
        capture_work(args.capture_work)
        return

    out = {}
    if args.work:
        with tempfile.TemporaryDirectory(prefix="swarm5-prof-") as td:
            td_p = Path(td)
            main_c = args.work / "main_claims.parquet"
            sch_c = args.work / "scholar_claims.parquet"
            if main_c.exists():
                out["main_claims_inmem"] = profile_in_memory_claims(main_c, td_p)
            if sch_c.exists():
                out["scholar_claims_bucketed"] = profile_bucketed_claims(sch_c, td_p)
            out["rowgroups"] = profile_rowgroups(args.work, td_p)
            out["misc"] = profile_misc()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
