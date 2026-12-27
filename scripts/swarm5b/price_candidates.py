#!/usr/bin/env python3
"""Constructor-first micro-benchmark for Swarm 5B candidates M1-M5.

Runs each variant in its own fresh subprocess so peak VmHWM from
/proc/self/status is exact and uncontaminated. Measures wall, user, sys CPU
(via resource.getrusage), peak VmHWM, and exact byte/logical parity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_CLAIMS_DIR = Path("/home/antigravity/.cache/wikidata-pq/swarm5b/prof-claims")
WT_MASTER = Path("/home/antigravity/.cache/wikidata-pq/swarm5b/wt/master")
WT_REPAIRED = Path("/home/antigravity/.cache/wikidata-pq/swarm5b/wt/repaired")
WT_NARROW = Path("/home/antigravity/.cache/wikidata-pq/swarm5b/wt/narrow")


def _vmhwm_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def _measure(fn):
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    res = fn()
    wall = time.perf_counter() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "wall_s": round(wall, 4),
        "user_s": round(ru1.ru_utime - ru0.ru_utime, 4),
        "sys_s": round(ru1.ru_stime - ru0.ru_stime, 4),
        "hwm_mb": round(_vmhwm_mb(), 1),
        "res": res,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def _bucket_plan(sources: list[Path], bdir: Path, n_buckets: int = 6):
    """Build or load a cached bucket_key plan for the given claims parquet files."""
    import pyarrow.parquet as pq
    from wikidata.config import Table
    from wikidata import sort_by_id as sb

    plan_file = bdir / "plan.json"
    if plan_file.exists():
        return json.loads(plan_file.read_text())

    bdir.mkdir(parents=True, exist_ok=True)
    col = sb.sort_column(Table.CLAIMS)
    schema = sb._schema(sources, Table.CLAIMS)
    bounds, est_rows = sb._boundaries(sources, col, n_buckets, Table.CLAIMS)
    flush_rows = sb.plan_key(Table.CLAIMS, sources).rows_for(sb.SORT_BUCKET_WRITE_BYTES)
    bucketed = []
    for j, src in enumerate(sources):
        r = sb._bucket_source(Table.CLAIMS, src, j, len(sources), bdir, bounds, schema, flush_rows)
        bucketed.append(r)
    data = {
        "bounds": bounds,
        "est_rows": est_rows,
        "bucketed": bucketed,
        "n_buckets": n_buckets,
        "sources": [str(s) for s in sources],
        "flush_rows": flush_rows,
    }
    plan_file.write_text(json.dumps(data, indent=2) + "\n")
    return data


def _parts_for_bucket(bdir: Path, plan: dict, bi: int):
    from wikidata import sort_by_id as sb

    sources = [Path(s) for s in plan["sources"]]
    n_sources = len(sources)
    parts = []
    for j, src in enumerate(sources):
        binfo = plan["bucketed"][j]
        digest = binfo["digests"][bi]
        frag = bdir / sb._fragment_name(bi, j, n_sources) if digest is not None else None
        groups = []
        for g, rg in enumerate(binfo["row_groups"]):
            if bi in rg["buckets"]:
                k = rg["buckets"].index(bi)
                rows = rg["rows"][k]
                direct = bi in rg["direct"]
                groups.append((g, rows, direct))
        if groups:
            parts.append((src, frag, digest, groups))
    bounds = plan["bounds"]
    lo = None if bi == 0 else bounds[bi - 1]
    hi = None if bi == len(bounds) else bounds[bi]
    want_rows = sum(binfo["rows"][bi] for binfo in plan["bucketed"])
    return parts, lo, hi, want_rows


def _filter_rg(rg, col: str, lo: str | None, hi: str | None):
    import pyarrow.compute as pc

    ids = rg.column(col)
    keep = pc.is_valid(ids)
    if lo is not None:
        keep = pc.and_(keep, pc.greater_equal(ids, lo))
    if hi is not None:
        keep = pc.and_(keep, pc.less(ids, hi))
    return rg if (pc.sum(keep).as_py() or 0) == rg.num_rows else rg.filter(keep)


def _worker_m1(variant: str, bdir: Path, bi: int):
    from concurrent.futures import ThreadPoolExecutor
    import pq_glue
    import pyarrow as pa
    import pyarrow.parquet as pq
    from wikidata.config import Table
    from wikidata import sort_by_id as sb

    plan = json.loads((bdir / "plan.json").read_text())
    sources = [Path(s) for s in plan["sources"]]
    schema = sb._schema(sources, Table.CLAIMS)
    col = sb.sort_column(Table.CLAIMS)
    parts, lo, hi, want_rows = _parts_for_bucket(bdir, plan, bi)

    def run():
        out = []
        for src, frag, digest, groups in parts:
            spilled = schema.empty_table()
            if frag is not None:
                data = frag.read_bytes()
                if sb._digest(data) != digest:
                    raise RuntimeError(f"bad fragment digest {frag}")
                spilled = sb._read_streams(data, schema)
            direct_rgs = [g for g, _, d in groups if d]
            rg_rows_total = {g: pq.ParquetFile(src).metadata.row_group(g).num_rows for g in direct_rgs} if "skipf" in variant else {}
            filtered_by_rg = {}

            if variant == "M1-master":
                pf = pq.ParquetFile(src)
                for g, _, d in groups:
                    if d:
                        rg = pf.read_row_group(g, use_threads=True).replace_schema_metadata()
                        filtered_by_rg[g] = _filter_rg(rg, col, lo, hi)
            elif variant.startswith("M1-pqglue-b"):
                bsz = int(variant.split("-b")[1])
                for off in range(0, len(direct_rgs), bsz):
                    batch = direct_rgs[off : off + bsz]
                    bt = pq_glue.read_parquet(src, row_groups=batch).replace_schema_metadata()
                    bcols, bschema = bt.columns, bt.schema
                    for k, g_id in enumerate(batch):
                        rg = pa.Table.from_arrays([c.chunk(k) for c in bcols], schema=bschema)
                        filtered_by_rg[g_id] = _filter_rg(rg, col, lo, hi)
                        del rg
                    del bt, bcols
            elif variant.startswith("M1-par-pa-"):
                # format: M1-par-pa-t{N}-mmap{0|1}[-skipf]
                parts_v = variant.split("-")
                nt = int(parts_v[3][1:])
                use_mmap = parts_v[4] == "mmap1"
                skipf = "skipf" in variant
                direct_planned = {g: r for g, r, d in groups if d}

                def _read_one(g_id: int):
                    pf_t = pq.ParquetFile(src, memory_map=use_mmap)
                    rg = pf_t.read_row_group(g_id, use_threads=False).replace_schema_metadata()
                    if skipf and rg.num_rows == direct_planned[g_id]:
                        return g_id, rg
                    return g_id, _filter_rg(rg, col, lo, hi)

                with ThreadPoolExecutor(nt) as pool:
                    for g_id, rg in pool.map(_read_one, direct_rgs):
                        filtered_by_rg[g_id] = rg
            else:
                raise ValueError(variant)

            at = 0
            for g, rows, d in groups:
                if d:
                    part = filtered_by_rg.pop(g)
                else:
                    part, at = spilled.slice(at, rows), at + rows
                if part.num_rows != rows:
                    raise RuntimeError(f"row mismatch rg {g}: {part.num_rows} != {rows}")
                out.append(part)
            if at != spilled.num_rows:
                raise RuntimeError("spilled mismatch")

        t = pa.concat_tables(out) if out else schema.empty_table()
        assert t.num_rows == want_rows
        # Deterministic content hash across rows: IPC stream blake2b over first/mid/last RG or row count + schema + col checksums
        h = hashlib.sha256()
        for c_i in range(t.num_columns):
            h.update(t.column_names[c_i].encode())
        h.update(str(t.num_rows).encode())
        # Hash full table via IPC stream in chunks (outside timed region!)
        return t

    m = _measure(run)
    t = m.pop("res")
    # Compute full exact logical hash outside timed region
    h = hashlib.blake2b(digest_size=16)
    for b in t.to_batches(max_chunksize=50_000):
        buf = pa.BufferOutputStream()
        with pa.ipc.new_stream(buf, t.schema) as w:
            w.write_batch(b)
        h.update(buf.getvalue().to_pybytes())
    m["rows"] = t.num_rows
    m["blake2b"] = h.hexdigest()
    m["n_chunks"] = len(t.column(0).chunks)
    return m


def _sample_col_zero_combine(c: pa.ChunkedArray, indices: list[int], chunk_starts: list[int]):
    from bisect import bisect_right
    import pyarrow as pa

    locs = []
    for g in indices:
        ci = bisect_right(chunk_starts, g) - 1
        locs.append((ci, g - chunk_starts[ci]))
    return pa.concat_arrays([c.chunk(ci).slice(ri, 1) for ci, ri in locs])


def _worker_m2(variant: str, bdir: Path, outdir: Path, bi: int):
    from bisect import bisect_right
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import pq_glue
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from wikidata.config import Table
    from wikidata import sort_by_id as sb

    plan = json.loads((bdir / "plan.json").read_text())
    sources = [Path(s) for s in plan["sources"]]
    schema = sb._schema(sources, Table.CLAIMS)
    col = sb.sort_column(Table.CLAIMS)
    parts, lo, hi, want_rows = _parts_for_bucket(bdir, plan, bi)
    dst = outdir / f"{variant}-b{bi}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)

    # Read bucket first (same baseline reader for fair M2 comparison)
    t_read0 = time.perf_counter()
    t = sb._read_bucket(f"scholar/claims b{bi}", parts, schema, col, lo, hi, False)
    read_s = time.perf_counter() - t_read0
    assert t.num_rows == want_rows
    est_decoded = sb.decoded_bytes(t)
    eff_rg_rows = max(1, int(sb.COMPACT_ROW_GROUP_BYTES * t.num_rows / max(est_decoded, 1)))
    sorting = sb._sorting(schema, col)
    sorting_tups = [(c.column_index, c.descending, c.nulls_first) for c in sorting]
    from wikidata.partitioning.core import column_encoding
    encodings = column_encoding(schema)

    t_box = [t]
    del t

    def run():
        t_cur = t_box.pop()
        if variant == "M2-master":
            t_s = sb._sorted([t_cur], col, f"b{bi}")
            del t_cur
            n_w = sb._write_file_parallel(dst, schema, t_s.to_batches(max_chunksize=eff_rg_rows), eff_rg_rows, sorting)
            sb._check_written(f"b{bi}", [dst], t_s, schema, threads=False)
            return {"rows": n_w, "eff_rg_rows": eff_rg_rows}

        elif variant.startswith("M2-repaired-w"):
            nw = int(variant.split("-w")[1])
            idx = pc.sort_indices(t_cur, [(col, "ascending")])
            ids_col = t_cur.column(col)
            sorted_ids = ids_col.take(idx)
            sb._check_sort(
                f"b{bi}",
                pa.Table.from_arrays([ids_col], schema=pa.schema([schema.field(col)])),
                idx,
                pa.Table.from_arrays([sorted_ids], schema=pa.schema([schema.field(col)])),
                col,
            )
            del sorted_ids
            entries = sb._write_and_check_indexed(
                Table.CLAIMS, f"b{bi}", t_cur, idx, schema, [want_rows], [dst], eff_rg_rows,
                threads=False, with_sha=False, write_workers=nw,
            )
            return {"rows": entries[0]["rows"], "eff_rg_rows": eff_rg_rows}

        elif variant == "M2-repaired-breakdown-w1":
            from wikidata import compact as _compact
            idx = pc.sort_indices(t_cur, [(col, "ascending")])
            ids_col = t_cur.column(col)
            sorted_ids = ids_col.take(idx)
            sb._check_sort(
                f"b{bi}",
                pa.Table.from_arrays([ids_col], schema=pa.schema([schema.field(col)])),
                idx,
                pa.Table.from_arrays([sorted_ids], schema=pa.schema([schema.field(col)])),
                col,
            )
            del sorted_ids, ids_col
            ct = sb._try_chunked_table(t_cur)
            cs = sb._chunk_starts(t_cur) if ct is not None and t_cur.num_rows > 0 else None
            tmp_dir = dst.parent / f".{dst.name}.rgs"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            take_s = chk_g_s = write_s = v_read_f_s = v_read_t_s = v_eq_s = 0.0
            rg_files = []
            pos = 0
            rg_i = 0
            while pos < want_rows:
                take_n = min(eff_rg_rows, want_rows - pos)
                rg_path = tmp_dir / f"rg-{rg_i:05d}.parquet"
                idx_slice = idx.slice(pos, take_n)
                t0 = time.perf_counter()
                rg_tbl = sb._take_batch(ct, t_cur.columns, schema, idx_slice)
                take_s += time.perf_counter() - t0
                if ct is not None:
                    t0 = time.perf_counter()
                    sb._check_gathered(f"b{bi} rg{rg_i}", t_cur, idx_slice, rg_tbl, col, cs)
                    chk_g_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                pq_glue.write_parquet(
                    rg_tbl,
                    rg_path,
                    engine="native",
                    row_group_size=max(1, eff_rg_rows),
                    compression="zstd",
                    compression_level=3,
                    content_defined_chunking=True,
                    sorting_columns=sorting_tups or None,
                    column_encoding=encodings,
                )
                write_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                rg_pf = pq.ParquetFile(rg_path)
                got = rg_pf.read_row_group(0, use_threads=False)
                v_read_f_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                got_t = pq.ParquetFile(rg_path).read_row_group(0, use_threads=True)
                v_read_t_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                if not got.equals(rg_tbl):
                    raise RuntimeError("rg verify mismatch")
                v_eq_s += time.perf_counter() - t0
                del got, got_t, rg_tbl
                rg_files.append(rg_path)
                pos += take_n
                rg_i += 1
            t0 = time.perf_counter()
            if len(rg_files) == 1:
                rg_files[0].replace(dst)
            else:
                pq_glue.concat([str(p) for p in rg_files], str(dst))
                _compact._check_glued(Table.CLAIMS, "all", rg_files, dst, schema)
            concat_chk_s = time.perf_counter() - t0
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return {
                "rows": want_rows,
                "eff_rg_rows": eff_rg_rows,
                "n_rgs": len(rg_files),
                "take_s": round(take_s, 3),
                "check_gather_s": round(chk_g_s, 3),
                "write_s": round(write_s, 3),
                "verify_pa_read_false_s": round(v_read_f_s, 3),
                "verify_pa_read_true_s": round(v_read_t_s, 3),
                "verify_equals_s": round(v_eq_s, 3),
                "concat_check_s": round(concat_chk_s, 3),
            }

        elif variant.startswith("M2-col-gather-"):
            # format: M2-col-gather-{pa|rs}-w{1|2|4}
            toks = variant.split("-")
            mode = toks[3]  # pa or rs
            nw = int(toks[4][1:])
            t0_sort = time.perf_counter()
            idx = pc.sort_indices(t_cur, [(col, "ascending")])
            ids_col = t_cur.column(col)
            sorted_ids = ids_col.take(idx)
            sb._check_sort(
                f"b{bi}",
                pa.Table.from_arrays([ids_col], schema=pa.schema([schema.field(col)])),
                idx,
                pa.Table.from_arrays([sorted_ids], schema=pa.schema([schema.field(col)])),
                col,
            )
            del ids_col
            sort_s = time.perf_counter() - t0_sort

            chunk_starts = []
            off = 0
            for ch in t_cur.column(0).chunks:
                chunk_starts.append(off)
                off += len(ch)
            n = t_cur.num_rows
            sample_pos = np.linspace(0, n - 1, min(n, 64), dtype=np.int64) if n > 0 else np.array([], dtype=np.int64)
            sample_idx = idx.take(pa.array(sample_pos)).to_pylist() if n > 0 else []
            locs_src = [(bisect_right(chunk_starts, g) - 1, g - chunk_starts[bisect_right(chunk_starts, g) - 1]) for g in sample_idx]

            t0_g = time.perf_counter()
            src_cols = list(t_cur.columns)
            names = t_cur.column_names
            # Release reference to table wrapper (keep individual column references until gathered)
            del t_cur
            out_cols = []
            from wikidata_reshape import ChunkedTable

            for ci in range(len(src_cols)):
                sc = src_cols[ci]
                src_cols[ci] = None
                if names[ci] == col:
                    gc_arr = sorted_ids
                    del sorted_ids
                elif mode == "rs":
                    try:
                        ct = ChunkedTable([sc.chunks])
                        gc_arr = pa.array(ct.take_indices(idx)[0])
                        del ct
                    except (NotImplementedError, ValueError):
                        gc_arr = sc.take(idx).combine_chunks()
                else:
                    gc_arr = sc.take(idx).combine_chunks()
                if sample_pos.size > 0 and names[ci] != col:
                    want_s = pa.concat_arrays([sc.chunk(c_i).slice(r_i, 1) for c_i, r_i in locs_src])
                    got_s = pa.concat_arrays([gc_arr.slice(int(p), 1) for p in sample_pos]) if isinstance(gc_arr, pa.Array) else pa.concat_arrays([gc_arr.combine_chunks().slice(int(p), 1) for p in sample_pos])
                    if not got_s.equals(want_s):
                        raise RuntimeError(f"col gather mismatch on {names[ci]}")
                del sc
                out_cols.append(gc_arr)
            gather_s = time.perf_counter() - t0_g
            t_s = pa.Table.from_arrays(out_cols, schema=schema)
            del out_cols, idx

            t0_w = time.perf_counter()
            n_w = pq_glue.write_parquet(
                t_s,
                dst,
                engine="parallel",
                max_workers=nw,
                row_group_size=eff_rg_rows,
                compression="zstd",
                compression_level=3,
                content_defined_chunking=True,
                sorting_columns=sorting_tups or None,
                column_encoding=encodings,
            )
            write_s = time.perf_counter() - t0_w

            # Parallel _check_written with use_threads=False across nw threads
            t0_c = time.perf_counter()
            pf = pq.ParquetFile(dst)
            if not pf.schema_arrow.remove_metadata().equals(schema):
                raise RuntimeError("schema mismatch")
            if pf.metadata.num_rows != n_w:
                raise RuntimeError("row count mismatch")
            n_rgs = pf.metadata.num_row_groups
            rg_offs = []
            cur = 0
            for gi in range(n_rgs):
                rn = pf.metadata.row_group(gi).num_rows
                rg_offs.append((gi, cur, rn))
                cur += rn

            def _chk_rg(spec):
                gi, g_off, rn = spec
                pft = pq.ParquetFile(dst)
                got_rg = pft.read_row_group(gi, use_threads=False)
                want_rg = t_s.slice(g_off, rn).replace_schema_metadata()
                if not got_rg.equals(want_rg):
                    raise RuntimeError(f"rg {gi} mismatch")

            if nw > 1 and n_rgs > 1:
                with ThreadPoolExecutor(min(nw, n_rgs)) as pool:
                    list(pool.map(_chk_rg, rg_offs))
            else:
                for spec in rg_offs:
                    _chk_rg(spec)
            chk_s = time.perf_counter() - t0_c
            return {
                "rows": n_w,
                "eff_rg_rows": eff_rg_rows,
                "sort_s": round(sort_s, 3),
                "gather_s": round(gather_s, 3),
                "write_s": round(write_s, 3),
                "check_s": round(chk_s, 3),
            }
        else:
            raise ValueError(variant)

    # Note: for M2-col-gather, `t` may be deleted inside run()
    m = _measure(run)
    m["read_s"] = round(read_s, 3)
    m["sha256"] = _sha256_file(dst)
    m["bytes"] = dst.stat().st_size
    m["num_rgs"] = pq.ParquetFile(dst).metadata.num_row_groups
    return m


def _worker_m3(variant: str, claims_dir: Path, which: str, outdir: Path):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq
    from wikidata.config import Table
    from wikidata import sort_by_id as sb

    sources = sorted((claims_dir / which).glob("*.parquet"))
    n_buckets = 5 if which == "main" else 6
    col = sb.sort_column(Table.CLAIMS)
    schema = sb._schema(sources, Table.CLAIMS)
    bounds, _ = sb._boundaries(sources, col, n_buckets, Table.CLAIMS)
    flush_rows = sb.plan_key(Table.CLAIMS, sources).rows_for(sb.SORT_BUCKET_WRITE_BYTES)
    bdir = outdir / f"{which}-{variant}"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)

    def run():
        results = []
        for j, src in enumerate(sources):
            if variant == "M3-seq":
                r = sb._bucket_source(Table.CLAIMS, src, j, len(sources), bdir, bounds, schema, flush_rows)
                results.append(r)
            elif variant.startswith("M3-par-t"):
                nt = int(variant.split("-t")[1])
                lookup = pl.Series(bounds, dtype=pl.String)
                n = len(bounds) + 1
                paths = [bdir / sb._fragment_name(i, j, len(sources)) for i in range(n)]
                outs = {}
                hashes = {}
                pending = [[] for _ in range(n)]
                pending_rows = [0] * n
                rows = np.zeros(n, dtype=np.int64)
                groups = []

                def flush(i: int):
                    if pending[i]:
                        batch = pa.concat_tables(pending[i]).combine_chunks()
                        data = sb._ipc_stream(batch, schema)
                        if not sb._read_streams(data, schema).equals(batch):
                            raise RuntimeError("ipc mismatch")
                        if i not in outs:
                            outs[i], hashes[i] = open(paths[i], "wb"), __import__("hashlib").blake2b(digest_size=8)
                        outs[i].write(data)
                        hashes[i].update(data)
                    pending[i], pending_rows[i] = [], 0

                pf = pq.ParquetFile(src)
                n_rg = pf.metadata.num_row_groups
                earlier = not pf.schema_arrow.remove_metadata().equals(schema) and sb._frozen(Table.CLAIMS) is not None
                # Read sort column once across all row groups
                all_ids = pf.read(columns=[col], use_threads=True).column(col)
                rg_plans = []
                spill_rgs = []
                off = 0
                for g in range(n_rg):
                    rn = pf.metadata.row_group(g).num_rows
                    ids = all_ids.slice(off, rn)
                    off += rn
                    b = lookup.search_sorted(pl.from_arrow(ids).cast(pl.String), side="right").to_numpy()
                    counts = np.bincount(b, minlength=n)
                    present = np.flatnonzero(counts)
                    direct = sb._direct({int(i): int(counts[i]) for i in present})
                    groups.append({"buckets": present.tolist(), "rows": counts[present].tolist(), "direct": direct})
                    rows += counts
                    need_spill = len(direct) != len(present)
                    rg_plans.append((g, ids, b, direct, need_spill))
                    if need_spill:
                        spill_rgs.append(g)

                def _read_spill(g_id: int):
                    pft = pq.ParquetFile(src)
                    rg = pft.read_row_group(g_id, use_threads=False)
                    if earlier:
                        rg = sb.conform_table(rg, schema)
                    return g_id, rg

                try:
                    # Bounded window parallel read to preserve RG order and cap RAM
                    win = nt * 2
                    for w0 in range(0, len(spill_rgs), win):
                        chunk = spill_rgs[w0 : w0 + win]
                        with ThreadPoolExecutor(min(nt, len(chunk))) as pool:
                            fetched = dict(pool.map(_read_spill, chunk))
                        for g_id in chunk:
                            _, ids, b, direct, _ = rg_plans[g_id]
                            rg = fetched.pop(g_id)
                            if not rg.column(col).combine_chunks().equals(ids.combine_chunks()):
                                raise RuntimeError(f"ids mismatch rg {g_id}")
                            spill = np.flatnonzero(~np.isin(b, direct))
                            order = spill[np.argsort(b[spill], kind="stable")]
                            rg_s, b_s = rg.take(pa.array(order)), b[order]
                            starts = np.flatnonzero(np.r_[True, b_s[1:] != b_s[:-1]])
                            for s, e in zip(starts, np.r_[starts[1:], len(b_s)]):
                                i = int(b_s[s])
                                pending[i].append(rg_s.slice(s, e - s))
                                pending_rows[i] += int(e - s)
                                if pending_rows[i] >= flush_rows:
                                    flush(i)
                            del rg, rg_s
                    for i in range(n):
                        flush(i)
                finally:
                    for f in outs.values():
                        f.close()
                if rows.sum() != pf.metadata.num_rows:
                    raise RuntimeError("row count mismatch")
                digests = [hashes[i].hexdigest() if i in hashes else None for i in range(n)]
                results.append({
                    "source": src.name,
                    "rows": rows.tolist(),
                    "row_groups": groups,
                    "digests": digests,
                    "spill_rgs": len(spill_rgs),
                    "total_rgs": n_rg,
                })
            else:
                raise ValueError(variant)
        return results

    m = _measure(run)
    res = m.pop("res")
    m["digests"] = [r["digests"] for r in res]
    m["rows"] = [r["rows"] for r in res]
    m["row_groups_hash"] = hashlib.sha256(json.dumps([r["row_groups"] for r in res]).encode()).hexdigest()[:16]
    if "spill_rgs" in res[0]:
        m["spill_rgs"] = [r["spill_rgs"] for r in res]
        m["total_rgs"] = [r["total_rgs"] for r in res]
    return m


def _worker_m4(bdir: Path, workdir: Path):
    import pq_glue
    import pyarrow.parquet as pq
    from wikidata.config import Table
    from wikidata import compact, sort_by_id as sb

    # Glue all bucket files produced by M2 (if present) or take first 3 repaired buckets
    srcs = sorted(workdir.glob("M2-repaired-w1-b*.parquet"))
    if not srcs:
        srcs = sorted(workdir.glob("M2-master-b*.parquet"))
    if not srcs:
        return {"error": "no M2 output files found"}
    src = srcs[0]
    schema = pq.read_schema(src).remove_metadata()
    # Split src into single-RG files to mirror concat of 1 bucket's single-RG outputs
    out_glued = workdir / "m4-glued.parquet"
    out_glued.unlink(missing_ok=True)
    # Test concat of src with itself (mimics ~2x size = full scholar part file)
    parts = [src, src]
    m_concat = _measure(lambda: pq_glue.concat([str(p) for p in parts], str(out_glued)))
    m_check_with_sha = _measure(lambda: compact._check_glued(Table.CLAIMS, "all", parts, out_glued, schema))
    sha1 = m_check_with_sha.pop("res")

    # _check_glued without sha256
    def _check_no_sha():
        if not pq.read_schema(out_glued).remove_metadata().equals(schema):
            raise RuntimeError("schema")
        got = pq.ParquetFile(out_glued).metadata
        sources = [(p, pq.ParquetFile(p).metadata) for p in parts]
        pairs = [(p, meta.row_group(i)) for p, meta in sources for i in range(meta.num_row_groups)]
        cur_src, fs = None, None
        try:
            with open(out_glued, "rb") as fo:
                for g, (p, want) in enumerate(pairs):
                    have = got.row_group(g)
                    if p != cur_src:
                        if fs is not None:
                            fs.close()
                        fs = open(p, "rb")
                        cur_src = p
                    for c in range(have.num_columns):
                        (o, n), (s, m) = compact._chunk_span(have.column(c)), compact._chunk_span(want.column(c))
                        fo.seek(o)
                        fs.seek(s)
                        if n != m or fo.read(n) != fs.read(m):
                            raise RuntimeError("bytes")
        finally:
            if fs is not None:
                fs.close()

    m_check_no_sha = _measure(_check_no_sha)
    m_entry_sha = _measure(lambda: sb._sha256(out_glued))
    sha2 = m_entry_sha.pop("res")
    assert sha1 == sha2
    return {
        "glued_mb": round(out_glued.stat().st_size / 1e6, 2),
        "concat": m_concat,
        "check_glued_with_sha": m_check_with_sha,
        "check_glued_no_sha": m_check_no_sha,
        "standalone_sha256": m_entry_sha,
        "sha_match": sha1 == sha2,
    }


def _m5_job_fn(size_mb: int) -> tuple[int, float]:
    buf = bytearray(size_mb * 1024 * 1024)
    buf[::4096] = b"\x01" * ((len(buf) + 4095) // 4096)
    rss_peak = _vmhwm_mb()
    del buf
    return 1, rss_peak


def _m5_serve_recycle(conn, fn, do_release: bool):
    import ctypes
    import gc
    import pyarrow as pa
    import wikidata.sort_by_id  # noqa: F401 - pay real worker import cost
    from wikidata.parallel import _proc_rss_bytes

    libc = None
    if do_release:
        try:
            libc = ctypes.CDLL("libc.so.6")
        except Exception:
            pass
    while True:
        msg = conn.recv()
        if msg is None:
            return
        res = fn(*msg)
        if do_release:
            gc.collect()
            pa.default_memory_pool().release_unused()
            if libc is not None:
                try:
                    libc.malloc_trim(0)
                except Exception:
                    pass
        conn.send((res, _vmhwm_mb(), _proc_rss_bytes(os.getpid()) / (1024 * 1024)))


def _worker_m5():
    """Measure inter-job gap for 5 synthetic 1.2 GB allocations:
    (a) sync retire before spawn (current narrow),
    (b) persistent worker with gc + release_unused() + malloc_trim(0)."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = {}
    for label, mode in (("sync_retire_spawn", "retire"), ("recycle_release_trim", "recycle")):
        t0 = time.perf_counter()
        job_times = []
        gaps = []
        rss_after = []
        prev_end = None
        w = None
        for i in range(5):
            if mode == "retire" or w is None:
                c, ch = ctx.Pipe()
                p = ctx.Process(target=_m5_serve_recycle, args=(ch, _m5_job_fn, mode == "recycle"))
                p.start()
                ch.close()
                w = (p, c)
            ts = time.perf_counter()
            if prev_end is not None:
                gaps.append(round(ts - prev_end, 3))
            w[1].send((1200,))
            res, w_hwm, w_rss = w[1].recv()
            te = time.perf_counter()
            job_times.append(round(te - ts, 3))
            rss_after.append(round(w_rss, 1))
            if mode == "retire":
                w[1].send(None)
                w[0].join()
                w[1].close()
                w = None
            prev_end = time.perf_counter()
        if w is not None:
            w[1].send(None)
            w[0].join()
            w[1].close()
        out[label] = {
            "total_s": round(time.perf_counter() - t0, 3),
            "job_s": job_times,
            "gaps_s": gaps,
            "rss_after_mb": rss_after,
        }
    return out


def _run_sub(repo: Path, args: list[str]) -> dict:
    py = str(repo / ".venv" / "bin" / "python")
    cmd = [py, __file__, *args]
    proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"sub failed ({cmd}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR)
    ap.add_argument("--bucket-index", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=Path("/home/antigravity/.cache/wikidata-pq/swarm5b/pricing.json"))
    ap.add_argument("--worker", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--bdir", type=Path, default=None)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--which", default=None)
    args = ap.parse_args()

    if args.worker == "plan":
        sources = sorted((args.claims_dir / "scholar").glob("*.parquet"))
        plan = _bucket_plan(sources, args.bdir, n_buckets=6)
        parts, lo, hi, want = _parts_for_bucket(args.bdir, plan, args.bucket_index)
        direct_n = sum(1 for _, _, _, gs in parts for _, _, d in gs if d)
        spill_n = sum(1 for _, _, _, gs in parts for _, _, d in gs if not d)
        print(json.dumps({"want_rows": want, "direct_rgs": direct_n, "spill_rgs": spill_n, "lo": lo, "hi": hi}))
        return
    if args.worker == "m1":
        print(json.dumps(_worker_m1(args.variant, args.bdir, args.bucket_index)))
        return
    if args.worker == "m2":
        print(json.dumps(_worker_m2(args.variant, args.bdir, args.workdir, args.bucket_index)))
        return
    if args.worker == "m3":
        print(json.dumps(_worker_m3(args.variant, args.claims_dir, args.which, args.workdir)))
        return
    if args.worker == "m4":
        print(json.dumps(_worker_m4(args.bdir, args.workdir)))
        return
    if args.worker == "m5":
        print(json.dumps(_worker_m5()))
        return

    # Orchestrator mode
    work = Path("/home/antigravity/.cache/wikidata-pq/swarm5b/price-work")
    bdir = work / "scholar-plan"
    m2_out = work / "m2-out"
    m3_out = work / "m3-out"
    m2_out.mkdir(parents=True, exist_ok=True)
    m3_out.mkdir(parents=True, exist_ok=True)

    results = {}
    print("== Preparing scholar/claims bucket plan ==", flush=True)
    results["plan"] = _run_sub(WT_REPAIRED, ["--worker", "plan", "--claims-dir", str(args.claims_dir), "--bdir", str(bdir), "--bucket-index", str(args.bucket_index)])
    print("  plan:", results["plan"], flush=True)

    print("== M1: _read_bucket reader bakeoff ==", flush=True)
    results["m1"] = {}
    ref_b2 = None
    for v in (
        "M1-master",
        "M1-pqglue-b4",
        "M1-pqglue-b8",
        "M1-pqglue-b18",
        "M1-par-pa-t2-mmap0",
        "M1-par-pa-t4-mmap0",
        "M1-par-pa-t4-mmap1",
        "M1-par-pa-t4-mmap0-skipf",
    ):
        r = _run_sub(WT_REPAIRED, ["--worker", "m1", "--variant", v, "--bdir", str(bdir), "--bucket-index", str(args.bucket_index)])
        if ref_b2 is None:
            ref_b2 = r["blake2b"]
        r["parity"] = (r["blake2b"] == ref_b2)
        results["m1"][v] = r
        print(f"  {v:26s} wall={r['wall_s']:6.2f}s u={r['user_s']:5.2f} s={r['sys_s']:5.2f} hwm={r['hwm_mb']:7.1f}MB parity={r['parity']}", flush=True)

    print("== M2: bucket sort + write + verify ==", flush=True)
    results["m2"] = {}
    ref_sha = None
    for v, repo in (
        ("M2-master", WT_MASTER),
        ("M2-repaired-w1", WT_REPAIRED),
        ("M2-repaired-breakdown-w1", WT_REPAIRED),
        ("M2-repaired-w2", WT_REPAIRED),
        ("M2-repaired-w4", WT_REPAIRED),
        ("M2-col-gather-pa-w1", WT_REPAIRED),
        ("M2-col-gather-pa-w2", WT_REPAIRED),
        ("M2-col-gather-pa-w4", WT_REPAIRED),
        ("M2-col-gather-rs-w1", WT_REPAIRED),
        ("M2-col-gather-rs-w2", WT_REPAIRED),
        ("M2-col-gather-rs-w4", WT_REPAIRED),
    ):
        r = _run_sub(repo, ["--worker", "m2", "--variant", v, "--bdir", str(bdir), "--workdir", str(m2_out), "--bucket-index", str(args.bucket_index)])
        if ref_sha is None:
            ref_sha = r["sha256"]
        r["byte_eq_master"] = (r["sha256"] == ref_sha)
        results["m2"][v] = r
        print(f"  {v:22s} wall={r['wall_s']:6.2f}s u={r['user_s']:5.2f} s={r['sys_s']:5.2f} hwm={r['hwm_mb']:7.1f}MB rgs={r['num_rgs']} sha={r['sha256'][:12]} eq_m={r['byte_eq_master']}", flush=True)

    print("== M3: parallel RG _bucket_source ==", flush=True)
    results["m3"] = {}
    for which in ("main", "scholar"):
        results["m3"][which] = {}
        ref = None
        for v in ("M3-seq", "M3-par-t2", "M3-par-t4"):
            r = _run_sub(WT_REPAIRED, ["--worker", "m3", "--variant", v, "--claims-dir", str(args.claims_dir), "--which", which, "--workdir", str(m3_out)])
            if ref is None:
                ref = (r["digests"], r["rows"], r["row_groups_hash"])
            r["parity"] = (r["digests"], r["rows"], r["row_groups_hash"]) == ref
            r.pop("digests")
            r.pop("rows")
            results["m3"][which][v] = r
            print(f"  {which:7s} {v:10s} wall={r['wall_s']:6.2f}s u={r['user_s']:5.2f} s={r['sys_s']:5.2f} hwm={r['hwm_mb']:7.1f}MB parity={r['parity']}", flush=True)

    print("== M4: redundant sha256 in _check_glued / _pack_file ==", flush=True)
    results["m4"] = _run_sub(WT_REPAIRED, ["--worker", "m4", "--bdir", str(bdir), "--workdir", str(m2_out)])
    print("  m4:", json.dumps(results["m4"]), flush=True)

    print("== M5: heavy worker pool inter-bucket gap ==", flush=True)
    results["m5"] = _run_sub(WT_REPAIRED, ["--worker", "m5"])
    print("  m5:", json.dumps(results["m5"]), flush=True)

    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
