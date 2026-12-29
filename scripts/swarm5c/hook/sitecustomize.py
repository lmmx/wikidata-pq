"""Swarm 5B sitecustomize hook: chains to bench/full's stand-in Hub, optionally
overrides wikidata.config.SORT_IN_MEMORY_BYTES before sort_by_id imports it,
and optionally records per-call wall/user/sys/RSS constructor traces."""

import functools
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

# 1. Override SORT_IN_MEMORY_BYTES before any wikidata.sort_by_id import
_sim_env = os.environ.get("SWARM5B_SORT_IN_MEMORY_BYTES")
if _sim_env:
    import wikidata.config as _cfg

    _cfg.SORT_IN_MEMORY_BYTES = int(_sim_env)

# 2. Chain to bench/full/standin.py exactly as bench/full/hook/sitecustomize.py does
_hub = os.environ.get("BENCH_FULL_HUB")
_standin_path = os.environ.get("SWARM5B_STANDIN_PATH")
if _hub and _standin_path:
    _spec = importlib.util.spec_from_file_location("bench_full_standin", _standin_path)
    _standin = importlib.util.module_from_spec(_spec)
    sys.modules["bench_full_standin"] = _standin
    _spec.loader.exec_module(_standin)
    _standin.hook(_hub)

# 3. Optional lightweight JSONL tracing for constructor-first attribution
_trace_path = os.environ.get("SWARM5B_TRACE_FILE")
if _trace_path:
    _trace_fd = os.open(_trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    def _hwm_mb() -> int:
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) // 1024
        except OSError:
            pass
        return 0

    def _emit(rec: dict) -> None:
        line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
        try:
            os.write(_trace_fd, line)
        except OSError:
            pass

    def _wrap(mod, attr: str, label: str, extra=None):
        orig = getattr(mod, attr, None)
        if orig is None or getattr(orig, "_swarm5b_wrapped", False):
            return

        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            ok = True
            try:
                res = orig(*args, **kwargs)
                return res
            except BaseException:
                ok = False
                raise
            finally:
                dt = time.perf_counter() - t0
                r1 = resource.getrusage(resource.RUSAGE_SELF)
                rec = {
                    "pid": os.getpid(),
                    "fn": label,
                    "wall_s": round(dt, 4),
                    "user_s": round(r1.ru_utime - r0.ru_utime, 4),
                    "sys_s": round(r1.ru_stime - r0.ru_stime, 4),
                    "hwm_mb": _hwm_mb(),
                    "ok": ok,
                }
                if extra is not None:
                    try:
                        rec.update(extra(args, kwargs))
                    except Exception:
                        pass
                _emit(rec)

        wrapped._swarm5b_wrapped = True
        setattr(mod, attr, wrapped)

    def _rg_extra(args, kwargs):
        rgs = kwargs.get("row_groups")
        if rgs is None and len(args) > 1 and isinstance(args[1], (list, tuple)):
            rgs = args[1]
        return {"n_rgs": len(rgs) if rgs is not None else -1}

    def _tbl_extra(args, kwargs):
        t = args[0] if args else kwargs.get("table")
        rows = getattr(t, "num_rows", None)
        return {"rows": int(rows)} if rows is not None else {}

    def _concat_extra(args, kwargs):
        paths = args[0] if args else []
        return {"n_files": len(paths)} if isinstance(paths, (list, tuple)) else {}

    def _bucket_extra(args, kwargs):
        # _sort_bucket(table, key, parts, dst, ...)
        out = {}
        if len(args) >= 4:
            out["table"] = str(args[0])
            out["dst"] = Path(args[3]).name
        if len(args) >= 7 and isinstance(args[6], int):
            out["rows"] = args[6]
        return out

    def _install() -> None:
        try:
            import pq_glue

            _wrap(pq_glue, "read_parquet", "pg.read_parquet", _rg_extra)
            _wrap(pq_glue, "write_parquet", "pg.write_parquet", _tbl_extra)
            _wrap(pq_glue, "concat", "pg.concat", _concat_extra)
        except Exception:
            pass

        try:
            import wikidata.push.core as pc_mod

            _wrap(pc_mod, "close_group", "push.close_group")
            _wrap(pc_mod, "_copy_built", "push._copy_built")
            _wrap(pc_mod, "merge_group", "push.merge_group")
        except Exception:
            pass

        try:
            import wikidata.compact as c_mod

            _wrap(c_mod, "compact_table", "compact.compact_table")
            _wrap(c_mod, "rewrite_table", "compact.rewrite_table")
            _wrap(c_mod, "_write_run", "compact._write_run")
            _wrap(c_mod, "_link_run", "compact._link_run")
            _wrap(c_mod, "_check_glued", "compact._check_glued")
            _wrap(c_mod, "_write_file_parallel", "compact._write_file_parallel")
        except Exception:
            pass

        try:
            import wikidata.claims_labels as cl_mod

            _wrap(cl_mod, "collect_refs_stage", "cl.collect_refs_stage")
            _wrap(cl_mod, "build_claims_labels", "cl.build_claims_labels")
        except Exception:
            pass

        try:
            import wikidata.sort_by_id as s_mod

            for fn in (
                "_boundaries",
                "_bucket_source",
                "_read_bucket",
                "_sorted",
                "_take_batch",
                "_check_sort",
                "_check_gathered",
                "_write_and_check_indexed",
                "_write_file_parallel",
                "_check_written",
                "_check_glued",
                "_pack_file",
                "_check_sorted",
                "check_compacted_copy",
                "replace_local_copy",
                "sort_in_memory",
                "sort_buckets",
                "_read_key",
                "bucket_key",
            ):
                _wrap(s_mod, fn, f"sort.{fn}")
            _wrap(s_mod, "_sort_bucket", "sort._sort_bucket", _bucket_extra)
        except Exception:
            pass

        try:
            import pyarrow.compute as pac

            _wrap(pac, "sort_indices", "pc.sort_indices", _tbl_extra)
        except Exception:
            pass

    _install()
