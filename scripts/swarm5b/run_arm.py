#!/usr/bin/env python3
"""Single-arm benchmark runner for Swarm 5B using bench/full/run.py cleanly.

Runs one arm at a time with optional CPU pinning, SORT_IN_MEMORY_BYTES override,
WIKIDATA_FINALISE_MEMORY_GB override, constructor-attribution JSONL trace, and
stand-in Hub preservation for exact.py comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SWARM5_CACHE = Path("/home/antigravity/.cache/wikidata-pq/swarm5")
SWARM5B_CACHE = Path("/home/antigravity/.cache/wikidata-pq/swarm5b")
HOOK_DIR = Path(__file__).resolve().parent / "hook"
DEFAULT_DUMP = SWARM5_CACHE / "bench-full" / "20261214" / "windows24x25m.json.bz2"
EXPECTED_SHA256 = "153c1627a26cfa23f5dd5178be5b9c238d7b55a4c044c94a854a0581d22ca9ee"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("serial", "overlap"), default="serial")
    ap.add_argument("--cpus", default="all", help="'all' or taskset CPU list like '0,1'")
    ap.add_argument("--sort-in-memory-gb", type=float, default=4.0)
    ap.add_argument("--memory-gb", type=float, default=None, help="WIKIDATA_FINALISE_MEMORY_GB")
    ap.add_argument("--group-source-gb", type=float, default=None)
    ap.add_argument("--trace", action="store_true", help="Record per-call JSONL constructor trace")
    ap.add_argument("--keep-hub", type=Path, default=None, help="Preserve fakehub dir here for exact.py")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL environment overrides")
    ap.add_argument("--cache", type=Path, default=SWARM5_CACHE / "bench-full")
    args = ap.parse_args()

    repo = args.repo.resolve()
    py = repo / ".venv" / "bin" / "python"
    if not py.exists():
        raise SystemExit(f"missing venv python: {py}")

    args.out.mkdir(parents=True, exist_ok=True)
    work = SWARM5B_CACHE / "work" / f"{args.name}-{int(time.time() * 1000)}"
    work.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["SWARM5B_STANDIN_PATH"] = str(repo / "bench" / "full" / "standin.py")
    if args.sort_in_memory_gb is not None:
        env["SWARM5B_SORT_IN_MEMORY_BYTES"] = str(int(args.sort_in_memory_gb * 1024**3))
    else:
        env.pop("SWARM5B_SORT_IN_MEMORY_BYTES", None)
    if args.memory_gb is not None:
        env["WIKIDATA_FINALISE_MEMORY_GB"] = str(args.memory_gb)
    else:
        env.pop("WIKIDATA_FINALISE_MEMORY_GB", None)
    if args.group_source_gb is not None:
        env["WIKIDATA_GROUP_SOURCE_GB"] = str(args.group_source_gb)
    else:
        env.pop("WIKIDATA_GROUP_SOURCE_GB", None)
    trace_file = args.out / "trace.jsonl"
    if args.trace:
        trace_file.unlink(missing_ok=True)
        env["SWARM5B_TRACE_FILE"] = str(trace_file)
    else:
        env.pop("SWARM5B_TRACE_FILE", None)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    runner = (
        "import importlib.util, pathlib, sys; "
        f"p = pathlib.Path({str(repo / 'bench' / 'full' / 'run.py')!r}); "
        "spec = importlib.util.spec_from_file_location('bench_full_run', p); "
        "m = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(m); "
        f"m.SITE = pathlib.Path({str(HOOK_DIR)!r}); "
        "m.main(sys.argv[1:])"
    )
    run_args = [
        "run",
        "--release", "20261214",
        "--windows", "24", "--window-mb", "25",
        "--source", "local",
        "--orchestration", args.mode,
        "--cache", str(args.cache),
        "--work", str(work),
        "--out", str(args.out),
    ]
    if args.keep_hub is not None:
        run_args.append("--keep")

    cmd = [str(py), "-c", runner, *run_args]
    if args.cpus != "all":
        cmd = ["taskset", "-c", args.cpus, *cmd]

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo, env=env)
    wall_outer = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    if args.keep_hub is not None:
        hits = list(work.glob("*/fakehub"))
        if not hits:
            hits = [work / "fakehub"]
        fakehub = hits[0]
        if args.keep_hub.exists():
            shutil.rmtree(args.keep_hub)
        args.keep_hub.parent.mkdir(parents=True, exist_ok=True)
        fakehub.rename(args.keep_hub)
        shutil.rmtree(work, ignore_errors=True)

    result_path = args.out / "result.json"
    res = json.loads(result_path.read_text())
    meta = json.loads((args.out / "meta.json").read_text())
    tot = res.get("total", {})
    cfg_main = (res.get("config") or {}).get("main") or {}
    sim_actual = cfg_main.get("SORT_IN_MEMORY_BYTES")
    if args.sort_in_memory_gb is not None and sim_actual != int(args.sort_in_memory_gb * 1024**3):
        raise SystemExit(
            f"SORT_IN_MEMORY_BYTES mismatch: expected {int(args.sort_in_memory_gb * 1024**3)}, got {sim_actual}"
        )
    digest = (meta.get("post") or {}).get("published_digest") or ""
    stages = {s["stage"]: {"wall_s": s["wall_s"], "cpu_s": s["cpu_s"], "peak_rss_tree_mb": s["peak_rss_tree_mb"]} for s in res.get("stages", [])}
    summary = {
        "name": args.name,
        "mode": args.mode,
        "cpus": args.cpus,
        "sort_in_memory_bytes": sim_actual,
        "memory_gb": args.memory_gb,
        "commit": (res.get("code") or {}).get("commit", ""),
        "dirty": (res.get("code") or {}).get("dirty"),
        "wall_s": tot.get("wall_s"),
        "wall_outer_s": round(wall_outer, 2),
        "cpu_s": tot.get("cpu_s"),
        "peak_rss_tree_mb": tot.get("peak_rss_tree_mb"),
        "maxrss_one_mb": tot.get("peak_rss_one_process_mb"),
        "other_cpu_s": tot.get("other_cpu_s"),
        "disk_peak_gb": round((tot.get("peak_disk_fall_bytes") or 0) / 1e9, 3),
        "published_digest": digest,
        "stages": stages,
        "main_close_s": (res.get("steps") or {}).get("main/close_group", {}).get("wall_s"),
        "scholar_close_s": (res.get("steps") or {}).get("scholar/close_group", {}).get("wall_s"),
        "main_claims_s": (res.get("steps") or {}).get("main/sort_table/claims", {}).get("wall_s"),
        "main_claims_cpu_s": (res.get("steps") or {}).get("main/sort_table/claims", {}).get("cpu_s"),
        "scholar_claims_s": (res.get("steps") or {}).get("scholar/sort_table/claims", {}).get("wall_s"),
        "scholar_claims_cpu_s": (res.get("steps") or {}).get("scholar/sort_table/claims", {}).get("cpu_s"),
    }
    (args.out / "swarm5b_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[{args.name}] wall={summary['wall_s']:.2f}s cpu={summary['cpu_s']:.1f}s "
        f"fin={stages['finalise']['wall_s']:.2f}/{stages['finalise']['cpu_s']:.1f}s "
        f"m_close={summary['main_close_s']} m_clm={summary['main_claims_s']} s_clm={summary['scholar_claims_s']} "
        f"rss={summary['peak_rss_tree_mb']}MB max1={summary['maxrss_one_mb']}MB "
        f"other={summary['other_cpu_s']}s sim={sim_actual} dig={digest[:12]} dirty={summary['dirty']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
