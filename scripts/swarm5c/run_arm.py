#!/usr/bin/env python3
"""Single-arm benchmark runner for Swarm 5C with mandatory preflight checks.

Before launching bench/full/run.py, verifies no stale wikidata worker processes
exist in /proc, waits briefly for load average to settle, and records exact
memory/swap/load/pq-glue metadata in swarm5c_summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

SWARM5_CACHE = Path("/home/antigravity/.cache/wikidata-pq/swarm5")
SWARM5C_CACHE = Path("/home/antigravity/.cache/wikidata-pq/swarm5c")
HOOK_DIR = Path(__file__).resolve().parent / "hook"
STALE_TOKENS = (
    "process-wikidata",
    "finalise-wikidata",
    "split-dump",
    "finalise_heavy",
    "wikidata.parallel",
)


def _find_stale_workers() -> list[dict]:
    my_pid = os.getpid()
    my_ppid = os.getppid()
    hits = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (my_pid, my_ppid):
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if any(tok in cmd for tok in STALE_TOKENS):
            # Ignore our own shell wrapper if it merely references the token
            if "run_arm.py" in cmd:
                continue
            rss_mb = 0.0
            try:
                for line in (entry / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                        break
            except OSError:
                pass
            hits.append({"pid": pid, "rss_mb": rss_mb, "cmd": cmd[:180]})
    return hits


def _mem_snapshot() -> dict:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            info[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
    total = info.get("MemTotal", 0.0)
    avail = info.get("MemAvailable", 0.0)
    swap_total = info.get("SwapTotal", 0.0)
    swap_free = info.get("SwapFree", 0.0)
    return {
        "mem_total_mb": round(total, 1),
        "mem_available_mb": round(avail, 1),
        "mem_used_mb": round(total - avail, 1),
        "swap_used_mb": round(swap_total - swap_free, 1),
    }


def _preflight(py: Path, pq_glue_spec: str) -> dict:
    stale = _find_stale_workers()
    if stale:
        raise SystemExit(
            f"[preflight] ABORT: {len(stale)} stale wikidata worker(s) running: "
            + json.dumps(stale)
        )
    # Wait up to 20s for load average to settle below 1.5
    waited_s = 0
    load_1m = os.getloadavg()[0]
    while load_1m > 1.5 and waited_s < 20:
        time.sleep(2)
        waited_s += 2
        load_1m = os.getloadavg()[0]
    mem = _mem_snapshot()
    pg_ver = subprocess.check_output(
        [str(py), "-c", "import pq_glue; print(pq_glue.__version__)"],
        text=True,
    ).strip()
    return {
        "stale_workers": 0,
        "load_1m": round(load_1m, 2),
        "load_wait_s": waited_s,
        **mem,
        "pq_glue_version": pg_ver,
        "pq_glue_spec": pq_glue_spec,
    }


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
    ap.add_argument("--pq-glue-spec", default="0.4.0")
    ap.add_argument("--trace", action="store_true", help="Record per-call JSONL constructor trace")
    ap.add_argument("--keep-hub", type=Path, default=None, help="Preserve fakehub dir here for exact.py")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL environment overrides")
    ap.add_argument("--cache", type=Path, default=SWARM5_CACHE / "bench-full")
    args = ap.parse_args()

    repo = args.repo.resolve()
    py = repo / ".venv" / "bin" / "python"
    if not py.exists():
        raise SystemExit(f"missing venv python: {py}")

    preflight = _preflight(py, args.pq_glue_spec)
    print(
        f"[preflight] {args.name}: stale=0 load={preflight['load_1m']} "
        f"avail={preflight['mem_available_mb']}MB used={preflight['mem_used_mb']}MB "
        f"swap={preflight['swap_used_mb']}MB pq_glue={preflight['pq_glue_version']} "
        f"({preflight['pq_glue_spec']})",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    work = SWARM5C_CACHE / "work" / f"{args.name}-{int(time.time() * 1000)}"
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
    stages = {
        s["stage"]: {
            "wall_s": s["wall_s"],
            "cpu_s": s["cpu_s"],
            "peak_rss_tree_mb": s["peak_rss_tree_mb"],
            "maxrss_one_process_mb": s.get("maxrss_one_process_mb"),
        }
        for s in res.get("stages", [])
    }
    post_stale = _find_stale_workers()
    summary = {
        "name": args.name,
        "mode": args.mode,
        "cpus": args.cpus,
        "sort_in_memory_bytes": sim_actual,
        "memory_gb": args.memory_gb,
        "commit": (res.get("code") or {}).get("commit", ""),
        "dirty": (res.get("code") or {}).get("dirty"),
        "preflight": preflight,
        "post_stale_workers": len(post_stale),
        "wall_s": tot.get("wall_s"),
        "wall_outer_s": round(wall_outer, 2),
        "cpu_s": tot.get("cpu_s"),
        "peak_rss_tree_mb": tot.get("peak_rss_tree_mb"),
        "maxrss_one_mb": tot.get("peak_rss_one_process_mb"),
        "peak_mem_in_use_mb": tot.get("memory_used_peak_mb"),
        "least_mem_available_mb": tot.get("min_mem_available_mb"),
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
    (args.out / "swarm5c_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[{args.name}] wall={summary['wall_s']:.2f}s cpu={summary['cpu_s']:.1f}s "
        f"fin={stages['finalise']['wall_s']:.2f}/{stages['finalise']['cpu_s']:.1f}s "
        f"m_close={summary['main_close_s']} m_clm={summary['main_claims_s']} s_clm={summary['scholar_claims_s']} "
        f"rss={summary['peak_rss_tree_mb']}MB max1={summary['maxrss_one_mb']}MB "
        f"avail_pf={preflight['mem_available_mb']}MB post_stale={len(post_stale)} "
        f"other={summary['other_cpu_s']}s sim={sim_actual} dig={digest[:12]} dirty={summary['dirty']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
