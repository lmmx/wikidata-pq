"""Reproducible paired A/B runner for wikidata-pq swarm 5.

Supports two benchmark suites:
  - suite A (`full`): bench/full/run.py on windows24x25m (serial, overlap, or multi-group)
  - suite B (`bench18`): bench/pipeline.py (quick tier, 4 chunks, finalise_x3, claims_labels)

Every arm uses its own checkout directory (`src/` and optional `.venv`), balanced AB/BA
order across rounds, optional CPU pinning (`taskset -c ...`), checks parity against the
baseline fingerprint, and logs structured JSONL records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CACHE_ROOT = Path("/home/antigravity/.cache/wikidata-pq/swarm5")
BENCH_FULL_CACHE = CACHE_ROOT / "bench-full"
BENCH_DATA = CACHE_ROOT / "bench-data"
BENCH_SLICE = CACHE_ROOT / "bench-slice" / "dump-slice.json.bz2"
QUICK_FILES = ["c0.parquet", "r50.parquet", "s30.parquet", "s90.parquet"]


def order_for_round(names: list[str], r: int) -> list[str]:
    n = len(names)
    out = [names[(i + r) % n] for i in range(n)]
    return out if (r // n) % 2 == 0 else out[::-1]


def geom_ratio_ci(pairs: list[tuple[float, float]]) -> dict:
    """Geometric mean ratio (after/before) and 95% t-interval on log ratios."""
    logs = [math.log(b / a) for a, b in pairs if a > 0 and b > 0]
    n = len(logs)
    if n == 0:
        return {"n": 0}
    mean_log = sum(logs) / n
    ratio = math.exp(mean_log)
    if n < 2:
        return {"n": n, "ratio": round(ratio, 4), "lo": None, "hi": None}
    sd = statistics.stdev(logs)
    # 95% t critical values (two-sided) for small df
    t95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(
        n - 1, 2.093
    )
    half = t95 * sd / math.sqrt(n)
    return {
        "n": n,
        "ratio": round(ratio, 4),
        "pct": round((ratio - 1.0) * 100, 1),
        "lo": round(math.exp(mean_log - half), 4),
        "hi": round(math.exp(mean_log + half), 4),
    }


def _cmd_prefix(cpus: str | None) -> list[str]:
    return ["taskset", "-c", cpus] if cpus else []


def _parse_arm(spec: str) -> tuple[str, Path, dict[str, str]]:
    parts = spec.split(",")
    name = parts[0]
    repo = Path.cwd()
    env: dict[str, str] = {}
    for item in parts[1:]:
        k, v = item.split("=", 1)
        if k == "repo":
            repo = Path(v).resolve()
        else:
            env[k] = v
    return name, repo, env


def _python_of(repo: Path) -> str:
    py = repo / ".venv" / "bin" / "python"
    return str(py) if py.exists() else sys.executable


def _run_full_once(
    name: str,
    repo: Path,
    extra_env: dict[str, str],
    out_dir: Path,
    mode: str,
    cpus: str | None,
    group_source_gb: str | None,
    parity_ref: Path | None,
    keep_fp: Path | None,
    keep_work: bool = False,
) -> dict:
    py = _python_of(repo)
    orchestration = "overlap" if mode == "overlap" else "serial"
    work_root = CACHE_ROOT / "work" / f"{out_dir.name}-{name}-{int(time.time() * 1000)}"
    work_root.mkdir(parents=True, exist_ok=True)
    run_out = out_dir / "runs" / f"{name}-{int(time.time() * 1000)}"
    env = {**os.environ, **extra_env}
    # Ensure bench/full imports the arm's wikidata package
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "src"), *filter(None, [extra_env.get("PYTHONPATH")])]
    )
    if group_source_gb:
        env["WIKIDATA_GROUP_SOURCE_GB"] = group_source_gb
    else:
        env.pop("WIKIDATA_GROUP_SOURCE_GB", None)
    cmd = [
        *_cmd_prefix(cpus),
        py,
        str(repo / "bench" / "full" / "run.py"),
        "run",
        "--release",
        "20261214",
        "--windows",
        "24",
        "--window-mb",
        "25",
        "--source",
        "local",
        "--orchestration",
        orchestration,
        "--cache",
        str(BENCH_FULL_CACHE),
        "--work",
        str(work_root),
        "--out",
        str(run_out),
        "--force",
        "--keep",
    ]
    os.sync()
    t0 = time.monotonic()
    rc = subprocess.run(cmd, env=env, cwd=repo).returncode
    wall_outer = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"bench/full failed for {name} (rc={rc}): see {run_out / 'run.log'}")

    res = json.loads((run_out / "result.json").read_text())
    meta = json.loads((run_out / "meta.json").read_text())
    # Locate the unique work subdir created by run.py
    sub = next(p for p in work_root.iterdir() if p.is_dir())
    fakehub = sub / "fakehub"

    # Independent Polars streaming parity fingerprint
    parity_ok = None
    fp_path = keep_fp or (run_out / "parity_fp.json")
    if parity_ref is not None or keep_fp is not None:
        fp_script = Path(__file__).resolve().parent / "parity_full.py"
        subprocess.run(
            [py, str(fp_script), "fingerprint", str(fakehub), "20261214", str(fp_path)],
            check=True,
        )
        if parity_ref is not None:
            comp = subprocess.run(
                [py, str(fp_script), "compare", str(parity_ref), str(fp_path)],
                capture_output=True,
                text=True,
            )
            (run_out / "parity_compare.json").write_text(comp.stdout)
            parity_ok = comp.returncode == 0
            if not parity_ok:
                print(f"[PARITY FAIL] {name}: {comp.stdout[:500]}", flush=True)

    # Extract concise stage ledger
    stages = {
        s["stage"]: {
            "wall_s": s["wall_s"],
            "cpu_s": s["cpu_s"],
            "cores": s["cores"],
            "peak_rss_tree_mb": s["peak_rss_tree_mb"],
            "maxrss_one_process_mb": s["maxrss_one_process_mb"],
            "other_cpu_s": s["other_cpu_s"],
            "machine_cpu": s["machine_cpu"],
        }
        for s in res["stages"]
    }
    spans = res.get("steps", {})
    tot = res["total"]
    rec = {
        "suite": f"full-{mode}",
        "arm": name,
        "cpus": cpus or "all",
        "group_source_gb": group_source_gb,
        "run_out": str(run_out),
        "commit": meta["code"]["commit"][:10],
        "dirty": meta["code"]["dirty"],
        "wall_s": tot["wall_s"],
        "wall_outer_s": round(wall_outer, 2),
        "cpu_s": tot["cpu_s"],
        "peak_rss_all_mb": tot.get("peak_rss_tree_mb"),
        "maxrss_one_mb": tot.get("peak_rss_one_process_mb"),
        "disk_peak_gb": round((tot.get("peak_disk_fall_bytes") or 0) / 1e9, 3),
        "work_peak_gb": round((tot.get("peak_work_tree_bytes") or 0) / 1e9, 3),
        "other_cpu_s": tot.get("other_cpu_s"),
        "published_digest": res["post"].get("published_digest"),
        "parity_ok": parity_ok,
        "stages": stages,
        "finalise_runs": res.get("finalise_runs", []),
        "steps": spans,
        "claims_labels": res.get("claims_labels", {}),
        "first_chunk_s": tot.get("first_chunk_s"),
    }
    if keep_work:
        rec["work_root"] = str(work_root)
    else:
        shutil.rmtree(work_root, ignore_errors=True)
    return rec


def _run_bench18_once(
    name: str,
    repo: Path,
    extra_env: dict[str, str],
    out_dir: Path,
    cpus: str | None,
    parity_ref: Path | None,
    keep_fp: Path | None,
) -> dict:
    py = _python_of(repo)
    work = CACHE_ROOT / "work" / f"b18-{out_dir.name}-{name}-{int(time.time() * 1000)}"
    work.mkdir(parents=True, exist_ok=True)
    out_json = work / "result.json"
    env = {**os.environ, **extra_env, "BENCH_DUMP_SLICE": str(BENCH_SLICE)}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "src"), *filter(None, [extra_env.get("PYTHONPATH")])]
    )
    if parity_ref is not None or keep_fp is not None:
        env["KEEP"] = "1"
    files = [str(BENCH_DATA / f) for f in QUICK_FILES]
    cmd = [
        *_cmd_prefix(cpus),
        py,
        str(repo / "bench" / "pipeline.py"),
        str(repo / "src"),
        str(out_json),
        "8",
        "4",
        "4",
        "4",
        *files,
    ]
    os.sync()
    rc = subprocess.run(cmd, env=env, cwd=repo).returncode
    if rc != 0:
        raise RuntimeError(f"bench/pipeline.py failed for {name} (rc={rc})")
    data = json.loads(out_json.read_text())

    parity_ok = None
    if parity_ref is not None or keep_fp is not None:
        keep_dir = out_json.with_suffix(".keep")
        fp_path = keep_fp or (work / "fp.json")
        subprocess.run(
            [py, str(repo / "bench" / "parity.py"), "fingerprint", str(keep_dir), str(fp_path)],
            check=True,
        )
        if parity_ref is not None:
            comp = subprocess.run(
                [py, str(repo / "bench" / "parity.py"), "compare", str(parity_ref), str(fp_path)],
                capture_output=True,
                text=True,
            )
            rep = json.loads(comp.stdout)
            parity_ok = bool(rep.get("ok"))
            if not parity_ok:
                print(f"[PARITY FAIL] bench18 {name}: {comp.stdout[:600]}", flush=True)

    # Save slim summary JSON
    dst_json = out_dir / "runs" / f"b18-{name}-{int(time.time() * 1000)}.json"
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_json, dst_json)
    rec = {
        "suite": "bench18",
        "arm": name,
        "cpus": cpus or "all",
        "run_out": str(dst_json),
        "parity_ok": parity_ok,
        **{
            k: data.get(k)
            for k in (
                "measured_wall",
                "measured_cpu",
                "split_wall_total",
                "split_cpu_total",
                "split_peak_rss_mb",
                "wall",
                "cpu_total",
                "peak_sum_rss_mb",
                "worker_peak_mb",
                "finalise_wall",
                "finalise_cpu",
                "finalise_peak_rss_mb",
                "finalise_worker_peak_mb",
                "finalise_x3_wall",
                "finalise_x3_cpu",
                "finalise_peak_rss_mb_x3",
                "finalise_worker_peak_mb_x3",
                "claims_labels_wall",
                "claims_labels_cpu",
                "claims_labels_x3_wall",
                "claims_labels_x3_cpu",
                "refs_wall",
                "refs_cpu",
                "eta",
                "split_eta",
                "pipeline_eta",
                "finalise_eta",
                "refs_eta",
                "sort_spilled_share_x3",
                "sort_buckets_x3",
            )
        },
        "phases": data.get("phases", {}),
        "timeline_x3": data.get("timeline", {}).get("finalise_x3", {}),
    }
    shutil.rmtree(work, ignore_errors=True)
    return rec


def summarize(records: list[dict], control: str) -> None:
    by_arm: dict[str, list[dict]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)
    arms = list(by_arm)
    if control not in by_arm:
        return
    print(f"\n=== SUMMARY (control={control}) ===", flush=True)
    metrics = (
        ["wall_s", "cpu_s", "peak_rss_all_mb", "maxrss_one_mb", "disk_peak_gb"]
        if records[0]["suite"].startswith("full")
        else [
            "measured_wall",
            "measured_cpu",
            "split_wall_total",
            "split_cpu_total",
            "split_peak_rss_mb",
            "wall",
            "cpu_total",
            "finalise_wall",
            "finalise_cpu",
            "finalise_x3_wall",
            "finalise_x3_cpu",
            "finalise_peak_rss_mb_x3",
            "finalise_worker_peak_mb_x3",
            "claims_labels_cpu",
            "eta",
            "finalise_eta",
            "pipeline_eta",
            "split_eta",
        ]
    )
    for arm in arms:
        if arm == control:
            continue
        print(f"\n-- {arm} vs {control} --")
        for m in metrics:
            pairs = [
                (a[m], b[m])
                for a, b in zip(by_arm[control], by_arm[arm])
                if isinstance(a.get(m), (int, float)) and isinstance(b.get(m), (int, float))
            ]
            if not pairs:
                continue
            ci = geom_ratio_ci(pairs)
            am = statistics.median(p[0] for p in pairs)
            bm = statistics.median(p[1] for p in pairs)
            ci_str = (
                f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci.get("lo") is not None else "[n=1]"
            )
            print(
                f"  {m:26s}: {am:9.2f} -> {bm:9.2f}  ratio={ci['ratio']:.3f} ({ci.get('pct', 0):+.1f}%) {ci_str}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("full", "bench18"), required=True)
    ap.add_argument("--mode", choices=("serial", "overlap"), default="serial")
    ap.add_argument("--cpus", default=None, help="taskset CPU list, e.g. 0,1")
    ap.add_argument("--group-source-gb", default=None)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parity-ref", type=Path, default=None)
    ap.add_argument("--save-parity", type=Path, default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("arms", nargs="+")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    parsed = [_parse_arm(s) for s in a.arms]
    by_name = {n: (repo, env) for n, repo, env in parsed}
    names = [n for n, _, _ in parsed]
    log = a.out / "runs.jsonl"
    records = []

    for r in range(a.rounds):
        for pos, name in enumerate(order_for_round(names, r)):
            repo, env = by_name[name]
            if r > 0 or pos > 0:
                time.sleep(a.gap)
            keep_fp = a.save_parity if (r == 0 and name == names[0] and a.save_parity) else None
            if a.suite == "full":
                rec = _run_full_once(
                    name, repo, env, a.out, a.mode, a.cpus, a.group_source_gb, a.parity_ref, keep_fp, a.keep_work
                )
            else:
                rec = _run_bench18_once(name, repo, env, a.out, a.cpus, a.parity_ref, keep_fp)
            rec["round"] = r
            rec["pos"] = pos
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            records.append(rec)
            if a.suite == "full":
                print(
                    f"[r{r} {name}] wall={rec['wall_s']}s cpu={rec['cpu_s']}s "
                    f"peak_rss={rec['peak_rss_all_mb']}MB max1={rec['maxrss_one_mb']}MB "
                    f"other={rec['other_cpu_s']}s parity={rec['parity_ok']} digest={str(rec['published_digest'])[:12]}",
                    flush=True,
                )
            else:
                print(
                    f"[r{r} {name}] meas={rec['measured_wall']}s/{rec['measured_cpu']}s "
                    f"split={rec['split_wall_total']}s/{rec['split_cpu_total']}s "
                    f"pipe={rec['wall']}s/{rec['cpu_total']}s "
                    f"fin={rec['finalise_wall']}s/{rec['finalise_cpu']}s "
                    f"x3={rec['finalise_x3_wall']}s/{rec['finalise_x3_cpu']}s "
                    f"x3_rss={rec['finalise_peak_rss_mb_x3']}MB parity={rec['parity_ok']}",
                    flush=True,
                )
            if rec["parity_ok"] is False:
                raise SystemExit(f"Parity failed for {name} in round {r}!")

    if len(names) >= 2:
        summarize(records, names[0])


if __name__ == "__main__":
    main()
