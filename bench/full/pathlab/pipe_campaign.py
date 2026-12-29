"""Unscaled source, pipe and verification campaign. No release weights or synthetic file sizes."""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from analyze import METRICS, paired, read
from campaign import LAB, identity
from model import DATA

PAIRS = {1: 6, 7: 6, 30: 3, 0: 3}


def plan():
    for rate, n in PAIRS.items():
        for i in range(1, n + 1):
            for arm in (["base", "both"] if i % 2 else ["both", "base"]):
                yield f"p{i}", arm, rate


def payloads(r):
    return Counter((way, c["repo"], c["kind"], c["bytes"], c["files"])
                   for way, calls in (("up", "uploads"), ("down", "downloads")) for c in r[calls] if c["bytes"])


def totals(calls):
    # The order in which keys finish can move bytes between adjacent commit
    # batches. Compare counts and bytes by repository for separate runs.
    out = Counter()
    for (way, repo, kind, size, files), n in calls.items():
        out[way, repo, kind, "bytes"] += size * n
        out[way, repo, kind, "files"] += files * n
        out[way, repo, kind, "calls"] += n
    return out


def verify(r, arm, rate, ref):
    s = r["summary"]
    if (s["arm"], s["rate"]) != (arm, rate) or identity(r) != identity(ref):
        raise ValueError("pipe parity or label mismatch")
    feed = dict(sha=r["dump"]["sha256"], clock=1, source_s=r["dump"]["bytes"] / 14.5e6)
    if (r.get("profile") or r.get("pipe") != feed or r.get("gauge")
            or r["post"]["placed_files"] != r["post"]["placed_copies"]):
        raise ValueError("expected real copies and unscaled service")
    streams = Counter((e["direction"], e["repo"], e["kind"], e["received"], e["files"]) for e in r["link"])
    if streams != payloads(r) or totals(streams) != totals(payloads(ref)):
        raise ValueError("pipe streams differ from unscaled call inventory")
    for direction, mbps in (("up", rate), ("down", 75 if rate else 0)):
        calls = sorted((e for e in r["link"] if e["direction"] == direction), key=lambda e: e["start"])
        if sum(e["received"] for e in calls) != s[direction]:
            raise ValueError("receiver totals differ")
        previous = 0
        for e in calls:
            if (e["start"] < max(previous, e["arrived"]) or e["ack"] < e["end"]
                    or e["bytes"] != e["received"] or len(bytes.fromhex(e["stream_sha256"])) != 32
                    or e["end"] - e["start"] != (round(e["bytes"] * 1000 / mbps) if mbps else 0)):
                raise ValueError("invalid stream or service overlap")
            previous = e["ack"]


def collect(root, cache=None):
    refs = {arm: read(DATA / f"raw/p1-{arm}-7.json.gz") for arm in ("base", "both")}
    raw = root / "raw"
    if cache:
        raw.mkdir(parents=True, exist_ok=True)
    results = {}
    for run, arm, rate in plan():
        name = f"{run}-{arm}-{rate}"
        out, dest = root / name, raw / f"{name}.json.gz"
        if cache and not dest.exists():
            print("starting", name, file=sys.stderr, flush=True)
            if not (out / "result.json").exists():
                subprocess.run([sys.executable, LAB / "case.py", cache, out, arm, str(rate), "--pipe"], check=True)
            subprocess.run([sys.executable, LAB / "receipt.py", out, arm, str(rate), dest],
                           stdout=sys.stderr, check=True)
        r = read(dest)
        verify(r, arm, rate, refs[arm])
        results[run, arm, rate] = r
    return results


def report(runs):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "arm", "rate", *METRICS, "up", "down", "up_busy", "down_busy",
                     "group_over", "commit_over", "file_over", "return_over", "source_end",
                     "split_end", "main_end", "scholar_end", "fin_start", "fin_end", "steal"])
    for key, r in runs.items():
        s = r["summary"]
        stages = {stage["stage"]: stage for stage in r["stages"]}
        busy = [round(sum(e["ack"] - e["start"] for e in r["link"] if e["direction"] == d) / 1e9, 4)
                for d in ("up", "down")]
        over = [round(sum(e["ack"] - e["end"] for e in r["link"] if e["kind"] == k) / 1e9, 4)
                for k in ("group", "commit", "file", "snapshot")]
        writer.writerow([*key, *(s[m] for m in METRICS), s["up"], s["down"], *busy, *over,
                         *(stages[t]["end_s"] for t in ("download", "split", "run_main", "run_scholar")),
                         stages["finalise"]["start_s"], stages["finalise"]["end_s"], s["machine_cpu"]["steal"]])
    return {f"{metric}_{rate}": paired(runs, metric, count=n, rate=rate)
            for rate, n in PAIRS.items() for metric in METRICS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    stats = report(collect(args.root, args.cache))
    if not args.cache:
        print(json.dumps(stats, indent=2), file=sys.stderr)
