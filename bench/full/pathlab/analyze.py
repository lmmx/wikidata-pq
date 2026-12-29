"""Compare compressed receipts. Run on the raw/ directory of a completed campaign."""
import csv
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

from campaign import identity, plan

METRICS = ("wall_s", "cpu_s", "peak_rss_tree_mb", "peak_work_tree_bytes")


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def report(folder, fp):
    runs = {k: read(folder / ("%s-%s-%s.json.gz" % k)) for k in plan()}
    reference = identity(runs["p1", "base", 7])
    w = csv.writer(fp, lineterminator="\n")
    w.writerow(["round", "arm", "MBps", *METRICS, "up", "down", "private", "link_up_s", "link_down_s",
                "split_end", "main_end", "scholar_end", "finalise_start", "finalise_end", "steal"])
    for k, r in runs.items():
        s = r["summary"]
        if identity(r) != reference or (s["arm"], s["rate"]) != k[1:]:
            raise ValueError(f"parity/arm mismatch: {k}")
        stages = {step["stage"]: step for step in r["stages"]}
        durations = [sum(e["end"] - e["start"] for e in r["link"] if e["direction"] == d) / 1e9
                     for d in ("up", "down")]
        w.writerow([*k, *(s[m] for m in METRICS), s["up"], s["down"], s["local"],
                    *(round(x, 4) for x in durations),
                    *(stages[x]["end_s"] for x in ("split", "run_main", "run_scholar")),
                    stages["finalise"]["start_s"], stages["finalise"]["end_s"], s["machine_cpu"]["steal"]])
    return runs


def paired(runs, metric, prefix="p", count=6, rate=7, arms=("base", "both")):
    a, b = [[runs[f"{prefix}{i}", arm, rate]["summary"][metric] for i in range(1, count + 1)] for arm in arms]
    log_ratios = [math.log(y / x) for x, y in zip(a, b)]
    m = statistics.mean(log_ratios)
    half = {3: 4.302653, 6: 2.570582}[count] * statistics.stdev(log_ratios) / math.sqrt(count)
    return {arms[0] + "_mean": statistics.mean(a), arms[1] + "_mean": statistics.mean(b),
            "ratio": math.exp(m), "low": math.exp(m - half), "high": math.exp(m + half)}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if (folder / "r1-base-7.json.gz").exists():
        from replay import report as replay_report

        order = replay_report(folder, paired_only="--pairs-only" in sys.argv[2:])
        results = {(f"r{i}", arm, rate): read(folder / f"r{i}-{arm}-{rate}.json.gz") for i, arm, rate in order}
        stats = {k: paired(results, k, "r", 3) for k in METRICS}
        if ("r3", "base", 30) in results:
            stats.update({k + "_30": paired(results, k, "r", 3, 30) for k in METRICS})
    else:
        results = report(folder, sys.stdout)
        stats = {k: paired(results, k) for k in METRICS}
    print(json.dumps(stats, indent=2), file=sys.stderr)
