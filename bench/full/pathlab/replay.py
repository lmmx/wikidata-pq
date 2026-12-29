"""Dependency replay at release service ratios. Distinct from campaign.py sample timings."""
import argparse
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

from campaign import identity
from profile_link import make

LAB = Path(__file__).resolve().parent
ORDER = [(1, "base", 7), (1, "both", 7), (2, "both", 7), (2, "base", 7),
         (3, "base", 7), (3, "both", 7), (1, "both", 30), (1, "base", 30)]
ORDER += [(1, arm, 7) for arm in ("local", "wide", "order", "spill", "lean")]


def run(cache, root, reference):
    profile = make(reference)
    with gzip.open(reference) as f:
        expected = identity(json.load(f))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    clock = root / "clock.json"
    clock.write_text(json.dumps(profile, indent=2, sort_keys=True))
    for i, arm, rate in ORDER:
        name = f"r{i}-{arm}-{rate}"
        out = root / name
        receipt = raw / (name + ".json.gz")
        if not receipt.exists():
            print("starting", name, flush=True)
            if not (out / "result.json").exists():
                subprocess.run([sys.executable, LAB / "case.py", cache, out, arm, str(rate), "--profile", clock],
                               check=True)
            subprocess.run([sys.executable, LAB / "receipt.py", out, arm, str(rate), receipt], check=True)
        with gzip.open(receipt) as f:
            r = json.load(f)
        if ((r["summary"]["arm"], r["summary"]["rate"]) != (arm, rate)
                or r["profile"] != profile or identity(r) != expected):
            raise ValueError(f"parity failure in {name}")


def report(raw):
    reference = None
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "arm", "rate", "measured_wall", "cpu", "source_end", "split_end",
                     "main_end", "scholar_end", "fin_start", "fin_end", "group_service", "pub_service",
                     "down_service", "first_group", "last_group", "first_commit", "gate_s", "peak_rss_mb", "peak_work_bytes"])
    for i, arm, rate in ORDER:
        with gzip.open(raw / f"r{i}-{arm}-{rate}.json.gz") as f:
            r = json.load(f)
        s = r["summary"]
        current = (identity(r), r["profile"])
        if reference is None:
            reference = current
        if (s["arm"], s["rate"]) != (arm, rate) or current != reference:
            raise ValueError("mislabeled or noncomparable receipt")
        stages = {v["stage"]: v for v in r["stages"]}
        first, last = ("finalise_early", "tail_finalise") if arm == "lean" else ("finalise", "finalise")

        def stamps(kind, field):
            return [round(e["epoch"] - s["t0"] + (e[field] - e["arrived"]) / 1e9, 3)
                    for e in r["link"] if e["kind"] == kind]

        writer.writerow([i, arm, rate, s["wall_s"], s["cpu_s"],
                         *(stages[t]["end_s"] for t in ("download", "split", "run_main", "run_scholar")),
                         stages[first]["start_s"], stages[last]["end_s"],
                         *(round(sum(e["end"] - e["start"] for e in r["link"] if e["kind"] == k) / 1e9, 3)
                           for k in ("group", "commit", "snapshot")),
                         min(stamps("group", "start"), default=None), max(stamps("group", "ack"), default=None),
                         min(stamps("commit", "start")), round(sum(g["t1"] - g["t0"] for g in r["gate"]), 3),
                         s["peak_rss_tree_mb"], s["peak_work_tree_bytes"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--reference", type=Path)
    a = parser.parse_args()
    if a.cache and a.reference:
        run(a.cache, a.out, a.reference)
    report(a.out / "raw")
