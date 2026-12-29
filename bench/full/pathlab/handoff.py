"""Single intervention on a private store. Check retirement under both group cadences."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from analyze import METRICS, paired, read
from campaign import LAB, identity
from model import DATA
from profile_link import make

FIELDS = (*METRICS, "end_work_tree_bytes")


def plan():
    for i in (1, 2, 3):
        for arm in (["both", "retire"] if i % 2 else ["retire", "both"]):
            yield f"h{i}", arm, 7
    yield "h1", "retire-first", 7
    for arm in ("both", "retire", "retire-first"):
        yield "f1", arm, 7


def collect(root, cache):
    coarse = read(DATA / "raw/p1-both-7.json.gz")
    ref = DATA / "fine/calibration.json.gz"
    fine, profile = read(ref), make(ref)
    raw = root / "raw"
    if cache:
        raw.mkdir(parents=True, exist_ok=True)
    runs = {}
    for prefix, arm, rate in plan():
        name = f"{prefix}-{arm}-{rate}"
        out, dest = root / name, raw / f"{name}.json.gz"
        weighted = prefix == "f1"
        if cache and not dest.exists():
            print("starting", name, file=sys.stderr, flush=True)
            extra = ["--fine", "--profile", DATA / "fine/clock.json"] if weighted else []
            if not (out / "result.json").exists():
                subprocess.run([sys.executable, LAB / "case.py", cache, out, arm, str(rate), *extra], check=True)
            subprocess.run([sys.executable, LAB / "receipt.py", out, arm, str(rate), dest], stdout=sys.stderr, check=True)
        r = read(dest)
        s, private = r["summary"], r["private"]
        expected = fine if weighted else coarse
        if ((s["arm"], s["rate"]) != (arm, rate) or r["profile"] != (profile if weighted else None)
                or identity(r) != identity(expected) or r.get("fine") != expected.get("fine")
                or s["up"] != coarse["summary"]["up"] or s["down"] or not s["end_work_tree_bytes"]):
            raise ValueError(f"parity or configuration failure in {name}")
        retire = arm != "both"
        if private["mode"] != {"store": "disk", "retire": retire}:
            raise ValueError(f"incorrect checkpoint mode for {name}")
        if retire:
            removed = private["reclaimed"]
            if (sum(e["bytes"] for e in removed) != s["local"] or private["checked"]
                    or sum(e["files"] for e in removed) != private["matched_inodes"]
                    or any(e["stage"] != "sourced" for e in removed)):
                raise ValueError(f"incomplete handoff for {name}")
        elif not private["checked"] or private.get("reclaimed"):
            raise ValueError(f"unexpected reclamation for {name}")
        runs[prefix, arm, rate] = r
    return runs


def report(runs):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "arm", "rate", *FIELDS, "private_bytes", "retired_bytes", "remaining_files"])
    for key, r in runs.items():
        s, private = r["summary"], r["private"]
        retired = sum(x["bytes"] for x in private.get("reclaimed", []))
        writer.writerow([*key, *(s[f] for f in FIELDS), s["local"], retired, private["checked"]])
    return {f: paired(runs, f, "h", 3, arms=("both", "retire")) for f in FIELDS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    stats = report(collect(args.root, args.cache))
    if not args.cache:
        print(json.dumps(stats, indent=2), file=sys.stderr)
