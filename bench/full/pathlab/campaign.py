"""Sequential qualification. Save each run before starting the next, fail on parity loss."""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent


def plan():
    yield "s", "spill", 7
    for i in range(1, 7):
        for arm in (["base", "both"] if i % 2 else ["both", "base"]):
            yield f"p{i}", arm, 7
    for i, rate in enumerate((0, 30, 60, 120)):
        for arm in (["base", "both"] if i % 2 else ["both", "base"]):
            yield "f", arm, rate


def identity(r):
    return (r["dump"]["sha256"], r["outputs"], r["post"]["published"],
            r["summary"]["digest"], r["summary"]["all_files"])


def run(cache, root):
    folder = root / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    reference = None
    for series, arm, rate in plan():
        name = f"{series}-{arm}-{rate}"
        dest = folder / f"{name}.json.gz"
        out = root / name
        if not dest.exists():
            print("starting", name, flush=True)
            if not (out / "result.json").exists():
                subprocess.run([sys.executable, str(LAB / "case.py"), cache, out, arm, str(rate)], check=True)
            subprocess.run([sys.executable, str(LAB / "receipt.py"), out, arm, str(rate), dest], check=True)
        with gzip.open(dest) as f:
            result = json.load(f)
        if reference is None:
            reference = identity(result)
        if identity(result) != reference:
            raise RuntimeError(f"parity lost in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.cache, args.out)
