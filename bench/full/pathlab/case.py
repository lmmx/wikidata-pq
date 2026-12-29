"""One isolated release from the local bench/full cache. No live endpoint or streaming option."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

FULL = Path(__file__).resolve().parents[1]
ARMS = {
    # store, order, other set gate in GB
    "base": ("remote", "first", 32),
    "keep": ("keep", "first", 32),
    "local": ("disk", "first", 32),
    "wide": ("disk", "first", 64),
    "order": ("remote", "asymmetric", 64),
    "both": ("disk", "asymmetric", 64),
    "lean": ("lean", "first", 32),
    "retire": ("disk", "asymmetric", 64),
    "retire-first": ("disk", "first", 32),
    "spill": ("spill", "asymmetric", 64),
    "last": ("disk", "last", 64),
}


def environment(arm, rate):
    store, order, gate = ARMS[arm]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("WIKIDATA_", "PATHLAB_", "BENCH_FULL_", "HF_"))}
    env.update(PATHLAB_RATE=str(rate), PATHLAB_STORE=store, PATHLAB_ORDER=order,
               PYTHONPATH=str(FULL), POLARS_MAX_THREADS="4", RAYON_NUM_THREADS="4",
               WIKIDATA_FINALISE_CROSS_RUN=str(int(store != "lean")),
               WIKIDATA_FINALISE_WORKERS="3", WIKIDATA_FINALISE_MEMORY_GB="9",
               WIKIDATA_GROUP_SOURCE_GB=".016", WIKIDATA_KEEP_GROUP_FILES=str(int(store == "keep")),
               WIKIDATA_FINALISE_CLAIMS_LAST=str(int(order == "last")),
               WIKIDATA_FINALISE_CROSS_RUN_GB=str(gate), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_ENDPOINT="http://127.0.0.1:9")
    if arm in ("retire", "retire-first"):
        env["PATHLAB_RETIRE"] = "1"
    return env


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("rate", type=int, choices=[0, 1, 7, 30, 60, 120])
    p.add_argument("--custom", default="mix")
    p.add_argument("--buckets", action="store_true", help="force a small multipart claims sort")
    p.add_argument("--fine", action="store_true", help="one group per 2,557-entity split chunk")
    p.add_argument("--pipe", action="store_true", help="real local streams, unscaled bytes, paced input")
    p.add_argument("--profile", type=Path, help="use a scaled release clock")
    a = p.parse_args()
    a.out.mkdir(parents=True)
    (a.out / "case.json").write_text(json.dumps(dict(arm=a.arm, rate=a.rate, settings=ARMS[a.arm])))
    env = environment(a.arm, a.rate)
    if a.pipe:
        if a.arm not in ("base", "both") or a.custom != "mix" or a.fine or a.profile or a.buckets:
            p.error("pipe requires base or both with unscaled mix")
        meta = json.loads((a.cache / "20261221/custom-mix.json.bz2.meta.json").read_text())
        feed = a.out / "feed.json"
        feed.write_text(json.dumps(dict(sha=meta["sha256"], source_s=meta["bytes"] / 14.5e6, clock=1)))
        env.update(PATHLAB_PIPE="1", PATHLAB_FEED=str(feed.resolve()))
    if a.fine:
        if a.buckets or a.custom != "mix":
            p.error("the fine clock requires the original planner and mix")
        # 76,690 entities become 30 splits. Close each non-empty set part.
        env.update(PATHLAB_FINE="1", WIKIDATA_GROUP_SOURCE_GB=str(1 / 1024**3))
    if a.buckets:
        if a.profile:
            p.error("the archived clock is for the original layout")
        env["PATHLAB_BUCKETS"] = "1"
    if a.profile:
        dst = a.out / "profile.json"
        dst.write_bytes(a.profile.read_bytes())
        env["PATHLAB_PROFILE"] = str(dst.resolve())
    with (a.out / "driver.log").open("w") as log:
        subprocess.run([sys.executable, str(FULL / "run.py"), "run", "--release", "20261221",
                        "--cache", str(a.cache), "--custom", a.custom, "--keep", "--no-cards",
                        "--interval", "0.4", "--out", str(a.out)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
