"""Crash at recorded transitions on real data. Offline, fresh directory, no timing claim."""
import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

from case import FULL, environment
from receipt import branch_digest

BIN = Path(sys.executable).parent
RELEASE = "20261221"


def interrupt(point):
    from wikidata import compact, main
    from wikidata.push import core
    from pathlab.sink import Sink

    if not isinstance(main.HfApi(), Sink):
        raise RuntimeError("requires offline sink")
    if point == "sourced":
        private = main.HfApi().checkpoints.root
        unlink = Path.unlink

        def one(path, *args, **kwargs):
            unlink(path, *args, **kwargs)
            if path.is_relative_to(private) and path.suffix == ".parquet":
                os._exit(91)

        Path.unlink = one
        main.finalise()
        raise RuntimeError("no private file removed")
    module = core if point == "pushed" else compact
    original = module.record_stage

    def record(state, item, stage):
        original(state, item, stage)
        if stage == point:
            os._exit(91)

    module.record_stage = record
    (main.run if point == "pushed" else main.finalise)()


def exercise(cache, work, reference, retire=False):
    sys.path.insert(0, str(FULL))
    from report import post_checks

    root = work.resolve()
    root.mkdir(parents=True)
    hub = root / "fakehub"
    data = root / "releases" / RELEASE
    dump = data / "dump" / f"wikidata-{RELEASE}-all.json.bz2"
    dump.parent.mkdir(parents=True)
    os.link(cache / RELEASE / "custom-mix.json.bz2", dump)
    env = dict(environment("retire" if retire else "both", 0), WIKIDATA_RELEASE=RELEASE, WIKIDATA_WORKERS="2",
               BENCH_FULL_HUB=str(hub), BENCH_FULL_CARDS="0",
               PYTHONPATH=os.pathsep.join([str(FULL / "hook"), str(FULL)]))
    history = []

    def call(cmd, point=None, scholar=False):
        command = [BIN / cmd] if not point else [sys.executable, Path(__file__).resolve(), "interrupt", point]
        with (root / "run.log").open("a") as log:
            rc = subprocess.run(command, cwd=root, env=dict(env, WIKIDATA_SCHOLAR="1" if scholar else ""),
                                stdout=log, stderr=log).returncode
        if rc != (91 if point else 0):
            raise RuntimeError(f"{cmd} {point} returned {rc}")
        event = dict(cmd=cmd, scholar=scholar, rc=rc)
        if point:
            ledger = {"pushed": "groups", "downloaded": "compact", "sourced": "sort"}[point]
            entry = json.loads((data / "state" / (ledger + ".jsonl")).read_text().splitlines()[-1])
            if entry["stage"] != point:
                raise RuntimeError(entry)
            event["persisted"] = entry
            if point == "sourced":
                folder = hub / ".bench/groups/permutans__wikidata-labels"
                event["remaining"] = len(list(folder.rglob("*.parquet")))
                restores = (hub / ".bench/restored.jsonl").read_text().splitlines()
                event["before"] = next(r["files"] for r in map(json.loads, restores)
                                       if r["repo"] == "permutans/wikidata-labels")
                if entry["table"] != "labels" or not 0 < event["remaining"] == event["before"] - 1:
                    raise RuntimeError("expected an interruption after one private file")
        history.append(event)

    call("split-dump")
    call("process-wikidata", "pushed")
    call("process-wikidata")
    call("process-wikidata", scholar=True)
    call("finalise-wikidata", "downloaded")
    if retire:
        call("finalise-wikidata", "sourced")
    with gzip.open(reference) as f:
        expected = json.load(f)
    for _ in range(2):
        call("finalise-release-runs")
        post = post_checks(root, hub, RELEASE)
        for key in ("published", "published_digest"):
            if post[key] != expected["post"][key]:
                raise RuntimeError(f"{key} differs after recovery")
        done = sorted(p.parent.parent.name for p in (root / "releases").glob("*/state/finalise.done"))
        if post["placed_changed"] or done != [RELEASE, RELEASE + "-scholar"]:
            raise RuntimeError("incomplete recovery")
        all_files = branch_digest(hub)
        if all_files != expected["summary"]["all_files"]:
            raise RuntimeError("branch differs after recovery")
        if retire and list((hub / ".bench/groups").rglob("*.parquet")):
            raise RuntimeError("unreclaimed private files")
        history[-1].update(done=done, digest=post["published_digest"], all_files=all_files)
    return dict(events=history, post=post, all_files=all_files)


if __name__ == "__main__":
    if sys.argv[1:2] == ["interrupt"]:
        interrupt(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("cache", "work", "reference"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--retire", action="store_true")
        a = parser.parse_args()
        print(json.dumps(exercise(a.cache, a.work, a.reference, a.retire), indent=2))
