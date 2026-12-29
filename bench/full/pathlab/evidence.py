"""Check the separate byte and timing campaigns using existing local git objects."""
import hashlib
import json
import os
import subprocess

from model import JOURNAL, LINK, RATES, RUNS, schedule

MERGE = "4b0ce7d173058587b3a41c2dd34551ae13ee011c"
RESULTS = "f971eace9367b8917690d111225435b4c65ddea3"
QUICK = f"{RESULTS}:runs/quick/{MERGE}.json"
TIMES = JOURNAL / "2026-12-28-group-merger-on-ci/ci-rounds.jsonl"


def reconcile():
    reports = []
    for job, timing in zip(TIMES.read_text().splitlines(), RUNS, strict=True):
        info = json.loads(job)
        if not info["parity_ok"]:
            raise ValueError("source CI job failed parity")
        for rate in RATES:
            estimate = schedule(timing, rate)
            archived = timing[f"release_wall_link_{rate}_modelled"]
            if abs(estimate - archived) >= 2:
                raise ValueError("reference reconstruction failed")
            reports.append(dict(round=info["round"], rate=rate, archived=archived,
                                reconstructed=round(estimate, 3), delta=round(estimate - archived, 3)))
    return reports


def evidence():
    data = subprocess.check_output(["git", "show", QUICK], env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
    jobs = json.loads(data)
    if len(jobs) != 6:
        raise ValueError("expected all six jobs")
    for job in jobs:
        after = [r["finalise_link_bytes"] for r in job["runs"] if r["arm"] == "after"]
        if not job["parity_ok"] or job["arms"]["after"]["sha"] != MERGE or after != [LINK]:
            raise ValueError("inconsistent source job or byte vector")
    return dict(byte_source=QUICK, quick_sha256=hashlib.sha256(data).hexdigest(), identical_vectors=len(jobs),
                timing_source=str(TIMES.relative_to(JOURNAL.parent.parent)),
                timing_sha256=hashlib.sha256(TIMES.read_bytes()).hexdigest(), comparison=reconcile())


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2))
