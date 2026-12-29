"""Service floors and disk envelopes under the release model, all decimal bytes."""
import json

from model import GROUP, PUB, RATES, RUNS, schedule
from release import RELEASE_DUMP_BYTES

ARMS = {"base": ("remote", 0, 0, 32), "local": ("disk", 0, 0, 32),
        "both": ("disk", 5, 0, 64), "spill": ("spill", 5, 0, 64),
        "lean": ("lean", 0, 0, 32)}


def disk(trace, arm):
    """October cross-run accounting. Conservative overlap at writer entry.

    Show two cases for retained sources, all hard-linked or all copied.
    A hard link saves the source only for a single-file compaction run.
    The model does not include audits, worker temp files, or filesystem overhead.
    """
    retained = set(GROUP) if arm != "base" else set()
    if arm == "spill":
        retained.remove(("scholar", "claims"))
    if arm == "lean":
        retained = {k for k in GROUP if k[0] == "main"}
    fixed = RELEASE_DUMP_BYTES + sum(GROUP[k] for k in retained)
    peaks = []
    for i, event in enumerate(trace):
        k = event["key"]
        src = GROUP.get(k, PUB[k])
        # Working set of active sort plus sources & output waiting for acks.
        usage = fixed + (3 if k[1] == "claims" else 2) * src
        shared = src if k in retained else 0
        for previous in trace[:i]:
            key = previous["key"]
            if previous["drain"] > event["begin"]:
                usage += PUB[key] + GROUP.get(key, PUB[key])
                if key in retained:
                    shared += GROUP[key]
            else:
                if key[1] != "claims":
                    usage += PUB[key]
                if arm == "lean" and key in retained and (k[0] == "scholar" or k[1] == "claims_labels"):
                    usage -= GROUP[key]
        peaks.append((usage - shared, usage))
    return [round(max(v) / 1e9, 1) for v in zip(*peaks)]


def evaluate(r, rate, arm):
    trace = []
    wall = schedule(r, rate, *ARMS[arm], trace=trace)
    source = max(r["release_compute_end_modelled"], r["release_split_end_modelled"])
    group = {"base": sum(GROUP.values()), "spill": GROUP["scholar", "claims"]}.get(arm, 0)
    if arm == "lean":
        group = sum(v for (s, _), v in GROUP.items() if s == "scholar")
    service = sum(PUB.values()) / (rate * 1e6)
    floor = max(source + service, service + group / (rate * 1e6), source + r["finalise_eta"] + 300)
    assert wall >= floor - 1
    return dict(wall=round(wall), floor=round(floor), headroom=round(wall - floor),
                disk_gb=disk(trace, arm), trace=trace)


if __name__ == "__main__":
    for i, r in enumerate(RUNS):
        for rate in RATES:
            for arm in ARMS:
                print(json.dumps(dict(job=i, rate=rate, arm=arm, **evaluate(r, rate, arm)),
                                 default=str, separators=(",", ":")))
