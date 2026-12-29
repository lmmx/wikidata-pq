"""How much disk can verifying and retiring a table's groups before its sort save?"""
import csv
import itertools
import statistics
import sys

from bounds import disk
from model import GROUP, PUB, RATES, RUNS, schedule
from release import RELEASE_DUMP_BYTES


def estimate(trace, store):
    # Require the private groups and their restored names to be hard links.
    # Until handoff, the groups and a separate compacted copy fit in 2x source.
    # After it the copy is one of the 2x (claims 3x) active-sort working set.
    retained = dict(GROUP)
    if store == "spill":
        del retained["scholar", "claims"]
    peaks = [(RELEASE_DUMP_BYTES + sum(retained.values()), ("before", "writers"))]
    for i, event in enumerate(trace):
        key = event["key"]
        retained.pop(key, None)
        src = GROUP.get(key, PUB[key])
        live = RELEASE_DUMP_BYTES + sum(retained.values()) + (3 if key[1] == "claims" else 2) * src
        for prev in trace[:i]:
            old = prev["key"]
            if prev["drain"] > event["begin"]:
                live += PUB[old] + GROUP.get(old, PUB[old])
            elif old[1] != "claims":
                live += PUB[old]
        peaks.append((live, key))
    if retained:
        raise ValueError("schedule omitted a table")
    peak, key = max(peaks)
    return round(peak / 1e9, 1), ".".join(key)


def grid():
    for store, m, s, gate, rate in itertools.product(("disk", "spill"), (0, 5), (0, 5), (32, 64), RATES):
        walls, peaks, retain = [], [], []
        for job in RUNS:
            trace = []
            walls.append(schedule(job, rate, store, m, s, gate, trace=trace))
            peaks.append(estimate(trace, store))
            retain.append(disk(trace, "spill" if store == "spill" else "both"))
        peak, event = max(peaks)
        yield [store, m, s, gate, rate, round(statistics.mean(walls)), *map(max, zip(*retain)), peak, event]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["store", "main", "scholar", "gate", "MBps", "seconds", "linked_GB", "copied_GB",
                     "retired_GB", "peak_table"])
    writer.writerows(grid())
