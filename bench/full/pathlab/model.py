"""Reconstruct #268 using its recorded stage times and #267 merge's quick byte counts."""
import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from overlap import FINALISE_TABLES
from release import RELEASE_SOURCE_BYTES

JOURNAL = Path(__file__).resolve().parents[3] / "docs/journal"
DATA = JOURNAL / "2026-12-29-release-path"
LINK = json.loads((DATA / "link.json").read_text())
RUNS = [json.loads(line)["figures"]["after"] for line in
        (JOURNAL / "2026-12-28-group-merger-on-ci/ci-rounds.jsonl").read_text().splitlines()]
RATES = (7, 30, 60, 120)


def scale(kind):
    return {(s, t): n * RELEASE_SOURCE_BYTES[s] / LINK["sample"][s]
            for s, tables in LINK[kind].items() for t, n in tables.items()}


GROUP, PUB = scale("group"), scale("published")
CLAIMS = sum(n for (_, t), n in GROUP.items() if t == "claims")
OTHER = sum(GROUP.values()) - CLAIMS


def spill_window(ready, remote, rate):
    """Only scholarly groups travel. 30 evenly spaced closes as in CI."""
    finish = 0
    for i in range(1, 31):
        finish = max(finish, ready * i / 30) + remote / (30 * rate * 1e6)
    return finish


def schedule(r, rate, store="remote", main=0, scholar=0, gate=32, reuse=0, trace=None, read_mbps=0):
    """One writer and FIFO link like overlap.finalise_link. Times absolute from dump start."""
    if store in ("disk", "spill", "lean"):
        t = free = max(r["release_compute_end_modelled"], r["release_split_end_modelled"])
    else:
        t = r[f"release_finalise_start_link_{rate}_modelled"]
        free = max(t, r[f"release_uploads_end_link_{rate}_modelled"])
    if store == "spill":
        free = spill_window(t, GROUP["scholar", "claims"], rate)
    if store == "lean":
        free = spill_window(t, sum(b for (s, _), b in GROUP.items() if s == "scholar"), rate)
    groups_done = free
    done, pending, ends = {}, [], []
    for i, (s, pos) in enumerate([("main", main), ("scholar", scholar), ("main", None)]):
        if store == "lean" and i:
            t = max(t, ends[-1])
        if i == 1:
            t = max(t, groups_done)
        if i == 2:
            t = max(t, ends[0])
        tables = []
        if pos is not None:
            tables = list(FINALISE_TABLES[1:])
            tables.insert(pos, "claims")
        if i:
            tables.append("claims_labels")
        for table in tables:
            key = s, table
            if table == "claims_labels":
                t = max(t, done[s, "claims"], done["main", "labels"], done["scholar", "labels"])
                begin = t
                t += 150
            else:
                while True:
                    live = [(a, c, b) for a, c, b in pending if c > t]
                    if (sum(b for a, _, b in live if a == s) <= LINK["pending"] and
                            sum(b for a, _, b in live if a != s) <= gate * 1e9):
                        break
                    t = min(c for _, c, _ in live)
                begin = t
                if (store == "remote" or (store == "lean" and s == "scholar")
                        or (store == "spill" and key == ("scholar", "claims"))):
                    t += GROUP[key] / 75e6
                if read_mbps and store != "remote" and not (store == "lean" and s == "scholar"):
                    t += GROUP[key] / (read_mbps * 1e6)
                share = r["finalise_claims_share"]
                t += r["finalise_eta"] * GROUP[key] * (
                    share / CLAIMS if table == "claims" else (1 - share) / OTHER)
            start = max(free, t)
            hit = reuse.get(key, 0) if isinstance(reuse, dict) else reuse
            free = done[key] = start + PUB[key] * (1 - hit) / (rate * 1e6)
            if key == ("main", "claims"):
                free += r["refs_eta"]
            if trace is not None:
                trace.append(dict(key=key, begin=begin, ready=t, send=start, ack=done[key], drain=free))
            pending.append((s, free, PUB[key]))
        ends.append(max(t, free))
    return max(t, free)


def grid():
    for store in ("remote", "keep", "disk"):
        for m, s, gate in itertools.product(range(6), range(6), (32, 64)):
            row = [store, m, s, gate]
            for rate in RATES:
                row.append(round(statistics.mean(schedule(r, rate, store, m, s, gate) for r in RUNS)))
            yield row


if __name__ == "__main__":
    for r in RUNS:
        for rate in RATES:
            actual = r[f"release_wall_link_{rate}_modelled"]
            assert abs(schedule(r, rate) - actual) < 2, (actual, schedule(r, rate))
    print("store,main_position,scholar_position,gate_gb,s7,s30,s60,s120")
    for row in grid():
        print(*row, sep=",")
