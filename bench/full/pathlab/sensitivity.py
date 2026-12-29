"""Transfer and disk stress scenarios. All numbers here are model outputs."""
import csv
import statistics
import sys

from model import GROUP, PUB, RATES, RUNS, schedule

# October 26 Xet journal, 1x clustered. No credit for unreported tables.
XET = {("main", "claims"): .01, ("scholar", "claims"): .31,
       ("main", "labels"): .28, ("main", "descriptions"): .23,
       ("main", "aliases"): .05, ("main", "links"): .47,
       ("scholar", "labels"): .74, ("scholar", "descriptions"): .74,
       ("scholar", "claims_labels"): .28, ("main", "claims_labels"): .28}


def output():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["store", "gate", "reuse", "extra_read_MB_s", "checkpoint_GB", "pub_wire_GB",
                     "rate", "mean_wall_s", "min_gain_s", "max_gain_s"])
    for reuse in (0, XET, .50):
        if isinstance(reuse, dict):
            wire = sum(n * (1 - reuse.get(k, 0)) for k, n in PUB.items())
        else:
            wire = (1 - reuse) * sum(PUB.values())
        for rate in RATES:
            baseline = [schedule(r, rate, reuse=reuse) for r in RUNS]
            for store in ("disk", "spill"):
                local = sum(GROUP.values()) - (GROUP["scholar", "claims"] if store == "spill" else 0)
                for gate in (32, 39, 40, 48, 64):
                    for read in (0, 75, 150, 500):
                        walls = [schedule(r, rate, store, 5, 0, gate, reuse, read_mbps=read) for r in RUNS]
                        gains = [b - a for b, a in zip(baseline, walls)]
                        writer.writerow([store, gate, "oct" if reuse is XET else reuse, read, round(local / 1e9, 2),
                                         round(wire / 1e9, 2), rate, round(statistics.mean(walls)),
                                         round(min(gains)), round(max(gains))])


if __name__ == "__main__":
    output()
