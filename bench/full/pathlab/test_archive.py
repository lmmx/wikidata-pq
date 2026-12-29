"""Verify receipts, timings and model against frozen evidence without a dump or services."""
import gzip
import hashlib
import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from analyze import read
from campaign import identity
from model import DATA
from profile_link import make


class Archive(unittest.TestCase):
    def test_stock(self):
        stock = json.loads((DATA / "stock.json").read_text())
        self.assertEqual(stock["code"]["commit"], "d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72")
        self.assertTrue(stock["ok"] and not stock["code"]["dirty"])
        self.assertEqual(stock["finalised"], {"main": True, "scholar": True})
        self.assertEqual(stock["post"]["placed_changed"], 0)
        observed = (stock["dump"]["sha256"], stock["outputs"], stock["post"]["published"],
                    stock["post"]["published_digest"], stock["all_files"])
        self.assertEqual(observed, identity(read(DATA / "raw/p1-base-7.json.gz")))

    def test_recovery(self):
        r = json.loads((DATA / "recovery.json").read_text())
        events = r["events"]
        self.assertEqual([e["rc"] for e in events], [0, 91, 0, 0, 91, 0, 0])
        self.assertEqual(events[1]["persisted"], {"first": 0, "last": 3, "stage": "pushed"})
        self.assertEqual(events[4]["persisted"], {"table": "labels", "stage": "downloaded"})
        self.assertEqual([e["cmd"] for e in events[-2:]], ["finalise-release-runs"] * 2)
        stock = json.loads((DATA / "stock.json").read_text())
        self.assertEqual(r["post"]["placed_changed"], 0)
        for key in ("published", "published_digest"):
            self.assertEqual(r["post"][key], stock["post"][key])
        self.assertEqual(r["all_files"], stock["all_files"])

    def test_fragments(self):
        data = json.loads((DATA / "fragments.json").read_text())
        code = DATA.parent / "2026-10-26-xet-dedup/xetchunk.c"
        self.assertEqual(data["chunker_sha256"], hashlib.sha256(code.read_bytes()).hexdigest())
        standard, multi = read(DATA / "raw/p1-both-7.json.gz"), read(DATA / "buckets/both.json.gz")
        self.assertEqual(data["input"], standard["dump"]["sha256"])
        self.assertEqual(data["groups"]["total"]["bytes"], standard["summary"]["local"])
        for kind in ("groups", "published_from_groups", "multipart_from_published"):
            info = data[kind]
            for key, n in info["total"].items():
                self.assertEqual(sum(row[key] for row in info["repos"].values()), n)
            if kind != "groups":
                ref = standard if kind == "published_from_groups" else multi
                self.assertEqual(info["digest"], ref["post"]["published_digest"])
                for key in ("files", "bytes"):
                    self.assertEqual(info["total"][key], sum(t[key] for tables in ref["post"]["published"].values()
                                                            for t in tables.values()))
        self.assertEqual(data["published_from_groups"]["total"]["matched_bytes"], 0)

    def test_reconstruction(self):
        from evidence import QUICK, TIMES, reconcile

        proof = json.loads((DATA / "reconstruction.json").read_text())
        self.assertEqual(proof["byte_source"], QUICK)
        self.assertEqual(proof["timing_sha256"], hashlib.sha256(TIMES.read_bytes()).hexdigest())
        self.assertEqual(len(proof["comparison"]), 24)
        self.assertEqual(proof["comparison"], reconcile())

    def test_bounds(self):
        with gzip.open(DATA / "bounds.jsonl.gz") as f:
            self.assertEqual(f.read(), subprocess.check_output([sys.executable, Path(__file__).with_name("bounds.py")]))

    def test_service(self):
        from service import chart, records, split

        self.assertEqual(chart(list(records(DATA, paired=True))), (DATA / "service.svg").read_text())

        for arm, group in (("both", 0), ("base", 271.283)):
            for i in (1, 2, 3):
                r = read(DATA / f"replay/raw/r{i}-{arm}-7.json.gz")
                stats, segments = split(r)
                self.assertAlmostEqual(stats[1], group, places=3)
                self.assertAlmostEqual(stats[2], 278.248, places=3)
                self.assertAlmostEqual(sum(stats[:5]), r["summary"]["wall_s"])
                self.assertGreater(len(segments), 1)

    def test_reports(self):
        for script, wanted in [("model", "grid"), ("sensitivity", "stress"), ("retention", "retention")]:
            result = subprocess.check_output([sys.executable, Path(__file__).with_name(script + ".py")])
            self.assertEqual(result, (DATA / f"{wanted}.csv").read_bytes())
        for directory in (DATA, DATA / "replay", DATA / "fine"):
            options = ["--pairs-only"] if directory.name == "fine" else []
            p = subprocess.run([sys.executable, Path(__file__).with_name("analyze.py"), directory / "raw", *options],
                               check=True, capture_output=True)
            self.assertEqual(p.stdout, (directory / "runs.csv").read_bytes())
            saved = json.loads((directory / "intervals.json").read_text())
            for metric, stats in json.loads(p.stderr).items():
                for k, v in stats.items():
                    self.assertAlmostEqual(v, saved[metric][k])

    def test_calls(self):
        ref = DATA / "raw/p1-base-7.json.gz"
        profile = make(ref)
        self.assertEqual(profile, json.loads((DATA / "replay/clock.json").read_text()))
        fine_ref = DATA / "fine/calibration.json.gz"
        fine_profile = make(fine_ref)
        self.assertEqual(fine_profile, json.loads((DATA / "fine/clock.json").read_text()))
        self.assertEqual(fine_profile, make(DATA / "fine/pilot.json.gz"))
        fine = identity(read(fine_ref))
        default = identity(read(ref))
        multipart = identity(read(DATA / "buckets/base.json.gz"))
        for path in DATA.rglob("*.json.gz"):
            with self.subTest(path=path):
                r = read(path)
                series = path.relative_to(DATA).parts[0]
                self.assertEqual(identity(r), {"fine": fine, "buckets": multipart}.get(series, default))
                if series == "fine":
                    self.assertEqual(r["fine"], fine_profile["fine"])
                self.assertEqual(r["finalised"], {"main": True, "scholar": True})
                self.assertEqual(r["post"]["placed_changed"], 0)
                rate = r["summary"]["rate"]
                scaled = series in ("replay", "fine") and path.parent.name == "raw"
                active = fine_profile if series == "fine" else profile
                if scaled:
                    self.assertEqual(r["profile"], active)
                else:
                    self.assertIsNone(r.get("profile"))
                for way, calls in (("up", "uploads"), ("down", "downloads")):
                    events = sorted((e for e in r["link"] if e["direction"] == way), key=lambda e: e["start"])
                    self.assertEqual(Counter((e["repo"], e["kind"], e["bytes"]) for e in events),
                                     Counter((e["repo"], e["kind"], e["bytes"]) for e in r[calls] if e["bytes"]))
                    last = 0
                    for e in events:
                        self.assertGreaterEqual(e["start"], max(e["arrived"], last))
                        self.assertGreaterEqual(e["ack"], e["end"])
                        last = e["end"]
                        weight = 1
                        if scaled and e["kind"] != "file":
                            info = active["published" if e["kind"] == "commit" else "group"][e["repo"]]
                            weight = info["release"] / info["sample"] / active["clock"]
                        seconds = weight * e["bytes"] / ((rate if way == "up" else 75) * 1e6) if rate else 0
                        self.assertAlmostEqual(e["end"] - e["start"], seconds * 1e9, delta=1)


if __name__ == "__main__":
    unittest.main()
