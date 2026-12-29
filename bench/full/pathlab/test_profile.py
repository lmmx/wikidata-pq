"""No cached dump needed. Check the release service accounting and stream handoff."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from feed import feed
from model import DATA, GROUP, PUB
from profile_link import delay_ns, make, require_fine_reference


class ProfileTest(unittest.TestCase):
    def test_payload(self):
        receipt = DATA / "raw/p1-base-7.json.gz"
        profile = make(receipt)
        with gzip.open(receipt) as f:
            r = json.load(f)
        for records, kind, mbps, vector in (("uploads", "group", 7, GROUP),
                                             ("uploads", "commit", 7, PUB),
                                             ("downloads", "snapshot", 75, GROUP)):
            seconds = sum(delay_ns(profile, kind, e["repo"], e["bytes"], mbps)
                          for e in r[records] if e["kind"] == kind and e["bytes"]) / 1e9
            self.assertAlmostEqual(seconds, sum(vector.values()) / (mbps * 1e6 * profile["clock"]), places=6)

    def test_reference(self):
        stock = json.loads((DATA / "stock.json").read_text())
        with gzip.open(DATA / "raw/p1-base-7.json.gz") as f:
            r = json.load(f)
        r["summary"]["rate"] = 0
        r["profile"] = None
        r["outputs"]["split_chunks"] = 30
        groups = {}
        for name in ("main", "scholar"):
            r["outputs"][name]["parts"] = 30
            groups[name] = list(range(30))
        r["fine"] = dict(entities_per_chunk=2557, groups=groups)
        require_fine_reference(r, stock)
        for obj, key, bad in [(r["summary"], "rate", 7), (r, "profile", {}),
                              (r["outputs"]["main"], "rows", 1), (groups, "scholar", [0, 1]),
                              (r["post"], "published_digest", ""), (r["summary"], "all_files", "")]:
            old, obj[key] = obj[key], bad
            with self.assertRaises(ValueError):
                require_fine_reference(r, stock)
            obj[key] = old

    def test_orders(self):
        from replay import ORDER, plan

        self.assertEqual(plan({}), ORDER)
        seq = plan({"fine": {}})
        self.assertEqual(len(set(seq)), 20)
        for i in range(0, 16, 2):
            a, b = seq[i:i + 2]
            self.assertEqual((a[0], a[2]), (b[0], b[2]))
            self.assertEqual([a[1], b[1]], ["base", "both"] if i % 4 == 0 else ["both", "base"])
        self.assertEqual([x[2] for x in seq[:16]], [7] * 6 + [30] * 6 + [60] * 2 + [120] * 2)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "sample", Path(tmp) / "dump"
            src.write_bytes(b"abc")
            profile = dict(sha="wrong", source_s=0, clock=64)
            with self.assertRaises(ValueError):
                feed(src, dst, profile)
            self.assertFalse(dst.exists())
            dst.with_suffix(".part").unlink()
            profile["sha"] = hashlib.sha256(b"abc").hexdigest()
            feed(src, dst, profile)
            self.assertEqual(dst.read_bytes(), b"abc")
            self.assertFalse(dst.with_suffix(".part").exists())


if __name__ == "__main__":
    unittest.main()
