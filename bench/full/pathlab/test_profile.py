"""No cached dump needed. Check the release service accounting and stream handoff."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from feed import feed
from model import DATA, GROUP, PUB
from profile_link import delay_ns, make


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
