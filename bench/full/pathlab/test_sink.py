"""Run directly with the project's Python."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import monitor
import standin

sys.modules["bench_full_standin"] = standin
from pathlab.sink import Sink, check_files, check_inventory


class TestSink(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch.dict(os.environ, PATHLAB_RATE="7", PATHLAB_STORE="disk"):
            self.sink = Sink(self.root / "hub")
        self.src = self.root / "stage"
        self.file = self.src / "en/chunks-00000-00001.parquet"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"good")
        self.expected = {str(self.file.relative_to(self.src)): [4, hashlib.sha256(b"good").hexdigest()]}

    def test_pin(self):
        with patch.dict(os.environ, PATHLAB_RATE="7", PATHLAB_STORE="disk", PATHLAB_RETIRE="1"):
            with self.assertRaisesRegex(RuntimeError, "mode changed"):
                Sink(self.root / "hub")
            (self.sink.logs / "checkpoint-mode.json").unlink()
            with self.assertRaisesRegex(RuntimeError, "unmarked"):
                Sink(self.root / "hub")

    def test_integrity(self):
        check_files(self.src, self.expected)
        for bad in (None, {}, {"absent": [4, "hash"]}):
            with self.assertRaises(RuntimeError):
                check_files(self.src, bad)
        self.file.write_bytes(b"evil")
        with self.assertRaises(RuntimeError):
            check_files(self.src, self.expected)
        self.file.unlink()
        with self.assertRaises(RuntimeError):
            check_files(self.src, self.expected)

    def test_missing_before_verify(self):
        path = next(iter(self.expected))
        recorded = {path: self.expected[path][1]}
        check_inventory(recorded, self.expected)
        with self.assertRaises(RuntimeError):
            check_inventory(recorded, {})
        with self.assertRaises(RuntimeError):
            check_inventory({}, self.expected)

    def test_retry(self):
        for _ in range(2):
            self.sink.upload_folder("abc", self.src, "*/*.parquet", "build")
        self.assertFalse(list(self.root.rglob("*.part")))
        self.file.unlink()
        self.assertEqual(self.sink.list_repo_files("abc", "build"), [])
        self.assertFalse((self.sink.logs / "link.jsonl").exists())
        check_files(self.sink.checkpoints._dir("abc", "build"), self.expected)

    def test_shared(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: self.sink.charge("up", "abc", "commit", 70000), range(8)))
        events = [json.loads(row) for row in (self.sink.logs / "link.jsonl").read_text().splitlines()]
        self.assertEqual(len(events), 8)
        self.assertGreaterEqual(max(e["ack"] for e in events) - min(e["start"] for e in events), 80000000)

    def test_tree(self):
        p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        try:
            self.assertIn(p.pid, monitor.tree(os.getpid()))
        finally:
            p.communicate(b"\n")


if __name__ == "__main__":
    unittest.main()
