"""Real receiver byte paths and acknowledgement fences. No other service."""
import hashlib
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_sink  # install the existing stand-in first
from pathlab.pipe_sink import PipeSink, send, transfer


class Pipe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = "local/wikidata-claims"
        self.name = "all/chunks-00000-00001.parquet"
        self.src = self.root / "staged" / self.name
        self.src.parent.mkdir(parents=True)
        self.data = bytes(range(251)) * 576
        self.src.write_bytes(self.data)

    def sink(self, store="remote"):
        with patch.dict(os.environ, PATHLAB_RATE="7", PATHLAB_STORE=store):
            return PipeSink(self.root / "sink")

    def test_calls(self):
        sink = self.sink()
        branch = sink._dir(self.repo, "build")
        sink.upload_file(b"readme", "README.md", self.repo, "build")
        sink.upload_folder(self.repo, self.root / "staged", "*/*.parquet", "build")
        copy = self.root / "restore"
        sink.snapshot_download(self.repo, revision="build", local_dir=copy, allow_patterns="*/chunks-*.parquet")
        actual = copy / self.name
        self.assertFalse(self.src.samefile(branch / self.name))
        self.assertFalse(actual.samefile(branch / self.name))
        self.assertEqual(actual.read_bytes(), self.data)
        add = SimpleNamespace(path_or_fileobj=self.src, path_in_repo="all/part.parquet")
        delete = SimpleNamespace(path_in_repo=self.name)
        sink.create_commit(self.repo, [add, delete], revision="build")
        self.assertFalse((branch / self.name).exists())
        self.assertEqual((branch / add.path_in_repo).read_bytes(), self.data)
        self.assertEqual((branch / "README.md").read_bytes(), b"readme")
        link = list(map(json.loads, (sink.logs / "link.jsonl").read_text().splitlines()))
        self.assertEqual([e["kind"] for e in link], ["file", "group", "snapshot", "commit"])
        for e in link[1:]:
            self.assertEqual(e["received"], len(self.data))
            self.assertEqual(e["stream_sha256"], hashlib.sha256(self.data).hexdigest())
            self.assertGreaterEqual(e["ack"], e["end"])

    def test_private(self):
        sink = self.sink("disk")
        sink.upload_folder(self.repo, self.root / "staged", "*/*.parquet", "build")
        self.assertTrue(self.src.samefile(sink.checkpoints._dir(self.repo, "build") / self.name))
        self.assertFalse((sink.logs / "link.jsonl").exists())
        self.assertFalse((sink._dir(self.repo, "build") / self.name).exists())

    def test_bad_length(self):
        dst = self.root / "out"
        dst.write_bytes(b"old")
        for size in (1, len(self.data) + 1):
            with self.assertRaises((OSError, ValueError)):
                transfer([(self.src, dst, size)], time.monotonic_ns(), 0)
            self.assertEqual(dst.read_bytes(), b"old")
        transfer([(self.src, dst, len(self.data))], time.monotonic_ns(), 0)
        self.assertEqual(dst.read_bytes(), self.data)
        self.assertFalse(dst.with_name("out.part").exists())

    def test_corrupt_batch(self):
        def faulty(*args):
            send(*args)
            return "00" * 32

        batch = [(self.src, self.root / f"out{i}", len(self.data)) for i in range(2)]
        for _, dst, _ in batch:
            dst.write_bytes(b"previous")
        with patch("pathlab.pipe_sink.send", side_effect=faulty), self.assertRaisesRegex(ValueError, "digest"):
            transfer(batch, time.monotonic_ns(), 0)
        for _, dst, _ in batch:
            self.assertEqual(dst.read_bytes(), b"previous")

    def test_shared(self):
        sink = self.sink()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i: sink.upload_file(self.data, str(i), self.repo, "build"), range(5)))
        events = sorted(map(json.loads, (sink.logs / "link.jsonl").read_text().splitlines()), key=lambda e: e["start"])
        self.assertEqual(len(events), 5)
        for a, b in zip(events, events[1:]):
            self.assertGreaterEqual(b["start"], a["ack"])


if __name__ == "__main__":
    unittest.main()
