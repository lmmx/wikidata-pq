"""Offline-only transport for bench/full. The ordinary stand-in retains the file semantics."""
import fcntl
import hashlib
import os
import time
from pathlib import Path

from bench_full_standin import LocalHub, _table


def check_files(root, expected):
    """No inferred success from an empty listing, stale extra key or same-sized file."""
    if expected is None:
        raise RuntimeError("missing verified group ledger")
    found = {str(p.relative_to(root)): p for p in root.rglob("*.parquet")}
    if found.keys() != expected.keys():
        raise RuntimeError(f"checkpoint paths differ: {found.keys() ^ expected.keys()}")
    for name, path in found.items():
        size, digest = expected[name]
        with path.open("rb") as f:
            if path.stat().st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(f"checkpoint changed: {name}")


class Sink(LocalHub):
    """Shared full-duplex FIFO. A call blocks before acknowledgement, incl. worker threads.

    Like LocalHub, placements are links. No subsequent stage may consume a call's
    result until ack. For checkpoint groups even the fake build branch sees no file.
    """

    def __init__(self, root):
        super().__init__(root)
        self.up = float(os.environ["PATHLAB_RATE"])
        self.checkpoints = LocalHub(self.logs / "groups") if os.environ["PATHLAB_STORE"] == "disk" else None

    def charge(self, direction, repo, kind, size):
        if not size:
            return
        rate = self.up if direction == "up" else (75 if self.up else 0)
        arrived = time.monotonic_ns()
        # Separate open file descriptions, even within a process. No accumulating
        # idle credit. Reserve intervals under the lock, sleep outside it.
        with (self.logs / direction).open("a+") as clock:
            fcntl.flock(clock, fcntl.LOCK_EX)
            clock.seek(0)
            start = max(time.monotonic_ns(), int(clock.read() or 0))
            end = start + (round(size * 1000 / rate) if rate else 0)
            clock.truncate(0)
            clock.write(str(end))
        remaining = end - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
        self._log("link", dict(repo=repo, kind=kind, direction=direction, bytes=size,
                               arrived=arrived, start=start, end=end, ack=time.monotonic_ns()))

    def _upload(self, repo_id, kind, nbytes, files, **extra):
        self.charge("up", repo_id, kind, nbytes)
        super()._upload(repo_id, kind, nbytes, files, **extra)

    def _download(self, repo_id, kind, nbytes, files):
        self.charge("down", repo_id, kind, nbytes)
        super()._download(repo_id, kind, nbytes, files)

    def upload_folder(self, *args, **kwargs):
        # Only push.core._push_table uses upload_folder.
        if self.checkpoints:
            return self.checkpoints.upload_folder(*args, **kwargs)
        return super().upload_folder(*args, **kwargs)

    def get_paths_info(self, *args, **kwargs):
        if self.checkpoints:  # push.core.verify_group
            return self.checkpoints.get_paths_info(*args, **kwargs)
        return super().get_paths_info(*args, **kwargs)

    def snapshot_download(self, repo_id, **kw):
        if self.checkpoints and kw.get("allow_patterns") == "*/chunks-*.parquet":
            from wikidata.compact import kept_files
            from wikidata.config import STATE_DIR, Table

            expected = kept_files(Table(_table(repo_id)), STATE_DIR)
            out = self.checkpoints.snapshot_download(repo_id, **kw)
            check_files(Path(out), expected)
            self._log("restored", dict(repo=repo_id, files=len(expected),
                                       bytes=sum(pair[0] for pair in expected.values())))
            return out
        return super().snapshot_download(repo_id, **kw)


def configure(main):
    """Use the production switches per set and recheck restored bytes on restart."""
    if os.environ.get("PATHLAB_ORDER") == "asymmetric":
        main.FINALISE_CLAIMS_LAST = not main.SCHOLAR
    if os.environ["PATHLAB_STORE"] == "disk":
        from wikidata import compact
        from wikidata.config import STATE_DIR, Table

        rewrite = compact.rewrite_table

        def checked(table, last_chunk):
            # Also reached if interrupted after the 'downloaded' ledger row.
            if table != Table.CLAIMS_LABELS:
                check_files(compact._src_dir(table), compact.kept_files(table, STATE_DIR))
            return rewrite(table, last_chunk)

        compact.rewrite_table = checked
