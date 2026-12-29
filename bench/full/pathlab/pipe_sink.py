"""Local receiver for unscaled payloads. No sockets, remote endpoints, or release weights."""
import fcntl
import hashlib
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from pathlab.sink import Sink

BLOCK = 64 << 10


def send(fd, batch):
    """One byte stream per API call. An unexpected length at either end is fatal."""
    digest = hashlib.sha256()
    with os.fdopen(fd, "wb") as pipe:
        for src, _, size in batch:
            n = 0
            with io.BytesIO(src) if isinstance(src, bytes) else src.open("rb") as f:
                while block := f.read(BLOCK):
                    n += pipe.write(block)
                    digest.update(block)
            if n != size:
                raise ValueError("source length changed")
    return digest.hexdigest()


def transfer(batch, start, rate):
    # All writers use real, bounded kernel pipes, even at rate zero. Drain
    # at the target rate from this call's start without accumulating idle
    # credit between requests. Each direction's lock covers this whole call.
    count = 0
    digest = hashlib.sha256()
    pending = []
    with ThreadPoolExecutor(1) as pool:
        r, w = os.pipe()
        with os.fdopen(r, "rb") as pipe:
            sender = pool.submit(send, w, batch)
            for _, dst, size in batch:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                pending.append((tmp, dst))
                with tmp.open("wb") as out:
                    left = size
                    while left:
                        block = pipe.read(min(BLOCK, left))
                        if not block or out.write(block) != len(block):
                            raise OSError("incomplete local transfer")
                        digest.update(block)
                        count += len(block)
                        left -= len(block)
                        if rate:
                            due = start + round(count * 1000 / rate)
                            if (delta := due - time.monotonic_ns()) > 0:
                                time.sleep(delta / 1e9)
            if pipe.read(1):
                raise OSError("excess local payload")
        if sender.result() != digest.hexdigest():
            raise ValueError("local stream digest mismatch")
    # No publication from a truncated, overlong or corrupt stream.
    for tmp, dst in pending:
        tmp.replace(dst)
    return count, digest.hexdigest()


class PipeSink(Sink):
    """Collect the stand-in's placements by call, then receive them through a pipe.

    Private checkpoint placement and restoration stay local, using Checkpoints.
    Only the two unscaled release arms and the observed path-based commits
    are supported here. Unsupported operations fail closed.
    """

    def __init__(self, root):
        super().__init__(root)
        if self.profile or self.store not in ("remote", "disk"):
            raise ValueError("pipe requires an unscaled remote or disk case")
        self.pending = threading.local()

    def _place(self, src, dst):
        if not hasattr(self.pending, "batch"):
            self.pending.batch = []
        size = len(src) if isinstance(src, bytes) else src.stat().st_size
        self.pending.batch.append((src, dst, size))

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, revision=None, **kw):
        if not isinstance(path_or_fileobj, (bytes, bytearray)):
            raise TypeError("expected initial card bytes")
        self._place(bytes(path_or_fileobj), self._dir(repo_id, revision) / path_in_repo)
        self._upload(repo_id, "file", len(path_or_fileobj), 1)

    def create_commit(self, repo_id, operations, commit_message=None, revision=None, run_as_future=False, **kw):
        if run_as_future:
            raise ValueError("unexpected future commit")
        folder = self._dir(repo_id, revision)
        removes, additions = [], []
        for op in operations:
            path = folder / op.path_in_repo
            if hasattr(op, "path_or_fileobj"):
                if not isinstance(op.path_or_fileobj, (str, Path)) or getattr(op, "_bench_sent", False):
                    raise ValueError("expected path additions without preupload")
                additions.append((Path(op.path_or_fileobj), path))
            elif hasattr(op, "src_path_in_repo") or path.is_dir():
                raise ValueError("unexpected copy or directory operation")
            else:
                removes.append(path)
        for src, dst in additions:
            self._place(src, dst)
        self._upload(repo_id, "commit", sum(src.stat().st_size for src, _ in additions), len(additions),
                     deletes=len(removes))
        for path in removes:
            path.unlink(missing_ok=True)
        oid = hashlib.sha1(repr(sorted(op.path_in_repo for op in operations)).encode()).hexdigest()
        return SimpleNamespace(oid=oid, commit_message=commit_message)

    def charge(self, direction, repo, kind, size):
        batch, self.pending.batch = getattr(self.pending, "batch", []), []
        if sum(n for _, _, n in batch) != size or kind not in ("file", "commit", "group", "snapshot"):
            raise ValueError("payload mismatch or unsupported call")
        if not size:
            if batch:
                raise ValueError("unexpected zero-byte file")
            return
        rate = self.up if direction == "up" else (75 if self.up else 0)
        epoch, arrived = time.time(), time.monotonic_ns()
        with (self.logs / direction).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            start = time.monotonic_ns()
            end = start + (round(size * 1000 / rate) if rate else 0)
            count, digest = transfer(batch, start, rate)
            ack = time.monotonic_ns()
        if count != size or ack < end:
            raise ValueError("short or early transfer")
        for _, dst, _ in batch:
            st = dst.stat()
            self._log("placed", dict(path=str(dst), ino=st.st_ino, size=st.st_size,
                                     mtime_ns=st.st_mtime_ns, how="copy"))
        self._log("link", dict(repo=repo, kind=kind, direction=direction, bytes=size, epoch=epoch,
                               arrived=arrived, start=start, end=end, ack=ack, files=len(batch),
                               received=count, stream_sha256=digest))
