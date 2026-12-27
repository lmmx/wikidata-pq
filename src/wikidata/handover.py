"""The files a chunk's steps hand to its group's close, by sha256.

A chunk's files wait on disk, from the split until its group closes (hundreds of chunks
later, or after a restart), and are then mostly copied as bytes, not decoded: one damaged
meanwhile, its length and row count the same, would be uploaded as it is. So each has its
sha256 recorded as it is made, and checked once the close has read it. In the audit dir,
`sha256/chunk_{N}.json`:

- `split`: those of the files the split wrote for the chunk, from its manifest, recorded as
  the chunk is pulled (dump.check_chunk). The process step moves them into place as they are;
- `files`: those of the files the partition step leaves for the close, by path: the
  split's for a file it built, or else taken then (record_partitioned).

A group's merged files have theirs in `staging/.merged/{group}/{table}.sha256.json`, written
before the files they were made from are deleted and checked once they are uploaded, until
the group is done (push.core)."""

import functools
import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

# Files of at least this size are hashed on threads, and smaller ones one after another: a
# group's thousands of small files took 2.5 times as long on 4 threads, passing the GIL
# between them, and 4 times the CPU
HASH_THREADS = min(os.cpu_count() or 1, 8)
HASH_THREAD_BYTES = 4 * 1024**2


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_files(paths: Iterable[Path]) -> dict[str, str]:
    """Each file's sha256, by its path as given."""
    paths = [Path(p) for p in paths]
    large = [p for p in paths if p.stat().st_size >= HASH_THREAD_BYTES]
    with ThreadPoolExecutor(HASH_THREADS) as pool:
        hashed = dict(zip(large, pool.map(sha256, large), strict=True))
        return {str(p): hashed[p] if p in hashed else sha256(p) for p in paths}


def _record_path(audit_dir: Path, name: str) -> Path:
    return audit_dir / "sha256" / f"{Path(name).stem}.json"


def _read(audit_dir: Path, name: str) -> dict:
    path = _record_path(audit_dir, name)
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(path)


def record_pulled(audit_dir: Path, name: str, split: dict[str, str | None] | None) -> None:
    """Record the split's sha256s of the files of the chunk file `name` (none: a split
    made before its manifest had them, whose files are hashed as they are partitioned)."""
    write_json(_record_path(audit_dir, name), {"split": {k: v for k, v in (split or {}).items() if v is not None}})


def _key(table: str, path: Path) -> str:
    """A file's name in the record: its path from its table's directory."""
    parts = path.parts
    return "/".join(parts[len(parts) - 1 - parts[::-1].index(table):])


def record_partitioned(audit_dir: Path, name: str, files: list[tuple[str, str, Path]]) -> None:
    """Record the sha256 of each file the chunk's partition step leaves for its group's
    close: each its table, the name it has among the split's (its table, or its table's
    index), and its path."""
    split = _read(audit_dir, name).get("split", {})
    out = {_key(table, p): split.get(kind) or sha256(p) for table, kind, p in files}
    write_json(_record_path(audit_dir, name), {"split": split, "files": out})


@functools.cache  # (once a run)
def _note_unrecorded() -> None:
    print("[push] Chunks partitioned before their files' sha256s were recorded: those files are not checked", flush=True)


def check_partitioned(audit_dir: Path, chunks: Iterable[int], table: str, paths: Iterable[Path]) -> None:
    """Halt unless each of `paths`, the table's files of the group's `chunks`, is as it was
    when made. Called once they have been read, so what was read is what was made."""
    records = [_read(audit_dir, f"chunk_{c}") for c in chunks]
    want = {k: v for r in records for k, v in r.get("files", {}).items()}
    files = {_key(table, p): p for p in map(Path, paths)}
    if any("files" not in r for r in records):
        _note_unrecorded()
        files = {k: p for k, p in files.items() if k in want}
    got = hash_files(files.values())
    if bad := [str(p) for k, p in files.items() if got[str(p)] != want.get(k)]:
        raise ChangedOnDisk(bad, "partitioned")


@contextmanager
def reading(audit_dir: Path, chunks: Iterable[int], table: str, paths: Iterable[Path]) -> Iterator[None]:
    """The block reads `paths`, checked once it has (check_partitioned), and also if it
    fails, as it may on a damaged file: the damage is then what is raised."""
    paths = list(paths)
    try:
        yield
    except Exception as e:
        try:
            check_partitioned(audit_dir, chunks, table, [p for p in paths if os.path.exists(p)])
        except ChangedOnDisk as changed:
            raise changed from e
        raise
    check_partitioned(audit_dir, chunks, table, paths)


class ChangedOnDisk(RuntimeError):
    def __init__(self, files: list[str], since: str):
        super().__init__(f"[push] changed on disk since they were {since} (their sha256s differ): {files}: "
                         "see docs/reference/push.md, Files changed on disk")
