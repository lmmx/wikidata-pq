"""Offline-only transport for bench/full. The ordinary stand-in retains the file semantics."""
import fcntl
import hashlib
import json
from pathlib import Path
import os
import time

from bench_full_standin import LocalHub, _set, _table
from pathlab.profile_link import delay_ns


def clock_profile():
    if path := os.environ.get("PATHLAB_PROFILE"):
        return json.loads(Path(path).read_text())
    return None


def check_inventory(recorded, checked):
    """A staged file that vanished must not disappear from the next ledger."""
    if recorded != {path: digest for path, (_, digest) in checked.items()}:
        raise RuntimeError("verified checkpoint differs from merged inventory")


class Checkpoints(LocalHub):
    def _place(self, src, dst):
        # An interrupted placement retried with the same inode would leave
        # a .part link behind (rename over another link to itself is a no-op).
        if dst.exists() and src.samefile(dst):
            dst.with_name(dst.name + ".part").unlink(missing_ok=True)
            return
        super()._place(src, dst)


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
        self.profile = clock_profile()
        self.store = os.environ["PATHLAB_STORE"]
        self.retire = os.environ.get("PATHLAB_RETIRE") == "1"
        if self.retire and self.store != "disk":
            raise ValueError("early retirement needs private disk groups")
        # Both sets share one mode. Never resume a different store or make
        # earlier checkpoints eligible for removal by changing an option.
        mode = self.logs / "checkpoint-mode.json"
        requested = dict(store=self.store, retire=self.retire)
        with (self.logs / "mode.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if mode.exists():
                if json.loads(mode.read_text()) != requested:
                    raise RuntimeError("checkpoint mode changed")
            else:
                if (self.logs / "groups").exists() or (self.logs / "uploads.jsonl").exists():
                    raise RuntimeError("unmarked work tree")
                tmp = mode.with_suffix(".part")
                tmp.write_text(json.dumps(requested))
                tmp.replace(mode)
        self.checkpoints = Checkpoints(self.logs / "groups") if self.store in ("disk", "spill", "lean") else None

    def private(self, repo_id):
        if self.store == "lean":
            return _set(repo_id) == "main"
        spill = self.store == "spill" and (_set(repo_id), _table(repo_id)) == ("scholar", "claims")
        return self.checkpoints is not None and not spill

    def charge(self, direction, repo, kind, size):
        if not size:
            return
        rate = self.up if direction == "up" else (75 if self.up else 0)
        epoch = time.time()
        arrived = time.monotonic_ns()
        # Separate open file descriptions, even within a process. No accumulating
        # idle credit. Reserve intervals under the lock, sleep outside it.
        with (self.logs / direction).open("a+") as clock:
            fcntl.flock(clock, fcntl.LOCK_EX)
            clock.seek(0)
            start = max(time.monotonic_ns(), int(clock.read() or 0))
            end = start + delay_ns(self.profile, kind, repo, size, rate)
            clock.truncate(0)
            clock.write(str(end))
        remaining = end - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
        self._log("link", dict(repo=repo, kind=kind, direction=direction, bytes=size,
                               epoch=epoch, arrived=arrived, start=start, end=end, ack=time.monotonic_ns()))

    def _upload(self, repo_id, kind, nbytes, files, **extra):
        self.charge("up", repo_id, kind, nbytes)
        super()._upload(repo_id, kind, nbytes, files, **extra)

    def _download(self, repo_id, kind, nbytes, files):
        self.charge("down", repo_id, kind, nbytes)
        super()._download(repo_id, kind, nbytes, files)

    def upload_folder(self, repo_id, *args, **kwargs):
        # Only push.core._push_table uses upload_folder.
        if self.private(repo_id):
            return self.checkpoints.upload_folder(repo_id, *args, **kwargs)
        return super().upload_folder(repo_id, *args, **kwargs)

    def get_paths_info(self, repo_id, *args, **kwargs):
        if self.private(repo_id):  # push.core.verify_group
            return self.checkpoints.get_paths_info(repo_id, *args, **kwargs)
        return super().get_paths_info(repo_id, *args, **kwargs)

    def snapshot_download(self, repo_id, **kw):
        if self.private(repo_id) and kw.get("allow_patterns") == "*/chunks-*.parquet":
            from wikidata.compact import kept_files
            from wikidata.config import STATE_DIR, Table

            expected = kept_files(Table(_table(repo_id)), STATE_DIR)
            out = self.checkpoints.snapshot_download(repo_id, **kw)
            if expected is None:
                raise RuntimeError("missing verified group ledger")
            # Hash once, immediately before rewrite, including after restart.
            self._log("restored", dict(repo=repo_id, files=len(expected),
                                       bytes=sum(pair[0] for pair in expected.values())))
            return out
        return super().snapshot_download(repo_id, **kw)


def configure(main):
    """Use the production switches per set and recheck restored bytes on restart."""
    if os.environ.get("PATHLAB_BUCKETS") == "1":
        from wikidata import sort_by_id

        # Change only the offline sort planner, equally in both arms.
        sort_by_id.SORT_IN_MEMORY_BYTES = 256 << 20
        sort_by_id.SORT_BUCKET_BYTES = 128 << 20
        sort_by_id.COMPACT_FILE_BYTES = 12 << 20
        main.HfApi()._log("planner", dict(scholar=main.SCHOLAR, threshold=sort_by_id.SORT_IN_MEMORY_BYTES,
                                        bucket=sort_by_id.SORT_BUCKET_BYTES, part=sort_by_id.COMPACT_FILE_BYTES))
    if profile := clock_profile():
        from wikidata import cross_run, sort_by_id
        from wikidata.config import HF_USER, REPO_TARGET

        # Only the pending-byte gauge uses this function. Preserve all real
        # manifest sizes and the normal checks against the files being sent.
        def outstanding(table):
            repo = REPO_TARGET.format(hf_user=HF_USER, tbl=table)
            size = profile["published"][repo]["release"]
            main.HfApi()._log("gauge", dict(repo=repo, pending=size, t=time.time()))
            return size

        sort_by_id._written_bytes = outstanding
        original = cross_run.Committer.wait_for_other

        def measured(self, table):
            before = cross_run.other_pending(self.other)
            started = time.time()
            original(self, table)
            main.HfApi()._log("gate", dict(scholar=main.SCHOLAR, table=table, before=before,
                                          limit=self.other_limit, t0=started, t1=time.time()))

        cross_run.Committer.wait_for_other = measured
    if os.environ.get("PATHLAB_ORDER") == "asymmetric":
        main.FINALISE_CLAIMS_LAST = not main.SCHOLAR
    lean = os.environ["PATHLAB_STORE"] == "lean" and not main.SCHOLAR
    if lean:
        from pathlab.lean import reclaim_after_finalise
        reclaim_after_finalise(main)
    if os.environ.get("PATHLAB_RETIRE") == "1":
        from pathlab.lean import reclaim_at_sort
        reclaim_at_sort(main)
    if lean or os.environ["PATHLAB_STORE"] in ("disk", "spill"):
        from wikidata import compact
        from wikidata.config import STATE_DIR, Table

        from wikidata.push import core

        verify = core.verify_group

        def verified(group, target_repos, staging_dir, api):
            result = verify(group, target_repos, staging_dir, api)
            for table in Table:
                check_inventory(core._read_staged(table, group, staging_dir), result[table])
            return result

        core.verify_group = verified
        rewrite = compact.rewrite_table

        def checked(table, last_chunk):
            # Also reached if interrupted after the 'downloaded' ledger row.
            if table != Table.CLAIMS_LABELS:
                check_files(compact._src_dir(table), compact.kept_files(table, STATE_DIR))
            return rewrite(table, last_chunk)

        compact.rewrite_table = checked
