"""Run independent jobs of finalise (compaction, sort, claims_labels) in worker processes.

Each job is mostly single-threaded, so FINALISE_WORKERS run at once, each in a spawned
process (spawned, not forked, as the parent may have threads). A job's function must be
picklable (module-level) and is imported from disk by the worker, so the code must not
change while a run is going. The parent records each result as it finishes, so ledgers
are only ever written by one process.

Light jobs (`tasks_per_child=None`) share one pool per worker count for the whole run, so
a worker imports Polars, pyarrow and this package once, not once per table and stage.

Heavy jobs (`tasks_per_child=1`) run in workers of the call's own (_run_heavy), each kept for
another job, its imports made, while its last left it little memory and there is another to
start; all are ended with the call, and their memory goes back to the OS. They are not an
executor's: ProcessPoolExecutor replaces a worker after a number of jobs, not by its memory,
and with more than one job a worker it hung (labels compaction, Python 3.14.2, 2026-10-05).
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import pickle
import sys
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ALL_COMPLETED, ProcessPoolExecutor, as_completed, wait
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as conn_wait
from multiprocessing.process import BaseProcess
from typing import Any

from tqdm import tqdm

from .config import FINALISE_MEMORY_BYTES, FINALISE_WORKERS

# The light jobs' pools, by worker count, kept for the run
_shared: dict[int, ProcessPoolExecutor] = {}

# The most memory a heavy worker keeps to be given another job; above it, it is replaced
_RECYCLE_BYTES = 1024**3
# A new worker's own memory, its imports made: in every job's estimate already
# (sort_by_id._BUCKET_FLOOR_BYTES, claims_labels._LANGUAGE_FLOOR_BYTES)
_FRESH_BYTES = 300 * 1024**2


@atexit.register
def shutdown_shared() -> None:
    """Shut the shared pools down, their workers exiting (and their CPU time counted
    as the caller's children's)."""
    for pool in _shared.values():
        pool.shutdown(cancel_futures=True)
    _shared.clear()


def memory_budget() -> int | None:
    """The bytes finalise's heavy jobs may take at once: FINALISE_MEMORY_BYTES if set,
    else the memory available now (Linux's MemAvailable, which counts reclaimable page
    cache as available), else None (no budget: the worker count alone limits them)."""
    if FINALISE_MEMORY_BYTES:
        return FINALISE_MEMORY_BYTES
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _proc_rss_bytes(pid: int | None) -> int:
    if not pid:
        return 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _portable(exc: BaseException) -> BaseException:
    """The exception, or its words if it does not survive being sent to another process."""
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:
        return RuntimeError(f"{type(exc).__name__}: {exc}")


_LIBC: Any = False


def _reclaim_worker_memory() -> None:
    """Release Python cycles, PyArrow pool pages, and glibc free heap back to
    the OS so the parent's post-job RSS check sees true idle footprint."""
    import ctypes
    import gc

    global _LIBC
    gc.collect()
    pa_mod = sys.modules.get("pyarrow")
    if pa_mod is not None:
        try:
            pa_mod.default_memory_pool().release_unused()
        except Exception:
            pass
    if _LIBC is False:
        try:
            _LIBC = ctypes.CDLL("libc.so.6")
        except Exception:
            _LIBC = None
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def _serve_heavy(conn: Connection, fn: Callable[..., Any]) -> None:
    """A heavy worker: each job received run and its result sent, until None or a failure."""
    while (args := conn.recv()) is not None:
        try:
            result = pickle.dumps(("ok", fn(*args), None))
        except BaseException as exc:
            conn.send(("err", _portable(exc), traceback.format_exc()))
            return
        _reclaim_worker_memory()
        conn.send_bytes(result)
        del result


@dataclass
class _HeavyWorker:
    process: BaseProcess
    conn: Connection
    job: Any = None
    left: int = 0  # the memory its last job left it, beyond a new worker's
    charged: int = 0  # what its job takes of the budget


def _run_heavy(
    fn: Callable[..., Any],
    jobs: dict[Any, tuple],
    workers: int,
    memory: dict[Any, int] | None,
    desc: str,
    bar,
    worker_env: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
    """in_parallel's heavy jobs, each yielded as it finishes. With `memory`, started in
    order while those running and the next fit the budget (memory_budget, read once here),
    at least one at a time. A worker given another job may still hold what its last left it,
    so that is counted with the job, and if the two do not fit, a new worker takes the job.
    A worker waiting for a job is not counted, so none waits while the budget holds the next
    job back. A failure stops the jobs not started and is raised once those running finish."""
    ctx = multiprocessing.get_context("spawn")
    budget = memory_budget() if memory is not None else None
    pending = deque(jobs)
    idle: list[_HeavyWorker] = []
    running: list[_HeavyWorker] = []
    fewest = workers

    def spawn() -> _HeavyWorker:
        conn, child = ctx.Pipe()
        p = ctx.Process(target=_serve_heavy, args=(child, fn), name="finalise_heavy")
        if worker_env:
            prev = {k: os.environ.get(k) for k in worker_env}
            try:
                os.environ.update(worker_env)
                p.start()
            finally:
                for k, v in prev.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        else:
            p.start()
        child.close()
        return _HeavyWorker(p, conn)

    def retire(w: _HeavyWorker) -> None:
        """End a worker once any job it has is done. Its result is read and dropped: left
        unread, one larger than the pipe holds would keep the worker, and this, waiting."""
        try:
            w.conn.send(None)
            while True:
                w.conn.recv_bytes()
        except (EOFError, OSError):
            pass
        w.process.join()
        w.conn.close()

    def used() -> int:
        return sum(w.charged for w in running)

    def fits(job, left: int = 0) -> bool:
        return budget is None or used() + memory[job] + left <= budget

    def start() -> None:
        """Start the jobs there is room for."""
        nonlocal fewest
        while pending and len(running) < workers and (not running or fits(pending[0])):
            j = pending[0]
            w = None
            while idle and w is None:
                w = idle.pop()
                # (one ended while it waited, killed for memory say, is not given a job)
                if not w.process.is_alive() or not fits(j, w.left):
                    retire(w)
                    w = None
            w = w or spawn()
            pending.popleft()
            w.job, w.charged = j, memory[j] + w.left if memory is not None else 0
            running.append(w)
            try:
                w.conn.send(jobs[j])
            except OSError:  # (killed since: its end is seen below, with its job)
                pass
        if pending and len(running) < workers:  # (the budget holds the next back)
            while idle:
                retire(idle.pop())
            if len(running) < fewest:
                fewest = len(running)
                print(f"{desc}: {len(running)} at once, not {workers}: the next needs about"
                      f" {memory[pending[0]] / 1e9:.1f} GB, with {used() / 1e9:.1f} GB of"
                      f" {budget / 1e9:.1f} GB taken", flush=True)

    try:
        start()
        while running:
            ready = conn_wait([x for w in running for x in (w.conn, w.process.sentinel)])
            done, failed = [], None
            for w in [w for w in running if w.conn in ready or w.process.sentinel in ready]:
                try:
                    status, payload, tb = w.conn.recv()
                except (EOFError, OSError):  # (killed, by the kernel for memory say)
                    w.process.join()
                    failed = failed or RuntimeError(f"{desc}: the worker of {w.job} ended without its result"
                                                    f" (exit code {w.process.exitcode})")
                    continue
                if status != "ok":
                    print(tb, file=sys.stderr, flush=True)
                    failed = failed or payload
                    continue
                running.remove(w)
                done.append((w.job, payload))
                rss = _proc_rss_bytes(w.process.pid)
                w.job, w.left = None, max(rss - _FRESH_BYTES, 0)
                if len(pending) > len(idle) and 0 < rss <= _RECYCLE_BYTES:
                    idle.append(w)
                else:
                    retire(w)
            if failed is None:  # (before the caller has the results: no core waits for it)
                try:
                    start()
                except Exception as exc:  # (raised once these results are the caller's)
                    failed = exc
            for result in done:
                yield result
                bar.update()
            if failed is not None:
                raise failed
    finally:
        for w in [*idle, *running]:
            retire(w)


def in_parallel(
    fn: Callable[..., Any],
    jobs: dict[Any, tuple],
    desc: str,
    unit: str,
    total: int | None = None,
    workers: int | None = None,
    tasks_per_child: int | None = None,
    memory: dict[Any, int] | None = None,
    worker_env: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
    """Run `fn(*jobs[i])` for each i, `workers` (default FINALISE_WORKERS) at a time,
    yielding `(i, result)` as each finishes, under a progress bar of `total` (default the
    number of jobs; more when some were done before). A failure stops queued jobs and
    raises once those running finish.

    `tasks_per_child`: None runs the jobs in the run's shared pool of `workers`, its
    workers kept for every job of every call (light jobs); 1 (heavy jobs) in workers of the
    call's own, each kept for another job only while its last left it at most _RECYCLE_BYTES,
    so a large job's memory goes back to the OS, and all ended with the call.

    `memory` (heavy jobs only): each job's estimated peak bytes, for the budget
    (_run_heavy), so a machine short of memory runs fewer at once rather than swapping or
    being killed. Which jobs run, their results and the ledgers are the same either way."""
    assert tasks_per_child in (None, 1), "light jobs (None) or heavy ones (1)"
    total = len(jobs) if total is None else total
    if not jobs:
        return
    if tasks_per_child is not None:  # heavy jobs
        n = min(workers or FINALISE_WORKERS, len(jobs))
        with tqdm(total=total, initial=total - len(jobs), desc=desc, unit=unit) as bar:
            yield from _run_heavy(fn, jobs, n, memory, desc, bar, worker_env=worker_env)
        return
    assert memory is None, "a memory budget is for heavy jobs"
    ctx = multiprocessing.get_context("spawn")
    n = workers or FINALISE_WORKERS
    pool = _shared.get(n)
    if pool is None:
        pool = _shared[n] = ProcessPoolExecutor(n, mp_context=ctx)
    futures = {pool.submit(fn, *args): i for i, args in jobs.items()}
    finished = False
    with tqdm(total=total, initial=total - len(jobs), desc=desc, unit=unit) as bar:
        try:
            for fut in as_completed(futures):
                yield futures[fut], fut.result()
                bar.update()
            finished = True
        finally:
            if not finished:
                for fut in futures:
                    fut.cancel()
                wait(futures, return_when=ALL_COMPLETED)
                _shared.pop(n, None)
                pool.shutdown(cancel_futures=True)
