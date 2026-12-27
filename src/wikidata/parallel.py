"""Run independent jobs of finalise (compaction, sort, claims_labels) in worker processes.

Each job is mostly single-threaded, so FINALISE_WORKERS run at once, each in a spawned
process (spawned, not forked, as the parent may have threads). A job's function must be
picklable (module-level) and is imported from disk by the worker, so the code must not
change while a run is going. The parent records each result as it finishes, so ledgers
are only ever written by one process.

Light jobs (`tasks_per_child=None`) share one pool per worker count for the whole run, so
a worker imports Polars, pyarrow and this package once, not once per table and stage.

Heavy jobs (`tasks_per_child=1`) use a persistent spawn+Pipe worker pool scoped to the
`in_parallel` call: each worker stays warm across jobs (avoiding repeated interpreter
startup, imports, and cold OS page faults on every key or bucket) and is recycled ONLY
when its post-job `VmRSS` exceeds a safe ceiling (`recycle_bytes`). All workers exit cleanly
when the call ends, returning memory to the OS between stages.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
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
_RECYCLE_BYTES = 2 * 1024**3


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


def _serve_heavy(conn: Connection, fn: Callable[..., Any]) -> None:
    while (msg := conn.recv()) is not None:
        args = msg
        try:
            res = fn(*args)
        except BaseException as exc:
            tb = traceback.format_exc()
            try:
                conn.send(("err", exc, tb))
            except Exception:
                conn.send(("err", RuntimeError(f"{type(exc).__name__}: {exc}"), tb))
            return
        conn.send(("ok", res, None))


@dataclass
class _HeavyWorker:
    process: BaseProcess
    conn: Connection
    job: Any = None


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
    at least one at a time. A worker waiting for a job holds the memory its last left it
    (up to `recycle`), which the budget does not count, so one is kept only while its next
    job can start at once: when the budget holds the next job back, the idle are retired.
    A failure stops the jobs not started and is raised once those running finish."""
    ctx = multiprocessing.get_context("spawn")
    budget = memory_budget() if memory is not None else None
    recycle = _RECYCLE_BYTES if budget is None else min(_RECYCLE_BYTES, max(512 * 1024**2, budget // (2 * workers)))
    pending = deque(jobs)
    idle: list[_HeavyWorker] = []
    running: list[_HeavyWorker] = []
    used = 0
    fewest = workers

    def spawn() -> _HeavyWorker:
        conn, child = ctx.Pipe()
        p = ctx.Process(target=_serve_heavy, args=(child, fn), name="finalise_heavy")
        prev = {k: os.environ.get(k) for k in worker_env or {}}
        os.environ.update(worker_env or {})  # (a spawned process takes the environment as it starts)
        try:
            p.start()
        finally:
            for k, old in prev.items():
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old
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

    def held(job) -> bool:
        return budget is not None and bool(running) and used + memory[job] > budget

    try:
        while pending or running:
            while pending and len(running) < workers and not held(pending[0]):
                j = pending.popleft()
                w = idle.pop() if idle else spawn()
                w.job = j
                running.append(w)
                w.conn.send(jobs[j])
                if memory is not None:
                    used += memory[j]
            if pending and len(running) < workers:  # (the budget holds the next back)
                while idle:
                    retire(idle.pop())
                if len(running) < fewest:
                    fewest = len(running)
                    print(f"{desc}: {len(running)} at once, not {workers}: the next needs about"
                          f" {memory[pending[0]] / 1e9:.1f} GB, with {used / 1e9:.1f} GB of"
                          f" {budget / 1e9:.1f} GB taken", flush=True)
            ready = conn_wait([x for w in running for x in (w.conn, w.process.sentinel)])
            for w in [w for w in running if w.conn in ready or w.process.sentinel in ready]:
                try:
                    status, payload, tb = w.conn.recv()
                except (EOFError, OSError):  # (killed, by the kernel for memory say)
                    w.process.join()
                    raise RuntimeError(f"{desc}: the worker of {w.job} ended without its result"
                                       f" (exit code {w.process.exitcode})") from None
                if status != "ok":
                    print(tb, file=sys.stderr, flush=True)
                    raise payload
                running.remove(w)
                j, w.job = w.job, None
                if memory is not None:
                    used -= memory[j]
                if len(pending) > len(idle) and _proc_rss_bytes(w.process.pid) <= recycle:
                    idle.append(w)
                else:
                    retire(w)
                yield j, payload
                bar.update()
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
    call's own, each kept for another job only while its memory is under _RECYCLE_BYTES, so
    a large job's goes back to the OS, and all ended with the call.

    `memory` (heavy jobs only): each job's estimated peak bytes, for the budget
    (_run_heavy), so a machine short of memory runs fewer at once rather than swapping or
    being killed. Which jobs run, their results and the ledgers are the same either way.
    `worker_env` (heavy jobs only): environment variables their workers start with."""
    assert tasks_per_child in (None, 1), "the pool hangs replacing workers after more jobs"
    total = len(jobs) if total is None else total
    if not jobs:
        return
    if tasks_per_child is not None:  # heavy jobs: RSS-gated persistent spawn+Pipe pool
        n = min(workers or FINALISE_WORKERS, len(jobs))
        with tqdm(total=total, initial=total - len(jobs), desc=desc, unit=unit) as bar:
            yield from _run_heavy(fn, jobs, n, memory, desc, bar, worker_env=worker_env)
        return
    assert memory is None and worker_env is None, "a memory budget and an environment are for heavy jobs"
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
