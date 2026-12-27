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
import sys
import traceback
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

# Default RSS recycle threshold when no memory budget is given (2 GiB)
_DEFAULT_RECYCLE_BYTES = 2 * 1024**3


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
        _reclaim_worker_memory()
        conn.send(("ok", res, None))


@dataclass
class _HeavyWorker:
    process: BaseProcess
    conn: Connection
    job: Any = None


def _run_heavy_pipe(
    fn: Callable[..., Any],
    jobs: dict[Any, tuple],
    workers: int,
    memory: dict[Any, int] | None,
    desc: str,
    bar,
    worker_env: dict[str, str] | None = None,
) -> Iterator[tuple[Any, Any]]:
    import os

    ctx = multiprocessing.get_context("spawn")
    budget = memory_budget() if memory is not None else None
    recycle_bytes = (
        max(512 * 1024**2, budget // max(2 * workers, 2))
        if budget is not None
        else _DEFAULT_RECYCLE_BYTES
    )
    pending = list(jobs)
    idle: list[_HeavyWorker] = []
    running: dict[int, _HeavyWorker] = {}  # id(conn) -> worker
    used = 0
    fewest = workers
    completed = 0

    def spawn() -> _HeavyWorker:
        conn, child = ctx.Pipe()
        p = ctx.Process(target=_serve_heavy, args=(child, fn), name="finalise_heavy")
        prev: dict[str, str | None] = {}
        if worker_env:
            for k, v in worker_env.items():
                prev[k] = os.environ.get(k)
                os.environ[k] = v
        try:
            p.start()
        finally:
            if worker_env:
                for k, old in prev.items():
                    if old is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = old
        child.close()
        return _HeavyWorker(p, conn)

    def retire(w: _HeavyWorker, force: bool = False) -> None:
        if force:
            if w.process.is_alive():
                w.process.terminate()
                w.process.join(timeout=2.0)
                if w.process.is_alive():
                    w.process.kill()
                    w.process.join()
            else:
                w.process.join()
            w.conn.close()
            return
        try:
            w.conn.send(None)
        except OSError:
            pass
        w.process.join()
        w.conn.close()

    try:
        while pending or running:
            while pending and len(running) < workers:
                nxt = pending[0]
                if memory is not None and budget is not None:
                    while idle and used + sum(_proc_rss_bytes(w.process.pid) for w in idle) + memory[nxt] > budget:
                        retire(idle.pop(0))
                    idle_rss = sum(_proc_rss_bytes(w.process.pid) for w in idle)
                    if running and used + idle_rss + memory[nxt] > budget:
                        break
                pending.pop(0)
                w = idle.pop() if idle else spawn()
                w.job = nxt
                w.conn.send(jobs[nxt])
                running[id(w.conn)] = w
                if memory is not None:
                    used += memory[nxt]
            if memory is not None and pending and len(running) < fewest:
                fewest = len(running)
                print(
                    f"{desc}: {len(running)} at once, not {workers}: the next needs about"
                    f" {memory[pending[0]] / 1e9:.1f} GB, with {used / 1e9:.1f} GB of"
                    f" {budget / 1e9:.1f} GB taken",
                    flush=True,
                )
            ready = conn_wait([x for w in running.values() for x in (w.conn, w.process.sentinel)])
            for key, w in list(running.items()):
                if w.conn not in ready and w.process.sentinel not in ready:
                    continue
                del running[key]
                j = w.job
                w.job = None
                if memory is not None:
                    used -= memory[j]
                if w.conn not in ready and not w.process.is_alive():
                    w.process.join()
                    code = w.process.exitcode
                    retire(w, force=True)
                    raise RuntimeError(f"worker for {j} exited unexpectedly (code {code})")
                try:
                    status, payload, tb = w.conn.recv()
                except (EOFError, OSError):
                    w.process.join()
                    code = w.process.exitcode
                    retire(w, force=True)
                    raise RuntimeError(f"worker for {j} exited unexpectedly (code {code})")
                if status != "ok":
                    if tb:
                        print(tb, file=sys.stderr, flush=True)
                    retire(w, force=True)
                    raise payload
                completed += 1
                if len(pending) > len(idle) and _proc_rss_bytes(w.process.pid) <= recycle_bytes:
                    idle.append(w)
                else:
                    retire(w)
                yield j, payload
                bar.update()
    except BaseException:
        for w in [*running.values(), *idle]:
            retire(w, force=True)
        running.clear()
        idle.clear()
        raise
    finally:
        for w in [*running.values(), *idle]:
            retire(w)


def _budgeted(pool, fn, jobs, memory, workers, desc, bar) -> Iterator[tuple[Any, Any]]:
    """Kept for tests checking ProcessPoolExecutor memory-budget scheduling directly."""
    from concurrent.futures import FIRST_COMPLETED

    budget = memory_budget()
    pending = list(jobs)
    running: dict[Any, Any] = {}
    used = 0
    fewest = workers
    try:
        while pending or running:
            while pending and len(running) < workers and (
                not running or budget is None or used + memory[pending[0]] <= budget
            ):
                i = pending.pop(0)
                running[pool.submit(fn, *jobs[i])] = i
                used += memory[i]
            if pending and len(running) < fewest:
                fewest = len(running)
                print(
                    f"{desc}: {len(running)} at once, not {workers}: the next needs about"
                    f" {memory[pending[0]] / 1e9:.1f} GB, with {used / 1e9:.1f} GB of"
                    f" {budget / 1e9:.1f} GB taken",
                    flush=True,
                )
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                i = running.pop(fut)
                used -= memory[i]
                yield i, fut.result()
                bar.update()
    except BaseException:
        pool.shutdown(cancel_futures=True)
        raise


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
    raises after retiring workers."""
    assert tasks_per_child in (None, 1), "the pool hangs replacing workers after more jobs"
    total = len(jobs) if total is None else total
    if not jobs:
        return
    if tasks_per_child is not None:  # heavy jobs: RSS-gated persistent spawn+Pipe pool
        n = min(workers or FINALISE_WORKERS, len(jobs))
        with tqdm(total=total, initial=total - len(jobs), desc=desc, unit=unit) as bar:
            yield from _run_heavy_pipe(fn, jobs, n, memory, desc, bar, worker_env=worker_env)
        return
    assert memory is None, "a memory budget is for heavy jobs, a worker each"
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
