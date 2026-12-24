"""split_run.py SRC WORK [EXT]: one instrumented dump.split() (split-dump, which routes at its end) in
WORK, whose releases/$WIKIDATA_RELEASE/dump/ holds the dump (or its growing .part). EXT is a directory
holding the wikidata_reshape build to use (an arm's), ahead of the environment's.

Harness only: nothing in src/ changes. The split's own calls are wrapped, a call at a time, and each
wrap notes the call's wall interval (perf_counter) and its thread's CPU time (thread_time). A stage's
wall less its thread's CPU is time it waited (for the decoder, the queue, a lock, a core). Written to
WORK/account.json: the intervals, the threads' roles (native ids: driver.py samples each thread's CPU
by id, so the pools' threads are counted too), and the split's own marks. Settings, all environment:

  HARNESS_MAX_PENDING_BYTES  the split's window of lines handed to the workers and not yet written
  HARNESS_SLOTS_PER_THREAD   Bz2Decoder's slots, a decoder thread (its default: 2)
  HARNESS_WORKERS            split()'s parse workers (default: its own)
"""
import json, os, resource, sys, threading, time
from time import perf_counter as now, thread_time as cpu

src, work, ext = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
os.chdir(work)
sys.path[:0] = [p for p in (ext, src) if p]
import wikidata_reshape
from wikidata import claims_build, dump, entities_build
from wikidata.partitioning import fused

E = os.environ.get
if E("HARNESS_MAX_PENDING_BYTES"):
    dump.MAX_PENDING_BYTES = int(E("HARNESS_MAX_PENDING_BYTES"))
spans: dict[str, list] = {}
roles: dict[int, str] = {}
info: dict = {"reshape": wikidata_reshape.__file__}


def note(stage, t0, c0, *more):
    spans.setdefault(stage, []).append((t0, now(), cpu() - c0, *more))


def wrap(owner, name, stage):
    inner = getattr(owner, name)

    def timed(*a, **k):
        t0, c0 = now(), cpu()
        try:
            return inner(*a, **k)
        finally:
            note(stage, t0, c0)

    setattr(owner, name, timed)


class Decoder:
    """Bz2Decoder with its two sides timed: `write` (the feeder's: a copy, then a wait while the
    input queued is full) and `readinto` (the main thread's: a wait for the next block, then its copy)."""

    def __init__(self, threads, backend="native"):
        slots = int(E("HARNESS_SLOTS_PER_THREAD") or 2) * threads
        self.d = dump_decoder(threads, slots, backend)
        info.update(decoder_threads_asked=threads, slots_asked=slots, decoder_threads=self.d.threads,
                    kernels=self.d.kernels)
        self.threads, self.kernels = self.d.threads, self.d.kernels

    def write(self, data):
        t0, c0 = now(), cpu()
        try:
            return self.d.write(data)
        finally:
            note("feed_write", t0, c0, len(data))

    def readinto(self, buffer):
        t0, c0 = now(), cpu()
        n = self.d.readinto(buffer)
        note("read_decoded", t0, c0, n)
        return n

    def lines(self, count):  # (a chunk's lines cut from the decoded blocks: a wait, then the cut)
        t0, c0 = now(), cpu()
        got = self.d.lines(count)
        note("read_decoded", t0, c0, got.nbytes if got else 0)
        return got

    def close(self): self.d.close()
    def cancel(self): self.d.cancel()
    def join(self): self.d.join()
    def __enter__(self): return self
    def __exit__(self, *_): self.d.close(); return False


dump_decoder = wikidata_reshape.Bz2Decoder
wikidata_reshape.Bz2Decoder = Decoder

feed = dump._feed
def timed_feed(*a):
    roles[threading.get_native_id()] = "feeder"
    t0, c0 = now(), cpu()
    feed(*a)
    note("feed", t0, c0)
dump._feed = timed_feed

marks: dict = {}
def size_of(batch):
    return batch.nbytes if hasattr(batch, "nbytes") else sum(map(len, batch))

def timed(source, count, size):
    """`source` (a generator of the dump's lines, or of chunks of them), its records marked"""
    def lines(*a):
        marks["lines_start"], n, total = now(), 0, 0
        for x in source(*a):
            if not n:
                marks["first_record"] = now()
            n += count(x)
            total += size(x)
            yield x
        marks.update(last_record=now(), records=n, json_bytes=total)
    return lines

if hasattr(dump, "_dump_chunks"):
    dump._dump_chunks = timed(dump._dump_chunks, len, size_of)
else:  # (a src/ from before the split read chunks)
    dump._dump_lines = timed(dump._dump_lines, lambda line: 1, len)

write_chunk = dump.write_chunk
def timed_chunk(index, batch, *dirs):
    roles[threading.get_native_id()] = "worker"
    size = size_of(batch)
    t0, c0 = now(), cpu()
    try:
        return write_chunk(index, batch, *dirs)
    finally:
        note("chunk", t0, c0, index, size)
dump.write_chunk = timed_chunk

# The main thread's waits on the workers: `wait` blocks (timeout None) when the window is full
# (backpressure), and in the drain once the dump has ended
wait = dump.wait
def timed_wait(*a, **k):
    if k.get("timeout", 0) is not None:
        return wait(*a, **k)
    t0, c0 = now(), cpu()
    try:
        return wait(*a, **k)
    finally:
        note("drain" if "last_record" in marks else "window_full", t0, c0)
dump.wait = timed_wait

wrap(dump, "_reshape", "reshape")          # in a worker: scan the lines, build the claims
wrap(dump, "route_parts", "write")         # in a worker: lay out, encode, compress and write
wrap(claims_build, "write_built", "write_claims")
wrap(fused, "write_one_file", "write_terms")
if hasattr(fused, "write_built"):
    wrap(fused, "write_built", "write_terms")  # (the tables built in the scan)
wrap(entities_build, "write_entities", "write_entities")
wrap(dump, "chunk_census", "census")
wrap(dump._Numbering, "advance", "number")  # in the main thread: move and record the parts
wrap(dump, "route", "route")

roles[threading.get_native_id()] = "main"
start, c0 = now(), cpu()
info["epoch"] = time.time() - start  # perf_counter -> the driver's clock
dump.split(int(E("HARNESS_WORKERS") or 0) or None)
end = now()
r = resource.getrusage(resource.RUSAGE_SELF)
json.dump({**info, "start": start, "end": end, "main_cpu": cpu() - c0, "cpu": r.ru_utime + r.ru_stime,
           "utime": r.ru_utime, "stime": r.ru_stime, "maxrss_mb": r.ru_maxrss / 1024,
           "minflt": r.ru_minflt, "nivcsw": r.ru_nivcsw, "marks": marks, "roles": roles, "spans": spans},
          open("account.json", "w"))
