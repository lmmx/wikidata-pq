"""split_run.py SRC WORK: dump.split() (split-dump, which routes at its end) as the CLI runs it, in
WORK (releases/$WIKIDATA_RELEASE/dump/ holding the slice), with WIKIDATA_BZ2_DECODER from the
environment. _dump_lines is wrapped (harness only) to time the first and last record.
Prints JSON timings to stdout's last line."""
import json, resource, sys, time
t0 = time.perf_counter()
src, work = sys.argv[1], sys.argv[2]
import os
os.chdir(work)
sys.path.insert(0, src)
from wikidata import dump
if os.environ.get('HARNESS_MAX_PENDING_BYTES'):
    dump.MAX_PENDING_BYTES = int(os.environ['HARNESS_MAX_PENDING_BYTES'])  # (harness only: a release's backpressure)
t_import = time.perf_counter()
marks = {}
inner = dump._dump_lines
def timed(path, fed):
    marks["lines_start"] = time.perf_counter()
    n = 0
    for line in inner(path, fed):
        if not n:
            marks["first_record"] = time.perf_counter()
        n += 1
        yield line
    marks["last_record"] = time.perf_counter()
    marks["records"] = n
dump._dump_lines = timed
t_split = time.perf_counter()
dump.split()
t_end = time.perf_counter()
r = resource.getrusage(resource.RUSAGE_SELF)
out = {"import": t_import - t0, "ttfr": marks["first_record"] - t_split,
       "ttfr_from_lines": marks["first_record"] - marks["lines_start"],
       "decode_end": marks["last_record"] - t_split, "split_wall": t_end - t_split, "wall": t_end - t0,
       "records": marks["records"], "cpu": r.ru_utime + r.ru_stime, "maxrss_mb": r.ru_maxrss // 1024}
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}))
