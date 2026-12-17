"""decode.py ARM PATH BUFSIZE [THREADS]: the slice decoded by Bz2Decoder as dump._in_process_lines
drives it (ARM native: the 8 MiB feeder thread; native-mem: the decoder reads PATH itself),
read with readinto into BUFSIZE bytes (odd sizes straddle every block boundary differently).
Prints JSON: sha256, bytes, ttfb (s to the first decoded byte), wall, cpu, error (if any)."""
import hashlib, json, os, resource, sys, threading, time
t0 = time.perf_counter()
from wikidata_reshape import Bz2Decoder
arm, path, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4
if arm == "native-mem":
    d = Bz2Decoder(threads, backend="native-mem", path=path)
    feeder = None
else:
    d = Bz2Decoder(threads, backend="native")
    def feed():
        try:
            with open(path, "rb") as f, d:
                while b := f.read(8 << 20):
                    d.write(b)
        except BrokenPipeError:
            pass
    feeder = threading.Thread(target=feed, daemon=True); feeder.start()
buf = memoryview(bytearray(size))
h, n, ttfb, err = hashlib.sha256(), 0, None, None
try:
    while k := d.readinto(buf):
        if ttfb is None:
            ttfb = time.perf_counter() - t0
        h.update(buf[:k]); n += k
except RuntimeError as e:
    err = str(e)
wall = time.perf_counter() - t0
d.cancel()
if feeder: feeder.join()
d.join()
r = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps({"arm": arm, "buf": size, "sha256": h.hexdigest(), "bytes": n, "ttfb": round(ttfb or -1, 4),
                  "wall": round(wall, 3), "cpu": round(r.ru_utime + r.ru_stime, 2), "maxrss_mb": r.ru_maxrss // 1024,
                  "error": err, "threads": d.threads, "kernels": d.kernels}))
