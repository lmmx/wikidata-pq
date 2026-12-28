"""split-dump following download-dump, against a stand-in for dumps.wikimedia.org (a local
server with Range requests and kept-alive connections, each throttled, as Wikimedia's are):
the split run alongside the download, started before it, and with the download killed
partway and run again, each giving the same chunk files and manifests as a split of the
downloaded dump; and a download failing its md5 check stops the split, its chunks deleted,
also when it fails before the split has looked for it, and a split killed as it fails keeps
none of its chunks when run again.
The download runs over 3 connections (its default, in pieces of PIECE bytes), and over one
in the case "one connection"; the server counts the connections open at once, which must
reach 3 in the first and never pass it, and a 4th connection asked for is refused.

    .venv/bin/python scripts/test_split_follow.py dump-slice.json.bz2 [bytes per second]

(bench/dumpslice.py makes a slice; at the default 5 MB/s its 77 MB take about 15 s.) A
`.json.gz` slice is split as the gz dump (WIKIDATA_DUMP_FORMAT=gz).
"""

import bz2
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl

RELEASE = "20261012"
FORMAT = "gz" if sys.argv[1:] and sys.argv[1].endswith(".gz") else "bz2"
NAME = f"wikidata-{RELEASE}-all.json.{FORMAT}"


# The download's pieces here (its PIECE is 32 MiB), so a slice is many of them
PIECE = 1 << 20
# Connections open at once to the dump's servers: now, and the most since the last reset
OPEN = {"now": 0, "peak": 0}
OPEN_LOCK = threading.Lock()


def serve(data: bytes, md5: str, rate: float) -> str:
    """A server for the release's dump and md5sums, sending each connection at most `rate`
    bytes per second; returns its base URL"""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # connections kept alive between requests

        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            with OPEN_LOCK:
                OPEN["now"] += 1
                OPEN["peak"] = max(OPEN["peak"], OPEN["now"])

        def finish(self):
            with OPEN_LOCK:
                OPEN["now"] -= 1
            super().finish()

        def body(self) -> tuple[bytes | None, bool]:
            if self.path == f"/{RELEASE}/wikidata-{RELEASE}-md5sums.txt":
                return f"{md5}  {NAME}\n".encode(), False
            return (data, True) if self.path == f"/{RELEASE}/{NAME}" else (None, False)

        def do_HEAD(self):
            body, _ = self.body()
            if body is None:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            body, ranged = self.body()
            if body is None:
                return self.send_error(404)
            start, end = 0, len(body)
            if ranged and (r := self.headers.get("Range")):
                first, last = r.split("=")[1].split("-")
                start, end = int(first), min(int(last) + 1, len(body)) if last else len(body)
            self.send_response(206 if ranged else 200)
            self.send_header("Content-Length", str(end - start))
            if ranged:
                self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")
            self.end_headers()
            step = 1 << 18
            try:
                for i in range(start, end, step):
                    self.wfile.write(body[i : min(i + step, end)])
                    if ranged:
                        time.sleep(min(step, end - i) / rate)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True  # a download killed partway

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


# A split held at its first look for the download, until the download has failed
WAITING = """
import pathlib, time
from wikidata import dump
sleep = time.sleep
def held(s):
    pathlib.Path("waiting").touch()
    while not pathlib.Path("failed").exists():
        sleep(0.05)
    sleep(s)
dump.time.sleep = held
dump.split()
"""


# A set's run following the split, ended (7) as it comes to read the set's manifest
FOLLOWING = """
import os, sys
os.environ.update(WIKIDATA_FOLLOW_SPLIT="1", WIKIDATA_SCHOLAR="{scholar}")
from wikidata import dump, main
dump.SetManifest = lambda: sys.exit(7)
main.run()
"""


def finish(p: subprocess.Popen, timeout: float = 60) -> int | None:
    """Its exit code, or None (and killed) if it is still going after `timeout` seconds."""
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        return None


def step(work: Path, name: str, base: str, connections: int | None = None, code: str = "") -> subprocess.Popen:
    code = code or {
        "download": f"from wikidata import dump; dump.DUMPS_URL = {base!r}; dump.PIECE = {PIECE};"
                    f" dump.download({base!r})",
        "split": "from wikidata import dump; dump.FOLLOW_RETRY = 5; dump.split()",
    }[name]
    env = {**os.environ, "WIKIDATA_RELEASE": RELEASE, "WIKIDATA_DUMP_FORMAT": FORMAT, "NO_PROXY": "127.0.0.1",
           "no_proxy": "127.0.0.1"}
    if connections:
        env["WIKIDATA_DUMP_CONNECTIONS"] = str(connections)
    err = open(work / f"{name}.err", "a")
    return subprocess.Popen([sys.executable, "-c", code], cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=err)


def state(work: Path) -> dict:
    """Each set's chunk files (as frames) and manifest (its files' bytes and sha256s aside)"""
    out = {}
    for s in (RELEASE, f"{RELEASE}-scholar"):
        data = work / "releases" / s / "data"
        manifest = [json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()]
        out[s] = (
            {p.name: pl.read_parquet(p) for p in sorted(data.glob("chunk_*.parquet"))},
            [{k: v for k, v in e.items() if k not in ("bytes", "sha256")} for e in manifest],
        )
    return out


def same(a: dict, b: dict) -> bool:
    return all(
        a[s][1] == b[s][1] and a[s][0].keys() == b[s][0].keys() and all(a[s][0][n].equals(b[s][0][n]) for n in a[s][0])
        for s in a
    )


def main(slice_path: Path, rate: float) -> int:
    data = slice_path.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    good, wrong = serve(data, md5, rate), serve(data, "0" * 32, rate * 4)
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference"
        (ref / "releases" / RELEASE / "dump").mkdir(parents=True)
        os.link(slice_path, ref / "releases" / RELEASE / "dump" / NAME)
        assert step(ref, "split", good).wait() == 0, (ref / "split.err").read_text()
        want = state(ref)
        for case in ("sequential", "together", "split first", "download killed", "one connection"):
            work = Path(tmp) / case.replace(" ", "-")
            work.mkdir()
            connections = 1 if case == "one connection" else 3
            with OPEN_LOCK:
                OPEN["peak"] = 0
            t = time.perf_counter()
            if case == "sequential":
                download = step(work, "download", good)
                assert download.wait() == 0, (work / "download.err").read_text()[-2000:]
                took = time.perf_counter() - t
                split = step(work, "split", good)
            else:
                split = step(work, "split", good)
                time.sleep(3 if case == "split first" else 0)
                download = step(work, "download", good, connections)
                if case == "download killed":
                    time.sleep(rate and len(data) / rate / connections / 2)
                    download.send_signal(signal.SIGKILL)
                    download.wait()
                    part = work / "releases" / RELEASE / "dump" / f"{NAME}.part"
                    killed_at = part.stat().st_size if part.exists() else 0
                    download = step(work, "download", good)
                assert download.wait() == 0, (work / "download.err").read_text()[-2000:]
                took = time.perf_counter() - t
            assert split.wait() == 0, (work / "split.err").read_text()[-2000:]
            ok = same(want, state(work))
            peak = OPEN["peak"]
            # the dump's own connections, plus at most one at a time for its md5sums and HEAD
            ok_open = peak <= 3 and (peak >= connections)
            failed += not (ok and ok_open)
            killed = f", killed at {killed_at:,} of {len(data):,} bytes" if case == "download killed" else ""
            print(f"{case}: {time.perf_counter() - t:.1f}s (download {took:.1f}s{killed}),"
                  f" {'the same chunks' if ok else 'DIFFERENT chunks'},"
                  f" at most {peak} connection(s) open{'' if ok_open else ' FAILED'}", flush=True)
        work = Path(tmp) / "md5-failed"
        work.mkdir()
        split, download = step(work, "split", wrong), step(work, "download", wrong)
        download_code, split_code = download.wait(), finish(split)
        data_dir = work / "releases" / RELEASE / "data"
        left = (data_dir / "manifest.jsonl").exists() or any(data_dir.glob("routed/chunk_*"))
        ok = download_code != 0 and split_code != 0 and not left
        failed += not ok
        print(f"md5 failed: download exit {download_code}, split exit {split_code}, chunks {'left' if left else 'deleted'}"
              f"{'' if ok else ' FAILED'}")
        # The download failing before the split first looks for it: the split stops, whether it
        # was waiting already or starts later (its wait bounded: a hang fails the test)
        fast = serve(data, "0" * 32, 1e12)
        for case in ("failed while the split waits", "failed before the split starts"):
            work = Path(tmp) / case.replace(" ", "-")
            work.mkdir()
            if waits := "waits" in case:
                split = step(work, "split", fast, code=WAITING)
                while not (work / "waiting").exists():
                    time.sleep(0.05)
            download_code = step(work, "download", fast).wait()
            if waits:
                (work / "failed").touch()
            else:
                split = step(work, "split", fast)
            split_code = finish(split)
            err = (work / "split.err").read_text()
            ok = download_code != 0 and split_code not in (0, None) and "md5 check" in err
            failed += not ok
            print(f"{case}: download exit {download_code}, split {'HUNG' if split_code is None else f'exit {split_code}'}"
                  f"{'' if ok else ' FAILED'}", flush=True)
        # The split killed as the download fails (as `just download-split` kills it), its chunks
        # cut from other bytes than the dump's: none is kept once the dump is downloaded again
        work = Path(tmp) / "split-killed"
        work.mkdir()
        codec = gzip if FORMAT == "gz" else bz2
        lines = codec.decompress(data).splitlines(keepends=True)
        other = codec.compress(b"".join([lines[0], *lines[1:-1][::-1], lines[-1]]), 1)
        bad = serve(other, "0" * 32, min(rate, 1e6))  # (slow enough to cut chunks from it first)
        split, download = step(work, "split", bad), step(work, "download", bad)
        manifest = work / "releases" / RELEASE / "data" / "manifest.split.jsonl"
        while download.poll() is None and not (manifest.exists() and manifest.stat().st_size):
            time.sleep(0.05)
        split.kill()
        split.wait()
        cut = len(manifest.read_text().splitlines()) if manifest.exists() else 0
        download_code = download.wait()
        split, download = step(work, "split", good), step(work, "download", good)
        codes = download.wait(), finish(split)
        ok = cut > 0 and download_code != 0 and codes == (0, 0) and same(want, state(work))
        failed += not ok
        print(f"split killed as its download fails: {cut} chunks cut from it; downloaded again, exits {codes},"
              f" {'the same chunks' if ok else 'FAILED'}", flush=True)
        # The same once a set's run has taken a chunk: refused each time, nothing deleted
        work = Path(tmp) / "chunk-taken"
        rel = work / "releases" / RELEASE
        (rel / "dump").mkdir(parents=True)
        (rel / "state").mkdir()
        (rel / "data").mkdir()
        (rel / "dump" / "download.failed").touch()
        (rel / "state" / "chunk_0.jsonl").write_text('{"step":1}\n')
        (rel / "data" / "chunk_1.parquet").touch()
        codes = finish(step(work, "split", good)), finish(step(work, "split", good))
        ok = (None not in codes and 0 not in codes and (rel / "data" / "chunk_1.parquet").exists()
              and "already taken 1 chunk(s)" in (work / "split.err").read_text())
        failed += not ok
        print(f"a chunk of the failed download taken by a run: split exits {codes}{'' if ok else ' FAILED'}", flush=True)
        # A set's run started with the split waits for the mark to go before it reads the manifest,
        # and a set routed already does not; the chunks a run had only noted are forgotten
        for s in (RELEASE, f"{RELEASE}-scholar"):
            work = Path(tmp) / f"run-waits-{s}"
            state_dir, mark = work / "releases" / s / "state", work / "releases" / RELEASE / "dump" / "download.failed"
            for d in (state_dir, mark.parent, work / "releases" / s / "data"):
                d.mkdir(parents=True, exist_ok=True)
            mark.touch()
            (state_dir / "chunk_0.jsonl").write_text('{"step":0}\n')
            run = step(work, "run", good, code=FOLLOWING.format(scholar="1" if s != RELEASE else ""))
            try:
                waited = run.wait(8) is None
            except subprocess.TimeoutExpired:
                waited = True
            split = step(work, "split", good)
            code = finish(run)
            split.wait(30)  # (no download begins: it stops, its chunks and the mark deleted)
            (work / "releases" / s / "data" / "route.done").touch()
            mark.touch()
            routed = finish(step(work, "run", good, code=FOLLOWING.format(scholar="1" if s != RELEASE else "")), 20)
            ok = waited and code == 7 and routed == 7 and not (state_dir / "chunk_0.jsonl").exists()
            failed += not ok
            print(f"a run of {s} started with the split: {'waited for it' if waited else 'did not wait'}, then exit {code},"
                  f" routed {routed}{'' if ok else ' FAILED'}", flush=True)
        work = Path(tmp) / "four-connections"
        work.mkdir()
        code = step(work, "download", good, 4).wait()
        ok = code != 0 and "1 to 3" in (work / "download.err").read_text()
        failed += not ok
        print(f"four connections: download exit {code}{'' if ok else ' FAILED'}")
    print("FAILED" if failed else "all passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve(), float(sys.argv[2]) if len(sys.argv) > 2 else 5e6))
