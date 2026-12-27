"""An official Wikidata JSON dump (a release) as chunk files for the pipeline.

`download-dump` fetches `wikidata-{release}-all.json.bz2` from dumps.wikimedia.org (or a
mirror) into DUMP_DIR, resumably, over up to 3 connections (Wikimedia's cap per IP; see
MAX_CONNECTIONS), and checks it against the release's md5sums. With
WIKIDATA_DUMP_FORMAT=gz it fetches `wikidata-{release}-all.json.gz` instead (see DECODERS).

`split-dump` decompresses it (bz2 with reshape's own decoder, mibz2, on all cores, or with
WIKIDATA_BZ2_DECODER=lbzip2 the lbzip2 command; gz with igzip, pigz or gzip)
and cuts it into chunks of CHUNK_ENTITIES entities, each reshaped into the row the
pipeline's process step reads (`id, labels, descriptions, aliases, sitelinks, claims`, the
last five JSON strings, as in philippesaade/wikidata) and routed as it is written: its
scholarly works (see scholarly.py) to `routed/chunk_{N}.parquet` in the scholarly set's
data directory, the rest to the same in ROOT_DATA_DIR, with a line per chunk in the
split's manifest (SPLIT_MANIFEST) giving both parts. Each part's claims are written as its
claims partition file (`routed/claims/chunk_{N}.parquet`, see claims_build), before the
part, which then has no claims column; a part whose claims do not all fit claims.avsc
keeps them as JSON, for the pipeline to decode as before. Each part's entities are
written as its entities file (`routed/entities/chunk_{N}.parquet`, see entities_build)
too, and the part has no `entity` column. A chunk's manifest line is written
once all its files are in place and every chunk before it has its line, so the lines are
in chunk order, and a rerun skips the chunks already in the manifest. Each line holds the
chunk's part of the split's census of the dump's order (`shards`: how far each id came
below the largest id of its dump shard before it; see `_Census` and `split_census`),
which changes no file the split writes but its own manifest.
As the chunks before it are written, a chunk's parts are numbered in their sets: each
set's parts take the numbers 0, 1, ... in the order of the chunks they came from, so a
part is numbered, moved to its number and given its line in its set's manifest
(`manifest.jsonl` in the set's data directory) once every chunk before its own is written
(see `_Numbering`). Once every chunk is written, the split ends by routing the release
(see `route`), which then has only its marks to write. It can run alongside
download-dump (`just download-split`): it follows the download as it is written, and
ends once it is complete and checked (see `_feed`).

The reshaping (see `entity_row`) keeps every field of the dump; only these change shape:

- labels, descriptions: {lang: {language, value}} -> {lang: value}, and aliases
  {lang: [{language, value}]} -> {lang: [value]}, the `language` repeating the key (an
  entry where it does not is counted in the manifest's `mismatched_terms`)
- a snak's datavalue {value, type} -> `datavalue` (the value) and `datavalue_type`
- the entity's own fields (type, ns, title, pageid, lastrevid, modified) -> the `entity`
  column, as JSON

Everything else (snaktype, hashes, statement ids and types, qualifiers-order, references
with their hash and snaks-order, sitelink badges, item values' entity-type and numeric-id)
is kept as it is; the philippesaade copy had dropped all of it.

`route-release` numbers each set's parts from 0 and writes each set's manifest (see
`route`): the split has done so as it went, and runs it itself at its end, so it is left to
do only after an interruption (or for a split made before the split routed its chunks,
whose chunks it routes). The pipeline reads a release's chunks only once they are routed.
"""

import functools
import hashlib
import http.client
import itertools
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from pathlib import Path

import numpy as np
import orjson
import polars as pl
import pyarrow as pa
from tqdm import tqdm
from wikidata_reshape import Lines, entity_rows

from . import claims_build, entities_build, handover
from .partitioning import fused
from .config import (
    AUDIT_DIR,
    DUMP_DIR,
    DUMP_FORMAT,
    OTHER_WORK_DIR,
    OUTPUT_DIR,
    RELEASE,
    RELEASES_DIR,
    ROOT_DATA_DIR,
    SCHOLAR,
    SPLIT_WRITER_THREADS,
    set_name,
)
from .scholarly import is_scholarly

DUMPS_URL = "https://dumps.wikimedia.org/wikidatawiki/entities"
# Wikimedia refuses (403) urllib's default User-Agent; its policy asks for one naming the
# client and how to reach its maintainer
USER_AGENT = "wikidata-pq/0.1 (https://github.com/lmmx/wikidata-pq)"


def _open(url: str, *, method: str = "GET", headers: dict | None = None, timeout: int = 60):
    request = urllib.request.Request(
        url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    return urllib.request.urlopen(request, timeout=timeout)
# Entities per chunk file (the philippesaade files have 10,000 rows each)
CHUNK_ENTITIES = 10_000
# The most decompressed bytes handed to the workers and not yet written, bounding memory
# (early entities are large: about 50 kB each in 20260928's first chunk)
MAX_PENDING_BYTES = 4 * 1024**3
# The split's share of that for each of its workers, so on fewer than 8 workers it holds less:
# lines waiting past the workers' next batches take memory and save no time. A batch is about
# 130 MB on average over a dump, and 400 MB and more of large entities: each worker still gets
# one, within MAX_PENDING_BYTES (docs/journal/2026-12-22-split-account.md)
PENDING_BYTES_PER_WORKER = 512 * 1024**2
# The chunk files' zstd level, for the split's chunks and routing's parts: level 3 takes a
# quarter of level 9's CPU time at 1.1x its size (on the dump's first chunk, 498 MB of JSON:
# 1.4 s and 55 MB against 5.5 s and 50 MB; level 1: 0.9 s, 58 MB). Each chunk is written
# twice (split, route), so level 9 cost about 8 CPU s more per 500 MB of JSON: about 5
# CPU hours over a dump of ~1 TB of JSON
ZSTD_LEVEL = 3
# The main set's manifest (each set's is `manifest.jsonl` in its data directory)
MANIFEST = ROOT_DATA_DIR / "manifest.jsonl"
SPLIT_DONE = ROOT_DATA_DIR / "split.done"
# The split's own manifest, a line per chunk as it is written; ROUTE_LOG has a line per
# chunk routed after the split (one made before the split routed its chunks); ROUTE_DONE
# ends routing, in both sets
SPLIT_MANIFEST = ROOT_DATA_DIR / "manifest.split.jsonl"
ROUTE_LOG = ROOT_DATA_DIR / "route.jsonl"
ROUTE_DONE = ROOT_DATA_DIR / "route.done"
ROUTED = "routed"
# Each part's claims partition file, written by the split (claims_build), in `claims/`
# beside the part: `routed/claims/chunk_{N}.parquet` until routing moves it with its part
CLAIMS = claims_build.CLAIMS_DIR
# Each part's entities file, written by the split (entities_build), likewise in `entities/`
ENTITIES = entities_build.ENTITIES_DIR
# The tables the split writes beside each part as a file each (the term tables, with their
# indexes, are partitioning.fused's)
BUILT = (CLAIMS, ENTITIES)
# Chunks routed at once (each holds a whole chunk in memory, up to about 1 GB of JSON)
ROUTE_WORKERS = 8


# Each format's decoder commands, the first installed one used (bz2's only with
# WIKIDATA_BZ2_DECODER=lbzip2; see bz2_decoder). lbzip2 decodes bz2 on every core, and that
# is most of the split's CPU time: 160-210 CPU s per GB of bz2 on a 4-core CI runner.
# gz decodes on one core, in 5-8 CPU s per GB with igzip (ISA-L, `apt install isal`),
# 15-21 with pigz and 25-30 with gzip; the gz dump is 1.5 times the bz2's size.
DECODERS = {
    "bz2": [["lbzip2", "-dc"]],
    "gz": [["igzip", "-dc"], ["pigz", "-dc"], ["gzip", "-dc"]],
}


# The bz2 decoder, chosen by WIKIDATA_BZ2_DECODER: one decoding in this process
# (IN_PROCESS_BZ2: its name, the backend of wikidata_reshape.Bz2Decoder that decodes it), on
# WIKIDATA_BZ2_THREADS worker threads (bz2_threads: a physical core's each, at most 4), or lbzip2 (a
# subprocess: DECODERS). Every in-process decoder is fed and read as lbzip2 is
# (`_in_process_chunks`). `native`, the default, is the mibz2 crate (lmmx/mibz2:
# block-parallel as lbzip2 is, its inverse BWT walked as 12 interleaved chains, SIMD kernels
# chosen at run time; byte for byte lbzip2's output, every block's and stream's CRC checked).
# WIKIDATA_BZ2_DECODER=lbzip2 is the fallback, its output the same byte for byte (the
# bench's bz2native.py and scripts/test_split_bz2_decoder.py check both). See
# docs/journal/2026-10-27-bz2-decoder.md
IN_PROCESS_BZ2 = {"native": "native"}
BZ2_DECODERS = ("lbzip2", *IN_PROCESS_BZ2)
DEFAULT_BZ2_DECODER = "native"


def bz2_decoder() -> str:
    """The bz2 decoder WIKIDATA_BZ2_DECODER names (see BZ2_DECODERS)."""
    name = os.environ.get("WIKIDATA_BZ2_DECODER") or DEFAULT_BZ2_DECODER
    if name not in BZ2_DECODERS:
        raise SystemExit(f"WIKIDATA_BZ2_DECODER is one of {', '.join(BZ2_DECODERS)}, not {name!r}")
    return name


# The in-process decoder's threads by default: one a physical core, at most 4. Every logical
# CPU (the default before) oversubscribes the cores the split's parse workers and writer
# pools share with it: on the 10-core i9, 4 threads gave a 24% shorter split and a 7%
# shorter release-shaped run than 20, on 31% less CPU; on 2-core SMT runners, 2 threads a
# 4% shorter split than 4 (lmmx/mibz2#65, docs/journal/2026-10-28-bz2-threads.md)
BZ2_THREADS_CAP = 4


def physical_cores() -> int:
    """The physical cores this process may run on (each allowed CPU's package and core id),
    or its logical CPUs where the affinity mask or sysfs's topology is missing."""
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError:  # (not Linux)
        return os.cpu_count() or 1
    cores = set()
    for c in cpus:
        t = Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            cores.add(((t / "physical_package_id").read_text(), (t / "core_id").read_text()))
        except OSError:
            return len(cpus) or 1
    return len(cores) or 1


def bz2_threads() -> int:
    """An in-process bz2 decoder's worker threads (WIKIDATA_BZ2_THREADS; by default one a
    physical core, at most BZ2_THREADS_CAP)."""
    return int(os.environ.get("WIKIDATA_BZ2_THREADS") or min(physical_cores(), BZ2_THREADS_CAP))


def dump_name(release: str, fmt: str = DUMP_FORMAT) -> str:
    return f"wikidata-{release}-all.json.{fmt}"


def dump_path(release: str, fmt: str = DUMP_FORMAT) -> Path:
    return DUMP_DIR / dump_name(release, fmt)


def decoder(fmt: str) -> list[str]:
    """The command decompressing a dump in `fmt` from stdin to stdout (see DECODERS)."""
    for tool, *args in DECODERS[fmt]:
        if path := shutil.which(tool):
            return [path, *args]
    if fmt == "bz2":
        raise SystemExit("WIKIDATA_BZ2_DECODER=lbzip2 decodes the dump with lbzip2: apt install lbzip2")
    raise SystemExit("igzip, pigz or gzip decompresses the gz dump: apt install isal")


def latest_release(base: str = DUMPS_URL) -> str:
    """The newest release directory holding a full JSON dump (in DUMP_FORMAT)."""
    with _open(f"{base}/") as r:
        dates = sorted(set(re.findall(r'href="(\d{8})/"', r.read().decode())), reverse=True)
    for date in dates:
        with _open(f"{base}/{date}/") as r:
            if dump_name(date) in r.read().decode():
                return date
    raise SystemExit(f"No {dump_name('*')} under {base}/")


def _require_release() -> str:
    if not RELEASE:
        raise SystemExit("Set WIKIDATA_RELEASE to a dump date, e.g. WIKIDATA_RELEASE=20260928")
    if SCHOLAR:
        raise SystemExit("The dump is downloaded, split and routed without WIKIDATA_SCHOLAR")
    return RELEASE


def download(base: str | None = None) -> Path:
    """Download the release's dump (in DUMP_FORMAT) to DUMP_DIR (resuming a partial
    download), checked against the release's md5sums, over WIKIDATA_DUMP_CONNECTIONS
    connections (MAX_CONNECTIONS, 3, by default; see _fetch). `base` is a mirror's
    .../wikidatawiki/entities URL (WIKIDATA_DUMPS_URL; dumps.wikimedia.org by default); the
    md5sums always come from dumps.wikimedia.org."""
    release = _require_release()
    connections = _connections()
    base = (base or os.environ.get("WIKIDATA_DUMPS_URL") or DUMPS_URL).rstrip("/")
    name = dump_name(release)
    dst = dump_path(release)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with _open(f"{DUMPS_URL}/{release}/wikidata-{release}-md5sums.txt") as r:
        sums = dict(line.split()[::-1] for line in r.read().decode().splitlines() if line.strip())
    if name not in sums:
        raise SystemExit(f"{name} is not in release {release}'s md5sums: {sorted(sums)}")
    md5 = sums[name]
    if dst.exists():
        print(f"{dst} exists; checking it", flush=True)
        if _md5(dst) == md5:
            return dst
        raise SystemExit(f"{dst} does not match its md5 {md5}; delete it to download again")
    part = dst.with_suffix(dst.suffix + ".part")
    url = f"{base}/{release}/{name}"
    with _open(url, method="HEAD") as r:
        total = int(r.headers["Content-Length"])
    done = part.stat().st_size if part.exists() else 0
    print(f"{name} from {urllib.parse.urlsplit(url).hostname}, {connections} connection(s)",
          flush=True)
    # (every bar is closed on every path: see split)
    with tqdm(total=total, initial=done, unit="B", unit_scale=True, desc=name) as bar:
        if done < total:
            _fetch(url, part, done, total, connections, bar)
    if _md5(part) != md5:
        # Marked, then moved aside, so a split following the download stops (see _feed), and
        # one killed before it could, or started later, drops the chunks it cut from it
        failed_mark(dst).write_text(f"{md5} expected\n")
        part.replace(bad := part.with_suffix(".bad"))
        # (again: a split starting between the two took the mark while the part was still there)
        failed_mark(dst).write_text(f"{md5} expected\n")
        raise SystemExit(f"{part} does not match its md5 {md5} (moved to {bad}): download again")
    part.replace(dst)
    print(f"Wrote {dst}", flush=True)
    return dst


def failed_mark(path: Path) -> Path:
    """Written once a download of the dump at `path` failed its md5 check; deleted by the
    split, once it has deleted every chunk it cut from that download. One a release, whichever
    its format: the split's chunks are the release's too."""
    return path.with_name("download.failed")


# dumps.wikimedia.org: "Downloads are also rate limited and capped at 3 connections per-IP"
# (https://dumps.wikimedia.org/, and "Clients that ... try to evade these limits may be
# blocked"). Its rate limit is per connection, about 5 MB/s each, so the dump is fetched over
# WIKIDATA_DUMP_CONNECTIONS connections at once: 3 by default, and never more. The cap counts
# every connection from the IP, so a second download from the same IP takes from it
MAX_CONNECTIONS = 3
# The dump is fetched in pieces of PIECE bytes, each one range request on one of the (kept
# alive) connections, and the pieces are appended to the .part in order: the .part is always
# the dump's first bytes, so a split follows it (see _feed) and a rerun resumes from its size,
# as with one connection. Pieces up to WINDOW per connection past the .part's end are fetched
# ahead and held in memory until their turn: at most 192 MB with 3 connections
PIECE = 32 << 20
WINDOW = 2
# Seconds to wait before retrying a failed request (doubling to at most RETRY_MAX), or after a
# 429 or 503 without a Retry-After
RETRY = 2
RETRY_MAX = 60


def _connections() -> int:
    n = int(os.environ.get("WIKIDATA_DUMP_CONNECTIONS") or MAX_CONNECTIONS)
    if not 1 <= n <= MAX_CONNECTIONS:
        raise SystemExit(
            f"WIKIDATA_DUMP_CONNECTIONS is 1 to {MAX_CONNECTIONS}, not {n}: dumps.wikimedia.org"
            f" caps downloads at {MAX_CONNECTIONS} connections per IP"
        )
    return n


class _Wait(Exception):
    """The server asked for a pause (429 or 503) of `seconds`."""

    def __init__(self, seconds: float):
        self.seconds = seconds


class _Ranges:
    """One kept-alive connection fetching byte ranges of `url` (through the HTTPS proxy, if
    the environment sets one for its host), following redirects."""

    def __init__(self, url: str):
        self.url = url
        self.conn: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        u = urllib.parse.urlsplit(self.url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        proxy = urllib.request.getproxies().get(u.scheme)
        if proxy and not urllib.request.proxy_bypass(u.hostname):
            p = urllib.parse.urlsplit(proxy if "://" in proxy else f"http://{proxy}")
            conn = cls(p.hostname, p.port, timeout=120)  # TLS to the host, tunnelled
            conn.set_tunnel(u.hostname, u.port)
            return conn
        return cls(u.hostname, u.port, timeout=120)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def get(self, start: int, end: int) -> bytes:
        """Bytes `start` to `end` (exclusive), retrying until they come."""
        wait = RETRY
        while True:
            try:
                return self._get(start, end)
            except _Wait as e:
                self.close()
                print(f"\nAsked to wait {e.seconds:.0f}s at {start:,} bytes", file=sys.stderr,
                      flush=True)
                time.sleep(e.seconds)
            except (OSError, http.client.HTTPException) as e:
                self.close()
                print(f"\n{e!r}; retrying {start:,} bytes in {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
                wait = min(2 * wait, RETRY_MAX)

    def _get(self, start: int, end: int) -> bytes:
        for _ in range(10):
            if self.conn is None:
                self.conn = self._connect()
            u = urllib.parse.urlsplit(self.url)
            headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end - 1}"}
            self.conn.request("GET", u.path + (f"?{u.query}" if u.query else ""), headers=headers)
            r = self.conn.getresponse()
            if r.status in (301, 302, 303, 307, 308) and (to := r.getheader("Location")):
                r.read()
                self.close()
                self.url = urllib.parse.urljoin(self.url, to)
                continue
            if r.status in (429, 503):
                r.read()
                after = r.getheader("Retry-After") or ""
                raise _Wait(float(after) if after.isdigit() else RETRY_MAX)
            if r.status != 206:
                raise SystemExit(f"{self.url} ignored the range request (status {r.status})")
            data = r.read()
            if len(data) != end - start:
                raise http.client.IncompleteRead(data, end - start - len(data))
            return data
        raise SystemExit(f"{self.url}: too many redirects")


def _fetch(url: str, part: Path, done: int, total: int, connections: int, bar) -> None:
    """Append bytes `done` to `total` of `url` to `part` (which holds the first `done`), in
    order, fetched in PIECE-sized ranges over `connections` connections at once."""
    cond = threading.Condition()
    pieces: dict[int, bytes] = {}
    at = {"next": done, "written": done}
    failed: list[BaseException] = []
    ahead = WINDOW * connections * PIECE

    def fetcher() -> None:
        ranges = _Ranges(url)
        try:
            while True:
                with cond:
                    cond.wait_for(lambda: failed or at["next"] >= total
                                  or at["next"] < at["written"] + ahead)
                    if failed or at["next"] >= total:
                        return
                    start, end = at["next"], min(at["next"] + PIECE, total)
                    at["next"] = end
                data = ranges.get(start, end)
                with cond:
                    pieces[start] = data
                    cond.notify_all()
        except BaseException as e:
            with cond:
                failed.append(e)
                cond.notify_all()
        finally:
            ranges.close()

    threads = [threading.Thread(target=fetcher, daemon=True) for _ in range(connections)]
    for t in threads:
        t.start()
    with part.open("ab") as out:
        while at["written"] < total:
            with cond:
                cond.wait_for(lambda: failed or at["written"] in pieces)
                if failed:
                    raise failed[0]
                data = pieces.pop(at["written"])
            out.write(data)
            out.flush()
            with cond:
                at["written"] += len(data)
                cond.notify_all()
            bar.update(len(data))
    for t in threads:
        t.join()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f, tqdm(
        total=path.stat().st_size, unit="B", unit_scale=True, desc=f"md5 {path.name}"
    ) as bar:
        while block := f.read(16 << 20):
            h.update(block)
            bar.update(len(block))
    return h.hexdigest()


def _map(value: object) -> dict:
    """A map, which Wikibase writes as [] when empty"""
    return value if isinstance(value, dict) else {}


def _snak(snak: dict) -> dict:
    """A snak with its datavalue's value in place of the datavalue, and the datavalue's
    type as `datavalue_type`; every other field as it is."""
    out = {k: v for k, v in snak.items() if k != "datavalue"}
    if "datavalue" in snak:
        out["datavalue"] = snak["datavalue"].get("value")
        out["datavalue_type"] = snak["datavalue"].get("type")
    return out


def _snaks(by_property: object) -> dict:
    return {p: [_snak(s) for s in snaks] for p, snaks in _map(by_property).items()}


def _statement(statement: dict) -> dict:
    out = dict(statement)
    out["mainsnak"] = _snak(statement["mainsnak"])
    if "qualifiers" in statement:
        out["qualifiers"] = _snaks(statement["qualifiers"])
    if "references" in statement:
        out["references"] = [
            {**ref, "snaks": _snaks(ref.get("snaks"))} for ref in statement["references"]
        ]
    return out


def _json(value: object) -> str:
    return orjson.dumps(value).decode()


def _terms(by_language: object, mismatched: list[int]) -> dict:
    """{lang: {language, value}} as {lang: value}; `language` repeats the key, and an
    entry where it does not (or has other fields) is counted in `mismatched`."""
    out = {}
    for lang, term in _map(by_language).items():
        if term.get("language") != lang or len(term) != 2:
            mismatched[0] += 1
        out[lang] = term["value"]
    return out


def _alias_terms(by_language: object, mismatched: list[int]) -> dict:
    out = {}
    for lang, terms in _map(by_language).items():
        for term in terms:
            if term.get("language") != lang or len(term) != 2:
                mismatched[0] += 1
        out[lang] = [term["value"] for term in terms]
    return out


# The entity's own fields, beside its terms, sitelinks and claims (type, ns, title,
# pageid, lastrevid, modified in the 2026 dumps), kept as JSON in the `entity` column
ENTITY_PARTS = {"id", "labels", "descriptions", "aliases", "sitelinks", "claims"}


def entity_row(entity: dict, mismatched: list[int], fields: dict) -> tuple[str, ...]:
    """One dump entity as the pipeline's source row (see the module docstring). The names
    of the entity's own fields and of its sitelinks' fields are added to `fields`, so the
    manifest shows any the pipeline does not expect."""
    fields["entity"].update(k for k in entity if k not in ENTITY_PARTS)
    for link in _map(entity.get("sitelinks")).values():
        fields["sitelink"].update(link)
    return (
        entity["id"],
        _json(_terms(entity.get("labels"), mismatched)),
        _json(_terms(entity.get("descriptions"), mismatched)),
        _json(_alias_terms(entity.get("aliases"), mismatched)),
        _json(_map(entity.get("sitelinks"))),
        _json({p: [_statement(s) for s in ss] for p, ss in _map(entity.get("claims")).items()}),
        _json({k: v for k, v in entity.items() if k not in ENTITY_PARTS}),
    )


COLUMNS = ["id", "labels", "descriptions", "aliases", "sitelinks", "claims", "entity"]


def reshape(lines: list[bytes]) -> tuple[pl.DataFrame, int, dict]:
    frame, mismatched, fields, _ = _reshape(lines, build=False)
    return frame, mismatched, fields


def _reshape(lines: list[bytes] | Lines, build: bool = True) -> tuple[pl.DataFrame, int, dict, dict[str, pa.Array]]:
    """A chunk's dump lines as its rows (`entity_row`'s, column by column), the count of
    mismatched terms, and the fields seen (see `entity_row`). The reshape is compiled
    (reshape/src/lib.rs: each line scanned once, its row copied from it in runs and
    rewritten only where orjson writes it differently), its columns' buffers handed over
    without a copy; a line it does not expect (a field of the wrong type, say) is
    reshaped by entity_row.

    The claims are built from the lines in the same scan where they can be (see
    claims_build.reshape_built), and are then among the arrays (claims_build.BUILT, with
    each row's set), the claims column's cells empty, as are the terms' and sitelinks' if
    their tables were built in that scan too (Built.terms); otherwise the chunk is reshaped
    with its claims as text, as before (and always without `build`: `reshape`'s rows)."""
    built = claims_build.reshape_built(lines, terms=fused.SPLIT_TERMS == "built") if build else None
    if built is not None:
        (columns, mismatched, entity_fields, sitelink_fields, left), built = built
    else:
        columns, mismatched, entity_fields, sitelink_fields, left = entity_rows(lines)
    fields = {"entity": set(entity_fields), "sitelink": set(sitelink_fields)}
    arrays = {
        name: pa.Array.from_buffers(
            pa.large_string(), len(lines), [None, pa.py_buffer(offsets), pa.py_buffer(data)]
        )
        for name, (data, offsets) in zip(COLUMNS, columns)
    }
    frame = pl.from_arrow(pa.table(arrays))
    if left:
        counted = [0]
        rows = [entity_row(orjson.loads(lines[i]), counted, fields) for i in left]
        mismatched += counted[0]
        rows = pl.DataFrame(rows, schema={c: pl.String for c in COLUMNS}, orient="row")
        frame = frame.with_columns(frame[c].scatter(left, rows[c]) for c in COLUMNS)
    # The columns as large strings, for the builders (claims_build, fused): the reshape's
    # own buffers, unless entity_row filled some in
    if left:
        arrays = {c: fused.large_strings(frame.get_column(c)) for c in COLUMNS}
    if built is not None:  # (no line was left to entity_row: see reshape_built)
        arrays[claims_build.BUILT] = built
    return frame, mismatched, fields, arrays


# The dump's shards (docs/journal/2026-10-26-progressive-finalise.md): Wikimedia's dump job
# runs Wikibase's dumpJson.php once a shard (--shard i --sharding-factor 8), each walking
# every page in page-id order, and writes the shards one after another. An entity is in
# shard hexdec(substr(sha1($id->getSerialization()), 0, 8)) % shardingFactor
# (repo/includes/Dumpers/DumpGenerator.php, idMatchesShard): the sha1 of its whole id
# ("Q42", "P31"). Its first 4 bytes mod 8 are its 4th byte mod 8, as 8 divides 256
SHARDS = 8
# The split's census of the dump's order (`chunk_census`, `_Census`): a straggler is a Q id
# more than CENSUS_MARGIN below the largest Q id of its shard before it (its running
# maximum), and a shard's head is its Q ids below CENSUS_HEAD, Wikidata's first items in
# their 2012 page order (which came up to 1,968 behind in the journal's sample, against at
# most 2 past them)
CENSUS_MARGIN = 10_000
CENSUS_HEAD = 10_000


def shard_of(entity_id: str) -> int:
    """The dump shard holding an entity (see SHARDS)."""
    return hashlib.sha1(entity_id.encode()).digest()[3] % SHARDS


def chunk_census(ids: pl.Series) -> dict[int, tuple[int, np.ndarray, np.ndarray]]:
    """A chunk's ids by dump shard (see SHARDS), in dump order, for the split's census of
    the dump's order (`_Census`): for each shard in the chunk, its count of ids other than
    Q ids, its Q ids' numbers, and the largest of them before each (-1 before the first).
    What it does not know, the shard's running maximum before the chunk, `_Census` adds
    once every chunk before it is written."""
    sha1 = hashlib.sha1
    shards = np.fromiter((sha1(i.encode()).digest()[3] for i in ids.to_list()), np.uint8, len(ids)) % SHARDS
    q = ids.str.starts_with("Q").to_numpy()
    numbers = ids.str.slice(1).cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
    out = {}
    for s in np.unique(shards).tolist():
        of = shards == s
        x = numbers[of & q]
        before = np.empty_like(x)
        if len(x):
            before[0] = -1
            np.maximum.accumulate(x[:-1], out=before[1:])
        out[s] = (int(of.sum()) - len(x), x, before)
    return out


def _shard_census(other: int, x: np.ndarray, before: np.ndarray, running: int) -> dict:
    """A shard's line in a chunk's census (see `_Census`), given its running maximum Q id
    before the chunk (-1 if none): its ids (`n`), the first and largest Q ids, the running
    maximum `before` and `after` the chunk, and, of its Q ids at or above CENSUS_HEAD and
    of those below it (`head_...`), how many came below their shard's running maximum
    (`lagged`), the most below (`lag`) and how many came more than CENSUS_MARGIN below
    (`late`); and its ids other than Q ids (`other`, properties), outside the census."""
    lag = np.maximum(before, running) - x
    np.maximum(lag, 0, out=lag)
    head = x < CENSUS_HEAD
    out = {"n": other + len(x), "first": int(x[0]) if len(x) else None, "max": int(x.max()) if len(x) else None,
           "before": running if running >= 0 else None, "after": max(running, int(x.max()) if len(x) else -1)}
    if out["after"] < 0:
        out["after"] = None
    for prefix, lags in (("", lag[~head]), ("head_", lag[head])):
        out[f"{prefix}lagged"] = int((lags > 0).sum())
        out[f"{prefix}lag"] = int(lags.max()) if len(lags) else 0
        out[f"{prefix}late"] = int((lags > CENSUS_MARGIN).sum())
    out["other"] = other
    return out


class _Census:
    """The split's census of the dump's order (docs/journal/2026-10-26-progressive-finalise.md),
    in each chunk's manifest line (`shards`, see `_shard_census`): how far each id came
    below its shard's running maximum. That maximum carries across chunks in dump order,
    and the chunks finish in any order, so a chunk's census (`chunk_census`, in its worker)
    is completed here, and its line written, once every chunk before it is written: the
    split's manifest is written in chunk order, each line exact. The running maxima are
    the lines' own (`after`), so a rerun resumes from the manifest: a chunk in it is not
    written again, and its line is taken as it is. A line without a census (a split
    begun before the census) leaves the ones after it lower bounds (`split_census`'s
    `complete`)."""

    def __init__(self, done: dict[int, dict]):
        self.done = done
        self.running: dict[int, int] = {}
        self.next = 0
        self.ready: dict[int, tuple[dict, dict]] = {}

    def add(self, entry: dict, census: dict) -> None:
        self.ready[entry["chunk"]] = (entry, census)

    def lines(self):
        """The entries to write now, in chunk order, each with its census."""
        while True:
            if (e := self.done.get(self.next)) is not None:
                for s, c in e.get("shards", {}).items():
                    if c["after"] is not None:
                        self.running[int(s)] = max(self.running.get(int(s), -1), c["after"])
            elif self.next in self.ready:
                entry, census = self.ready.pop(self.next)
                shards = {}
                for s, (other, x, before) in sorted(census.items()):
                    shards[str(s)] = c = _shard_census(other, x, before, self.running.get(s, -1))
                    if c["after"] is not None:
                        self.running[s] = c["after"]
                yield {**entry, "shards": shards}
                # (the caller puts it in `done`)
            else:
                return
            self.next += 1


def split_census(entries: list[dict] | None = None) -> dict:
    """The split's census of the dump's order, from its manifest's lines (SPLIT_MANIFEST,
    see `_Census`): by shard, its chunks, ids, Q ids, the most a Q id came below its
    running maximum and how many came more than CENSUS_MARGIN below it (stragglers),
    past its head and in it (its Q ids below CENSUS_HEAD), the chunks holding stragglers
    past the head (`late_chunks`, the first 100), and its largest Q id; and the same over
    every shard. `complete`: every chunk from the first has its census."""
    if entries is None:
        entries = list(_read_manifest(SPLIT_MANIFEST if SPLIT_MANIFEST.exists() else MANIFEST).values())
    entries = sorted(entries, key=lambda e: e["chunk"])
    keys = ("lagged", "lag", "late", "head_lagged", "head_lag", "head_late")
    shards: dict[int, dict] = {}
    for e in entries:
        for s, c in e.get("shards", {}).items():
            t = shards.setdefault(int(s), {"chunks": 0, "ids": 0, "q": 0, "other": 0, **dict.fromkeys(keys, 0),
                                           "late_chunks": [], "max": None})
            t["chunks"] += 1
            t["ids"] += c["n"]
            t["other"] += c["other"]
            t["q"] += c["n"] - c["other"]
            for k in keys:
                t[k] = max(t[k], c[k]) if k.endswith("lag") else t[k] + c[k]
            if c["late"] and len(t["late_chunks"]) < 100:
                t["late_chunks"].append(e["chunk"])
            if c["after"] is not None:
                t["max"] = c["after"]
    every = {k: sum(t[k] for t in shards.values()) for k in ("ids", "q", "other", "lagged", "late", "head_lagged",
                                                              "head_late")}
    every |= {k: max((t[k] for t in shards.values()), default=0) for k in ("lag", "head_lag")}
    complete = [e["chunk"] for e in entries] == list(range(len(entries))) and all("shards" in e for e in entries)
    return {"chunks": len(entries), "complete": complete, "shards_seen": len(shards), "margin": CENSUS_MARGIN,
            "head_below": CENSUS_HEAD, "all": every, "by_shard": {str(s): shards[s] for s in sorted(shards)}}


def _census_line(census: dict) -> str:
    a = census["all"]
    return (f"Census of the dump's order ({census['shards_seen']} shards, {a['q']:,} Q ids"
            f"{'' if census['complete'] else ', incomplete'}): past each shard's head, at most {a['lag']:,} "
            f"below its running maximum, {a['late']:,} more than {census['margin']:,} below; in its head (below "
            f"Q{census['head_below']:,}), at most {a['head_lag']:,}, {a['head_late']:,} more than "
            f"{census['margin']:,} below")


def _nbytes(lines: list[bytes] | Lines) -> int:
    return lines.nbytes if isinstance(lines, Lines) else sum(map(len, lines))


def write_chunk(index: int, lines: list[bytes] | Lines, data_dir: Path, scholar_dir: Path) -> dict:
    """Reshape a chunk's dump lines and write its two parts (see `route_parts`). Returns
    its manifest entry, with each part's (`main`, `scholar`) and the parts' bytes, and its
    ids by shard (`chunk_census`, under CENSUS: the split completes it, see `_Census`).
    `Lines` are released once reshaped: nothing after reads them, and their blocks go back to
    the decoder while the chunk is written."""
    frame, mismatched, fields, arrays = _reshape(lines)
    if isinstance(lines, Lines):
        lines.release()
    entry = {
        "chunk": index,
        "file": f"chunk_{index}.parquet",
        "rows": frame.height,
        "first": frame["id"][0],
        "last": frame["id"][-1],
        "mismatched_terms": mismatched,
        "fields": {part: sorted(names) for part, names in fields.items()},
    }
    parts = route_parts(frame, entry, data_dir, scholar_dir, arrays=arrays)
    entry["bytes"] = sum(part["bytes"] for part in parts.values() if part)
    return {**entry, **parts, CENSUS: chunk_census(frame.get_column("id"))}


# write_chunk's entry's key for its census (`chunk_census`), taken off before its line is written
CENSUS = "_census"


# How long the split waits, at the end of what the download has written, to look again;
# and how often it says it is waiting
FOLLOW_POLL = 1.0
FOLLOW_NOTICE = 300
# How long a split started after a download that failed (failed_mark) waits for the next one
# to begin, before it stops as if it had been following the one that failed
FOLLOW_RETRY = 60


class DownloadFailed(Exception):
    """The download the split was following failed its md5 check."""


def _feed(path: Path, out, fed: list[int], failed: list[BaseException]) -> None:
    """Copy the dump at `path` into `out` (the decoder's input), counting the bytes in
    fed[0]. While download-dump is still writing it (as `path`.part), follow the part as it
    grows: the dump ends once the part is renamed to `path` (after its md5 check) and
    every byte of it is copied, and the download failed if the part is gone (moved aside,
    see `download`) or the mark of a failed one is there (failed_mark: the download may fail
    before this first looks, or the next one's part take its place). So the split can run
    alongside the download."""
    part = path.with_suffix(path.suffix + ".part")
    mark = failed_mark(path)
    try:
        with out:  # (closed on every path: the decoder waits for its input's end)
            while not (src := path if path.exists() else part if part.exists() else None):
                if not fed[1:]:
                    print(f"Waiting for download-dump to write {part}", flush=True)
                    fed.append(0)
                if mark.exists():
                    raise DownloadFailed(f"{part} failed its md5 check")
                time.sleep(FOLLOW_POLL)
            with src.open("rb") as f:
                since = time.monotonic()
                while True:
                    if block := f.read(8 << 20):
                        out.write(block)
                        fed[0] += len(block)
                        since = time.monotonic()
                    elif src == part and mark.exists():
                        raise DownloadFailed(f"{part} failed its md5 check")
                    elif path.exists() and fed[0] >= path.stat().st_size:
                        return
                    elif not part.exists() and not path.exists():
                        raise DownloadFailed(f"{part} failed its md5 check")
                    else:
                        if time.monotonic() - since > FOLLOW_NOTICE:
                            print(f"\nWaiting for download-dump to write {part} past {fed[0]:,} bytes",
                                  flush=True)
                            since = time.monotonic()
                        time.sleep(FOLLOW_POLL)
    except BrokenPipeError:
        pass  # the decoder stopped early: the split is ending
    except BaseException as e:
        failed.append(e)


def _dump_lines(path: Path, fed: list[int]):
    """The dump's entity lines (without the trailing comma), decompressed (by the decoder
    for its suffix, see DECODERS) from the dump at `path`, or from its download as it is
    written (see `_feed`, which counts the bytes given to the decoder in fed[0])."""
    if path.suffix == ".bz2" and (name := bz2_decoder()) in IN_PROCESS_BZ2:
        for lines in _in_process_chunks(path, fed, IN_PROCESS_BZ2[name], CHUNK_ENTITIES):
            yield from lines
        return
    cmd = decoder(path.suffix.removeprefix("."))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=16 << 20)
    failed: list[BaseException] = []
    feeder = threading.Thread(target=_feed, args=(path, proc.stdin, fed, failed), daemon=True)
    feeder.start()
    try:
        for line in proc.stdout:
            line = line.rstrip(b",\r\n")
            if line.startswith(b"{"):
                yield line
    finally:
        proc.stdout.close()
        code = proc.wait()
        feeder.join()
        if failed:
            raise failed[0]
        if code not in (0, -13):  # -13: closed early (SIGPIPE)
            raise RuntimeError(f"{Path(cmd[0]).name} exited with {code}")


def _in_process_chunks(path: Path, fed: list[int], backend: str, count: int):
    """The dump's entity lines, `count` at a time (`Lines`, cut from the decoded blocks where
    they are: reshape/src/lines.rs), by an in-process bz2 decoder (Bz2Decoder's `backend`,
    see IN_PROCESS_BZ2): the same feeder (`_feed`, writing the dump, or its download as it is
    written, into the decoder as into lbzip2's stdin, in its own thread), the same lines. A
    bad stream raises RuntimeError naming the error and the block, once every whole chunk
    before that block is given."""
    from wikidata_reshape import Bz2Decoder

    dec = Bz2Decoder(bz2_threads(), backend=backend)
    # (the decoder as built, for the log: its own count of threads, not the variable's)
    print(f"bz2: the {backend} decoder, {dec.threads} threads ({dec.kernels})", flush=True)
    failed: list[BaseException] = []
    feeder = threading.Thread(target=_feed, args=(path, dec, fed, failed), daemon=True)
    feeder.start()
    try:
        while lines := dec.lines(count):
            yield lines
    finally:
        dec.cancel()  # (a decode not at its end stops; the feeder's next write fails)
        feeder.join()
        dec.join()
        if failed:
            raise failed[0]


def _dump_chunks(path: Path, fed: list[int], count: int):
    """`_dump_lines`, `count` lines at a time (the last chunk's fewer)."""
    if path.suffix == ".bz2" and (name := bz2_decoder()) in IN_PROCESS_BZ2:
        yield from _in_process_chunks(path, fed, IN_PROCESS_BZ2[name], count)
        return
    lines = _dump_lines(path, fed)
    while batch := list(itertools.islice(lines, count)):
        yield batch


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [orjson.loads(line) for line in path.read_bytes().splitlines() if line]


def _read_manifest(path: Path = MANIFEST) -> dict[int, dict]:
    return {e["chunk"]: e for e in _read_jsonl(path)}


def _bound_writer_pool(workers: int) -> int:
    """Size the rayon pools of this process (polars-genson's, which writes each part's
    claims, and pq-glue's) to SPLIT_WRITER_THREADS threads, or `workers` if unset, unless
    RAYON_NUM_THREADS already sizes them; returns the size. Each pool reads
    RAYON_NUM_THREADS once, when it first runs (the split's first write), so this holds
    for the process from then on. Polars' and Arrow's own pools are not rayon's, and keep
    every core."""
    if SPLIT_WRITER_THREADS or "RAYON_NUM_THREADS" not in os.environ:
        os.environ["RAYON_NUM_THREADS"] = str(SPLIT_WRITER_THREADS or workers)
    return int(os.environ["RAYON_NUM_THREADS"])


def _drop_chunks(sets: dict[str, Path], mark: Path) -> None:
    """Delete every chunk cut from a download that failed its check, then its mark. If a set's
    run, following the split, has already taken a chunk, stop instead, the mark kept: its
    results and uploads are the failed download's too, and a new split's chunks would be
    passed over as already done."""
    from .state import Step, get_all_state

    for name, set_dir in sets.items():
        state = set_dir.parent / "state"
        if taken := get_all_state(state, "chunk_*").filter(pl.col("step") > Step.INIT).height:
            raise SystemExit(
                f"The download failed its md5 check, and the {name} set's run has already taken {taken} chunk(s)"
                f" split from it. Stop both sets' runs, delete everything but {mark.parent} from"
                f" {' and '.join(str(d.parent) for d in sets.values())}, and the release's build branches on the Hub"
                " if a group was uploaded, then download and split again"
            )
    SPLIT_MANIFEST.unlink(missing_ok=True)
    for set_dir in sets.values():
        (set_dir / MANIFEST.name).unlink(missing_ok=True)
        for d in (set_dir / ROUTED, set_dir):  # the parts, and those numbered already
            for f in d.glob("chunk_*"):
                f.unlink()
            for t in (*BUILT, *fused.FUSED):
                shutil.rmtree(d / t, ignore_errors=True)
        for f in (set_dir.parent / "state").glob("chunk_*.jsonl"):
            f.unlink()  # (noted by a run, none taken: the next split's chunks are not these)
    mark.unlink(missing_ok=True)


def _after_failed(path: Path, sets: dict[str, Path], mark: Path) -> None:
    """A split starting after a download that failed: the last split was killed before it
    dropped its chunks, or this one started too late to see the download fail. Drop them,
    and wait FOLLOW_RETRY seconds at most for the next download to begin."""
    print(f"{mark} exists: the last download failed its md5 check. Deleting the chunks split from it", flush=True)
    _drop_chunks(sets, mark)
    part = path.with_suffix(path.suffix + ".part")
    started = time.monotonic()
    while not (path.exists() or part.exists() or mark.exists()):
        if time.monotonic() - started > FOLLOW_RETRY:
            raise SystemExit(f"The last download failed its md5 check, and none began in {FOLLOW_RETRY}s: run download-dump")
        time.sleep(FOLLOW_POLL)


def split(workers: int | None = None) -> None:
    """Cut the release's dump into chunk files (see the module docstring)."""
    release = _require_release()
    path = dump_path(release)
    if SPLIT_DONE.exists():
        print(f"{SPLIT_DONE} exists: the dump is already split", flush=True)
        return
    sets = _sets()
    for set_dir in sets.values():
        (set_dir / ROUTED).mkdir(parents=True, exist_ok=True)
    if (mark := failed_mark(path)).exists():
        _after_failed(path, sets, mark)
    if MANIFEST.exists() and not SPLIT_MANIFEST.exists() and not _numbered(MANIFEST):
        MANIFEST.replace(SPLIT_MANIFEST)  # a split interrupted before the split numbered its parts
    done = _read_manifest(SPLIT_MANIFEST)
    numbering = _Numbering(sets)
    numbering.advance(done)
    census = _Census(done)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    window = min(MAX_PENDING_BYTES, workers * PENDING_BYTES_PER_WORKER)
    writer_threads = _bound_writer_pool(workers)
    print(
        f"Splitting {path} into chunks of {CHUNK_ENTITIES:,} entities with {workers} "
        f"workers and {writer_threads} writer threads ({len(done):,} chunks already written)",
        flush=True,
    )
    pending = {}  # future -> bytes
    pending_bytes = 0
    entities = 0
    # (the dump's size is known here only once it is downloaded: see _feed)
    total = path.stat().st_size if path.exists() else None
    bar = tqdm(total=total, unit="B", unit_scale=True, desc="dump (compressed)")
    fed = [0]
    # The bar is closed on every path, an error's too: one left open is closed by tqdm's
    # __del__ as the interpreter shuts down, and that crashed it (a segfault, exit 139,
    # after the error's traceback) whenever a worker's error ended the split
    try:
        # Threads: a chunk's reshape (compiled), test and writes let go of the GIL, so the
        # workers share the lines read here rather than each taking a copy of its own
        with ThreadPoolExecutor(workers) as pool, SPLIT_MANIFEST.open("ab") as manifest:

            def collect(block: bool) -> None:
                nonlocal pending_bytes
                if not pending:
                    return
                timeout = None if block else 0
                finished, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=timeout)
                for future in finished:
                    pending_bytes -= pending.pop(future)
                    entry = future.result()
                    census.add(entry, entry.pop(CENSUS))
                # Each line once every chunk before it is written, with its census
                for entry in census.lines():
                    manifest.write(orjson.dumps(entry) + b"\n")
                    manifest.flush()
                    done[entry["chunk"]] = entry
                numbering.advance(done)

            index = 0
            for lines in _dump_chunks(path, fed, CHUNK_ENTITIES):
                entities += len(lines)
                if index not in done:
                    size = _nbytes(lines)
                    while pending and pending_bytes + size > (
                        window if len(pending) >= workers else MAX_PENDING_BYTES
                    ):
                        collect(block=True)
                    pending[pool.submit(write_chunk, index, lines, *sets.values())] = size
                    pending_bytes += size
                    collect(block=False)
                index += 1
                bar.set_postfix(chunks=index, entities=f"{entities:,}")
                bar.update(fed[0] - bar.n)
            while pending:
                collect(block=True)
            if census.ready:
                raise RuntimeError(f"Chunks {sorted(census.ready)} were written, but not every chunk before them")
        bar.update(fed[0] - bar.n)
    except DownloadFailed as e:
        # Its chunks came from a download that failed its check: split again from nothing
        _drop_chunks(sets, mark)
        raise SystemExit(f"{e}: the chunks split from it are deleted; download it again") from e
    finally:
        bar.close()
    SPLIT_DONE.write_text(f"{index} chunks, {entities} entities\n")
    print(f"Wrote {index:,} chunks ({entities:,} entities) to {ROOT_DATA_DIR}", flush=True)
    print(_census_line(split_census(list(done.values()))), flush=True)
    route()


def _sets() -> dict[str, Path]:
    """Each set's data directory: the main set's and the scholarly set's."""
    assert OTHER_WORK_DIR is not None
    return {"main": ROOT_DATA_DIR, "scholar": OTHER_WORK_DIR / "data"}


def route_chunk(entry: dict, data_dir: Path, scholar_dir: Path) -> dict:
    """Route a chunk file written by a split made before the split routed its chunks (see
    `route_parts`), the chunk itself left as it is."""
    frame = pl.read_parquet(data_dir / entry["file"])
    return {"chunk": entry["chunk"], **route_parts(frame, entry, data_dir, scholar_dir)}


def route_parts(
    frame: pl.DataFrame, entry: dict, data_dir: Path, scholar_dir: Path, *, arrays: dict[str, pa.Array] | None = None
) -> dict:
    """Write a chunk's scholarly works and the rest to `routed/chunk_{N}.parquet` in
    scholar_dir and data_dir; an empty part is not written. Returns each part's manifest
    entry (None if empty).

    Given the chunk's `claims` text (the split's, as large strings), a part's claims are
    written as its claims partition file (`routed/claims/chunk_{N}.parquet`, see
    claims_build), before the part itself, which then has no claims column: the pipeline
    places that file rather than decoding the claims (process.py). A part whose claims do
    not all fit is written with them as JSON, as before, and its entry says why
    (`claims_json`). Likewise each part's labels, descriptions, aliases and links: each
    table built and written as one file, its row groups by key (`routed/{table}/chunk_{N}.parquet`
    and its index beside it, see partitioning.fused), and the part has none of their four
    columns; or, if any of their cells does not fit, all four kept as JSON (`terms_json`).
    And each part's entities file (`routed/entities/chunk_{N}.parquet`, see entities_build),
    the part then without its `entity` column.

    Claims built from the chunk's lines (claims_build.BUILT among the arrays) are written
    as each part's claims file as they are, each row's set the one their scan gave it.

    A part's entry has the sha256 of each file written for it (`_part_files`), which its
    pull step checks (check_chunk)."""
    built = None if arrays is None else arrays.get(claims_build.BUILT)
    claims = None if arrays is None else arrays["claims"]
    if built is not None:
        scholarly = built.scholarly
    else:
        scholarly = frame.select(is_scholarly(pl.col("claims"))).to_series()
    out: dict = {}
    for name, mask, set_dir in (("scholar", scholarly, scholar_dir), ("main", ~scholarly, data_dir)):
        dst = set_dir / ROUTED / entry["file"]
        claims_dst = set_dir / ROUTED / CLAIMS / entry["file"]
        entities_dst = set_dir / ROUTED / ENTITIES / entry["file"]
        if not mask.any():
            for f in (dst, claims_dst, entities_dst):
                f.unlink(missing_ok=True)
            for t in fused.FUSED:
                (set_dir / ROUTED / t / entry["file"]).unlink(missing_ok=True)
                fused.index_path(set_dir / ROUTED / t, entry["file"]).unlink(missing_ok=True)
            out[name] = None
            continue
        why = "not built"
        if built is not None:
            why = claims_build.write_built(frame.get_column("id").filter(mask), built.claims[name], claims_dst,
                                           built.version, built.schema)
        elif claims is not None:
            # The part's claims read from the chunk's text where they are, not copied
            rows = None if mask.all() else pa.array(mask.arg_true().cast(pl.Int64).to_numpy())
            ids = frame.get_column("id").filter(mask)
            why = claims_build.write_claims(ids, claims, rows, claims_dst)
        terms, terms_why = None, "not built"
        if built is not None and built.terms is not None:
            terms = fused.write_built(built.terms, name == "scholar", arrays["id"], set_dir / ROUTED, entry["file"])
        elif arrays is not None:
            texts = {t: arrays[c] for t, c in fused.FUSED.items()}
            rows = None if mask.all() else pa.array(mask.arg_true().cast(pl.Int64).to_numpy())
            terms, terms_why = fused.write_one_file(arrays["id"], texts, rows, set_dir / ROUTED, entry["file"])
        entities_why = "not built"
        if arrays is not None:  # (the split's: not a chunk routed after an older split)
            entities_why = entities_build.write_entities(frame.select("id", "entity").filter(mask), entities_dst)
        dropped = [*(["claims"] if why is None else []), *(fused.FUSED.values() if terms is not None else []),
                   *(["entity"] if entities_why is None else [])]
        part = frame.drop(dropped).filter(mask)
        for f, w in ((claims_dst, why), (entities_dst, entities_why)):
            if w is not None:
                f.unlink(missing_ok=True)  # one left by an earlier attempt
        tmp = dst.with_suffix(".tmp")
        part.write_parquet(tmp, compression="zstd", compression_level=ZSTD_LEVEL)
        tmp.replace(dst)
        out[name] = {
            "rows": part.height,
            "bytes": dst.stat().st_size,
            "first": part["id"][0],
            "last": part["id"][-1],
            "fields": entry["fields"],  # the whole chunk's
        }
        if why is None:
            out[name]["claims_bytes"] = claims_dst.stat().st_size
        elif claims is not None:
            out[name]["claims_json"] = why
        if terms is not None:
            out[name]["terms_bytes"] = {str(t): n for t, n in terms.items()}
        elif arrays is not None:
            out[name]["terms_json"] = terms_why
        if entities_why is None:
            out[name]["entities_bytes"] = entities_dst.stat().st_size
        elif arrays is not None:
            out[name]["entities_json"] = entities_why
        out[name]["sha256"] = {k: handover.sha256(f) for k, f in _part_files(set_dir / ROUTED, entry["file"]).items() if f.exists()}
        del part
    return out


def _part_files(data_dir: Path, file: str) -> dict[str, Path]:
    """Where each file the split may write for a part is, by its name in the part's
    `sha256`: the part itself, its built claims and entities, and each built term table
    and its index."""
    out = {"chunk": data_dir / file, **{t: data_dir / t / file for t in BUILT}}
    for t in fused.FUSED:
        out |= {str(t): data_dir / t / file, f"{t}_index": fused.index_path(data_dir / t, file)}
    return out


def _set_manifest(results: list[dict], name: str) -> list[dict]:
    """A set's manifest from the route log: its non-empty parts, numbered from 0 in the
    order of the chunks they came from (`split_chunk`)."""
    parts = [(r["chunk"], r[name]) for r in sorted(results, key=lambda r: r["chunk"]) if r[name]]
    return [_set_entry(i, c, part) for i, (c, part) in enumerate(parts)]


def _set_entry(number: int, split_chunk: int, part: dict) -> dict:
    """A part's line in its set's manifest: its number, its file and the chunk it came from."""
    return {"chunk": number, "file": f"chunk_{number}.parquet", "split_chunk": split_chunk, **part}


def _numbered(path: Path) -> bool:
    """Whether a manifest is a set's (its lines name the chunk each part came from), not
    the split's own (a split made before it numbered its parts kept its own there)."""
    with path.open("rb") as f:
        line = f.readline()
    return not line or b'"split_chunk"' in line


class _Numbering:
    """The split's numbering of each set's parts as it goes (see the module docstring):
    the chunks written, in order from the first, as far as they run unbroken, each of its
    non-empty parts moved to its set's next number (_move_part) and then given its line in
    the set's manifest, so a part whose line is written is in place. Resumes from the
    sets' manifests: a part with its line is not numbered again, and a part's move skips
    what is moved already. The numbers are the ones `route` gives (_set_manifest)."""

    def __init__(self, sets: dict[str, Path]):
        self.sets = sets
        self.entries = {name: _read_jsonl(d / MANIFEST.name) for name, d in sets.items()}
        self.numbered = {name: {e["split_chunk"] for e in es} for name, es in self.entries.items()}
        self.next = 0

    def advance(self, done: dict[int, dict]) -> None:
        # (a chunk of a split made before the split routed its chunks has no parts: `route`'s)
        while (e := done.get(self.next)) is not None and "main" in e:
            for name, set_dir in self.sets.items():
                if e[name] is None or self.next in self.numbered[name]:
                    continue
                entry = _set_entry(len(self.entries[name]), self.next, e[name])
                _move_part(set_dir, entry)
                with (set_dir / MANIFEST.name).open("ab") as f:
                    f.write(orjson.dumps(entry) + b"\n")
                self.entries[name].append(entry)
                self.numbered[name].add(self.next)
            self.next += 1


def _write_manifest(path: Path, entries: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(b"".join(orjson.dumps(e) + b"\n" for e in entries))
    tmp.replace(path)


def _move_routed(set_dir: Path, entries: list[dict]) -> None:
    """Move a set's routed parts to their numbers in the set's manifest (a part already
    moved is skipped, so this resumes), then clear what an interrupted worker left."""
    for e in entries:
        _move_part(set_dir, e)
    built_dirs = [set_dir / ROUTED / d for d in (*BUILT, *fused.FUSED)]
    for tmp in [f for d in (set_dir / ROUTED, *built_dirs) for f in d.glob("*.tmp")]:
        tmp.unlink()  # a worker's, interrupted
    for d in built_dirs:
        for work in d.glob("*.rowgroups"):
            shutil.rmtree(work)  # claims_build.RowGroups', interrupted
        if d.exists():
            d.rmdir()
    (set_dir / ROUTED).rmdir()


def _move_part(set_dir: Path, e: dict) -> None:
    """Move a routed part and the files the split built beside it to its number (`e`, its
    line in its set's manifest), each file on its own: any may be moved already."""
    for table in BUILT:  # (each file moved on its own: any may already be)
        built = set_dir / ROUTED / table / f"chunk_{e['split_chunk']}.parquet"
        if built.exists():
            (set_dir / table).mkdir(exist_ok=True)
            built.replace(set_dir / table / e["file"])
    split_name = f"chunk_{e['split_chunk']}.parquet"
    for t in fused.FUSED:  # its file, then its index (the mark the table is complete)
        routed_t = set_dir / ROUTED / t
        if (routed_t / split_name).exists():
            (set_dir / t).mkdir(exist_ok=True)
            (routed_t / split_name).replace(set_dir / t / e["file"])
        if fused.index_path(routed_t, split_name).exists():
            (set_dir / t).mkdir(exist_ok=True)
            fused.index_path(routed_t, split_name).replace(fused.index_path(set_dir / t, e["file"]))
    src = set_dir / ROUTED / f"chunk_{e['split_chunk']}.parquet"
    if src.exists():
        src.replace(set_dir / e["file"])


def route(workers: int = ROUTE_WORKERS) -> None:
    """Move the release's scholarly works into the scholarly set's chunks (see the module
    docstring). A chunk the split routed as it wrote it has its two parts in `routed/` in
    the two sets' data directories and in its manifest entry already. A chunk file (from a
    split made before the split routed its chunks) has its two parts written there, logged
    in ROUTE_LOG, and only then is the chunk deleted, so an interrupted run resumes from
    the log: a logged chunk is not routed again. Once every chunk is routed, each set's
    manifest numbers its non-empty parts from 0 (the pipeline groups chunks by
    consecutive numbers), the split's own manifest is kept as SPLIT_MANIFEST, the parts
    are moved to their numbers, and each set gets `split.done` and ROUTE_DONE."""
    _require_release()
    if ROUTE_DONE.exists():
        print(f"{ROUTE_DONE} exists: the release is already routed", flush=True)
        return
    if not SPLIT_DONE.exists():
        raise SystemExit(f"{SPLIT_DONE} is missing: run split-dump first")
    sets = _sets()
    for set_dir in sets.values():
        (set_dir / ROUTED).mkdir(parents=True, exist_ok=True)
    split_entries = _read_manifest(SPLIT_MANIFEST if SPLIT_MANIFEST.exists() else MANIFEST)
    logged = {r["chunk"]: r for r in _read_jsonl(ROUTE_LOG)}
    # The chunks the split routed as it wrote them (each part in its manifest entry)
    logged |= {
        c: {k: e[k] for k in ("chunk", *sets)} for c, e in split_entries.items() if "main" in e
    }
    todo = [e for c, e in sorted(split_entries.items()) if c not in logged]
    print(
        f"Routing {len(todo):,} of {len(split_entries):,} chunks into {sets['main']} and "
        f"{sets['scholar']} with {workers} workers",
        flush=True,
    )
    with ProcessPoolExecutor(workers) as pool, ROUTE_LOG.open("ab") as log:
        futures = {
            pool.submit(route_chunk, e, ROOT_DATA_DIR, sets["scholar"]): e for e in todo
        }
        # (every bar is closed on every path: see split)
        with tqdm(total=len(futures), desc="route", unit="chunk") as bar:
            for future in as_completed(futures):
                if future.exception():
                    pool.shutdown(cancel_futures=True)
                result = future.result()
                log.write(orjson.dumps(result) + b"\n")
                log.flush()
                os.fsync(log.fileno())
                logged[result["chunk"]] = result
                (ROOT_DATA_DIR / futures[future]["file"]).unlink()
                bar.update()
    if len(logged) != len(split_entries):
        raise RuntimeError(f"Routed {len(logged):,} of {len(split_entries):,} chunks")
    results = list(logged.values())
    manifests = {name: _set_manifest(results, name) for name in sets}
    # Until the manifests switch, a chunk file in data_dir is a split chunk (one logged
    # just before an interruption is deleted here); after, it is a moved part
    if not SPLIT_MANIFEST.exists():
        for e in split_entries.values():
            (ROOT_DATA_DIR / e["file"]).unlink(missing_ok=True)
        MANIFEST.replace(SPLIT_MANIFEST)
    for name, set_dir in sets.items():
        _write_manifest(set_dir / MANIFEST.name, manifests[name])
        _move_routed(set_dir, manifests[name])
    summary = ", ".join(
        f"{name}: {sum(e['rows'] for e in m):,} entities in {len(m):,} chunks"
        for name, m in manifests.items()
    )
    (sets["scholar"] / SPLIT_DONE.name).write_text(SPLIT_DONE.read_text())
    (sets["scholar"] / ROUTE_DONE.name).write_text(summary + "\n")
    ROUTE_DONE.write_text(summary + "\n")
    print(f"Routed: {summary}", flush=True)


# The fields the pipeline reads from a release's entities and sitelinks (process.py's
# ENTITY_SCHEMA and SITELINK_SCHEMA); a field outside them would be dropped there
EXPECTED_FIELDS = {
    "entity": {"type", "datatype", "ns", "title", "pageid", "lastrevid", "modified"},
    "sitelink": {"site", "title", "badges"},
}


def _check_fields(entries: list[dict]) -> None:
    """Halt if any chunk's entities or sitelinks have a field the pipeline would drop."""
    unexpected = {
        part: sorted({f for e in entries for f in e.get("fields", {}).get(part, [])} - known)
        for part, known in EXPECTED_FIELDS.items()
    }
    if any(unexpected.values()):
        raise SystemExit(f"Fields the pipeline would drop (add them to process.py): {unexpected}")


def _manifest_row(e: dict) -> dict:
    """A chunk's row of `split_manifest`, from its line in its set's manifest: its bytes,
    those of each file the split built beside it, and its `size`, as chunk_sizes counts
    it (pull.prefetch._expected_chunk_sizes gives a source repo's)."""
    row = {**{k: e[k] for k in ("chunk", "file", "rows", "bytes")}, "claims_bytes": e.get("claims_bytes"),
           "entities_bytes": e.get("entities_bytes"),
           "terms_bytes": sum(e["terms_bytes"].values()) if "terms_bytes" in e else None, "terms": "terms_bytes" in e,
           "terms_files": {str(t): e["terms_bytes"][t] for t in fused.FUSED} if "terms_bytes" in e else None,
           "sha256": {k: e["sha256"].get(k) for k in SHA256_SCHEMA} if "sha256" in e else None}
    row["size"] = row["bytes"] + sum(row[k] or 0 for k in ("claims_bytes", "entities_bytes", "terms_bytes"))
    return row


SHA256_SCHEMA = {k: pl.String for k in _part_files(Path(), "")}
MANIFEST_SCHEMA = {"chunk": pl.Int64, "file": pl.String, "rows": pl.Int64, "bytes": pl.Int64,
                   "claims_bytes": pl.Int64, "entities_bytes": pl.Int64, "terms_bytes": pl.Int64,
                   "terms": pl.Boolean, "terms_files": pl.Struct({str(t): pl.Int64 for t in fused.FUSED}),
                   "sha256": pl.Struct(SHA256_SCHEMA), "size": pl.Int64}


def split_manifest() -> pl.DataFrame:
    """The set's manifest (chunk, file, rows, bytes, ...), once the split is complete;
    halts if any chunk's entities or sitelinks have a field the pipeline would drop."""
    if not SPLIT_DONE.exists():
        raise SystemExit(f"{SPLIT_DONE} is missing: run split-dump first")
    if not ROUTE_DONE.exists():
        raise SystemExit(f"{ROUTE_DONE} is missing: run route-release first")
    entries = sorted(_read_manifest().values(), key=lambda e: e["chunk"])
    _check_fields(entries)
    return pl.DataFrame([_manifest_row(e) for e in entries], schema=MANIFEST_SCHEMA)


def wait_dropped() -> None:
    """A set's run following the split waits here, before it reads the set's manifest, while
    the mark of a failed download is there: the split starting alongside it is about to
    delete the chunks cut from that download, or has stopped rather than delete them. (Not
    once the set is routed: the split was done, and leaves the mark of a later download.)"""
    mark = failed_mark(RELEASES_DIR / set_name(False) / "dump" / "any")  # (the main set's, for both)
    said = False
    while mark.exists() and not ROUTE_DONE.exists():
        if not said:
            print(f"[pull] {mark} exists: waiting for split-dump to delete the chunks of the failed download", flush=True)
            said = True
        time.sleep(FOLLOW_POLL)


class SetManifest:
    """The set's manifest as the pipeline follows the split (main.run with
    FOLLOW_SPLIT): the split appends a part's line once the part is in place (_Numbering),
    and `route` ends it with ROUTE_DONE. `update()` gives the rows (as split_manifest's)
    of the lines written since it was last called, and whether the manifest is complete;
    a line being appended (no newline yet) waits for the next call."""

    def __init__(self, path: Path = MANIFEST, done: Path = ROUTE_DONE):
        self.path, self.done = path, done
        self.rows: dict[int, dict] = {}

    def update(self) -> tuple[list[dict], bool]:
        complete = self.done.exists()  # (looked at first: once it is, every line is written)
        lines = []
        if self.path.exists() and _numbered(self.path):  # (not a split's own, of an older layout)
            lines = self.path.read_bytes().split(b"\n")[:-1]
        new = [orjson.loads(line) for line in lines[len(self.rows):]]
        _check_fields(new)
        rows = [_manifest_row(e) for e in new]
        for r in rows:
            self.rows[r["chunk"]] = r
        return rows, complete


def chunk_sizes() -> pl.LazyFrame:
    """Each chunk's bytes, as pull.prefetch._expected_chunk_sizes gives a source repo's: its
    file's, and its claims, entities and term tables' files' where the split built them."""
    return split_manifest().lazy().select("chunk", "size", (pl.col("size") / 1024**3).alias("size_gb"))


@functools.cache  # (once a run, not once a chunk)
def _note_sizes_only() -> None:
    print("[pull] The split's manifest has no sha256s (an older split's): its files' sizes alone are checked", flush=True)


def check_chunk(chunk_idx: int, state_dir: Path, entry: dict | None = None) -> None:
    """The pull step for a release: its chunk file is already local (split from the dump),
    so check its files' sizes and sha256s against the manifest (its row, `entry`, if given:
    see SetManifest) and mark it pulled. A file damaged since the split wrote it halts the
    run: much of what the split built is placed, and its row groups copied, without being
    decoded, so its damage would be published. The sha256s are recorded for the group's
    close, which checks the files placed by them again (handover.py). A split made before
    the manifest had the sha256s has only its files' sizes checked, and the run says so. A
    chunk pulled already and not yet processed is checked again, each file where it is: its
    process step, interrupted (a kill, or a schema halt: release_schema.py) after moving
    some of the files the split built into place, resumes from where they are."""
    from .state import Step, get_chunk_state, update_state

    state = get_chunk_state(state_dir, chunk_idx)
    if state.is_empty() or (step := state["step"].max()) >= Step.PROCESS:
        return
    if entry is None:
        entry = split_manifest().filter(pl.col("chunk") == chunk_idx).row(0, named=True)
    path = ROOT_DATA_DIR / entry["file"]
    files = _part_files(ROOT_DATA_DIR, entry["file"])
    if step == Step.PULL:
        placed = _part_files(OUTPUT_DIR, entry["file"])
        files = {k: f if f.exists() or k == "chunk" else placed[k] for k, f in files.items()}
    if not path.exists() or path.stat().st_size != entry["bytes"]:
        raise RuntimeError(f"{path} is missing or not {entry['bytes']:,} bytes: split again")
    # A part whose claims or entities the split built: their files too (see route_parts)
    for table in BUILT:
        built, size = files[table], entry[f"{table}_bytes"]
        if size is not None and not (built.exists() and built.stat().st_size == size):
            raise RuntimeError(f"{built} is missing or not {size:,} bytes: split again")
    if entry["terms"]:  # its built term tables: each one's index, and its file if it has rows
        for t in fused.FUSED:
            built, size = files[str(t)], entry["terms_files"][t]
            if not (index := files[f"{t}_index"]).exists():
                raise RuntimeError(f"{index} is missing: split again")
            if size and not (built.exists() and built.stat().st_size == size):
                raise RuntimeError(f"{built} is missing or not {size:,} bytes: split again")
    if entry["sha256"] is None:
        _note_sizes_only()
    else:
        for name, f in files.items():
            want = entry["sha256"][name]
            if want is not None and not (f.exists() and handover.sha256(f) == want):
                raise RuntimeError(f"{f} is missing or not the file the split wrote (its sha256 differs): split again")
    handover.record_pulled(AUDIT_DIR, entry["file"], entry["sha256"])
    update_state(Path(entry["file"]), Step.PULL, state_dir)


def run_download() -> None:
    download()


def run_split() -> None:
    split()


def run_route() -> None:
    route()


def run_latest() -> None:
    print(latest_release())
