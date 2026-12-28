"""The pull step's check of a release's chunk (dump.check_chunk) against damage since the
split wrote it, on a dump slice made of the chunk files given (bench/dumpslice.py), cut into
chunks of 2,000 entities:

- each file the split wrote for a part (the part, its built claims and entities, each built
  term table and its index), one bit of it flipped, its length the same: the chunk is
  refused, naming the file, and not marked pulled;
- a file cut short, or missing: refused;
- the files as the split wrote them: the chunk is pulled;
- a manifest without sha256s (a split made before it had them): the chunk is pulled on its
  files' sizes alone, and a line says so; a file cut short or missing is still refused.

    .venv/bin/python scripts/test_split_damage.py chunk.parquet ...
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "20261012"
sys.path.insert(0, str(ROOT / "bench"))

SPLIT = """
import sys
sys.path.insert(0, {src!r})
from wikidata import dump
dump.CHUNK_ENTITIES = 2000
dump.split()
dump.route()
"""

CHECK = """
import contextlib, io, sys
sys.path.insert(0, {src!r})
from pathlib import Path
import orjson
from wikidata import dump
from wikidata.main import _init_new
from wikidata.partitioning import fused
from wikidata.state import Step, get_chunk_state

rows = dump.split_manifest().to_dicts()
entry = next(r for r in rows if r["claims_bytes"] and r["entities_bytes"] and r["terms_bytes"])
data, chunk, failed = dump.ROOT_DATA_DIR, entry["chunk"], 0


def pull(name, row=None):
    "The chunk's pull from a new state: what it raised, whether it is marked pulled, what it printed"
    state = Path("state") / name
    _init_new(rows, state)
    out, error = io.StringIO(), None
    with contextlib.redirect_stdout(out):
        try:
            dump.check_chunk(chunk, state, row)
        except RuntimeError as e:
            error = str(e)
    return error, get_chunk_state(state, chunk)["step"].max() >= Step.PULL, out.getvalue()


def check(what, ok, got):
    global failed
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else f": {{got}}"), flush=True)
    failed += not ok


got = pull("intact")
check("the files as the split wrote them: pulled", got == (None, True, ""), got)
got = pull("intact-row", entry)
check("the same, given the chunk's row: pulled", got == (None, True, ""), got)

files = [data / entry["file"], *(data / t / entry["file"] for t in dump.BUILT)]
for t in fused.FUSED:
    files += [data / t / entry["file"], fused.index_path(data / t, entry["file"])]


def damage(name, hows, files):
    "Each file damaged each way, the chunk refused by a message naming the file, then the file put back"
    for k, f in enumerate(files):
        whole = f.read_bytes()
        flipped = bytearray(whole)
        flipped[len(whole) // 3] ^= 1
        for how in hows:
            if how == "missing":
                f.unlink()
            else:
                f.write_bytes(flipped if how == "a bit flipped" else whole[:-1])
            error, pulled, _ = got = pull(f"{{name}}-{{k}}-{{how}}".replace(" ", "-"))
            check(f"{{name}}: {{f.relative_to(data)}} {{how}}: refused", bool(error) and str(f) in error and not pulled, got)
        f.write_bytes(whole)


damage("split", ("a bit flipped", "cut short", "missing"), files)
got = pull("restored")
check("the files put back: pulled", got == (None, True, ""), got)

manifest = data / "manifest.jsonl"
lines = [orjson.loads(line) for line in manifest.read_bytes().splitlines()]
for e in lines:
    e.pop("sha256", None)
manifest.write_bytes(b"".join(orjson.dumps(e) + b"\\n" for e in lines))
rows = dump.split_manifest().to_dicts()
error, pulled, out = got = pull("older")
check("a manifest without sha256s: pulled on its sizes, and says so",
      error is None and pulled and "sizes alone are checked" in out, got)
damage("older", ("cut short", "missing"), [f for f in files if f.suffix == ".parquet"])
sys.exit(1 if failed else 0)
"""


def main() -> None:
    from dumpslice import make

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
        d = Path(work) / "releases" / RELEASE / "dump"
        d.mkdir(parents=True)
        make(d / f"wikidata-{RELEASE}-all.json.bz2", sys.argv[1:])
        env = {**os.environ, "WIKIDATA_RELEASE": RELEASE, "HF_HUB_OFFLINE": "1"}
        env.pop("WIKIDATA_SCHOLAR", None)
        for code in (SPLIT, CHECK):
            p = subprocess.run([sys.executable, "-c", code.format(src=str(ROOT / "src"))], cwd=work, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if code is CHECK:
                print(p.stdout, end="")
            if p.returncode:
                sys.exit("FAILED" if code is CHECK else p.stdout[-3000:])
    print("all passed")


if __name__ == "__main__":
    main()
