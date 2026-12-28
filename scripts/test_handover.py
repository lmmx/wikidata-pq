"""A chunk's files damaged on disk, their length the same, between the steps that make them
and their group's upload (handover.py), on a dump slice made of the chunk files given
(bench/dumpslice.py), the main set's run in processes of its own and no Hub
(test_overlap_restart.py's stand-in). The run is stopped, one file has a bit flipped, and
the run started again:

- stopped with a chunk pulled and not yet processed: each file the split wrote for it;
- stopped with the first group closed and not yet merged: each kind of file its chunks left
  for the close (processed files, their indexes, partition files);
- stopped with the group merged and not yet uploaded: a merged file of each table;

each refused by a message naming the file, with the group not recorded as past the stage
that found it (a merged file is found once uploaded to the build branch, and the recovery's
upload replaces it). And a chunk pulled, one of its files missing: refused; a group part
merged by a run from before the merged files' sha256s were recorded: uploaded. Then the recovery docs/reference/push.md gives
(Files changed on disk), after which the same files are uploaded and published, byte for
byte, as by a run never damaged. And each stop alone, nothing damaged: the same.

    .venv/bin/python scripts/test_handover.py chunk.parquet ...
"""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "scripts"))

import test_overlap_restart as T  # noqa: E402
from dumpslice import make  # noqa: E402

SET = Path("releases") / T.RELEASE

PULL = """
import sys
sys.path.insert(0, {src!r})
from wikidata import dump
from wikidata.config import STATE_DIR
from wikidata.main import _init_new
rows = dump.split_manifest().to_dicts()
_init_new(rows, STATE_DIR)
dump.check_chunk(0, STATE_DIR, rows[0])
"""


def run(root: Path, name: str = "main", kill=None) -> tuple[int, str]:
    """The set's run to its end (or its kill): its exit code and what it printed."""
    log = root / f"{name}.log"
    before = len(log.read_text()) if log.exists() else 0
    p = T.start(name, root, kill, follow=False)
    p.wait(600)
    return p.returncode, log.read_text()[before:]


def split(root: Path) -> None:
    if T.wait({"split": T.start("split", root)}, root)["split"]:
        raise SystemExit(f"FAIL: the split failed\n{(root / 'split.log').read_text()[-3000:]}")


def flip(f: Path) -> None:
    b = bytearray(f.read_bytes())
    b[len(b) // 3] ^= 1
    f.write_bytes(b)


def stages(root: Path) -> list[str]:
    path = root / SET / "state" / "groups.jsonl"
    return [json.loads(line)["stage"] for line in path.read_text().splitlines()] if path.exists() else []


def recover(root: Path) -> None:
    """docs/reference/push.md, Files changed on disk"""
    d = root / SET
    groups = d / "state" / "groups.jsonl"
    lines = [json.loads(line) for line in groups.read_text().splitlines()]
    last = lines[-1]
    groups.write_text("".join(json.dumps(r) + "\n" for r in lines if r["first"] != last["first"]))
    for c in range(last["first"], last["last"] + 1):
        (d / "state" / f"chunk_{c}.jsonl").unlink()
        for f in [*d.glob(f"results/*/chunk_{c}.*"), *d.glob(f"results/*/*/chunk_{c}.parquet")]:
            f.unlink()
    shutil.rmtree(d / "staging")
    for s in (SET, Path(f"{SET}-scholar")):
        shutil.rmtree(root / s / "data")
    split(root)


def main() -> None:
    failed = 0

    def check(what: str, ok: bool, got: object = "") -> None:
        nonlocal failed
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": {str(got)[-600:]}"), flush=True)
        failed += not ok

    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dump_slice = tmp / "slice.json.bz2"
        make(dump_slice, sys.argv[1:])
        base = tmp / "split"
        T.prepare(base, dump_slice)
        split(base)

        def finish(root: Path) -> dict:
            for name in ("main", "scholar"):
                code, out = run(root, name)
                if code:
                    raise SystemExit(f"FAIL: {name}'s run failed:\n{out[-3000:]}")
            return T.outcome(root)

        ref = tmp / "ref"
        shutil.copytree(base, ref)
        want = finish(ref)

        def same(root: Path) -> bool:
            got = finish(root)
            return all(got[n][k] == want[n][k] for n in want for k in ("uploaded", "published", "groups", "left"))

        stops = {"pulled": tmp / "pulled", "closed": tmp / "closed", "merged": tmp / "merged"}
        for root in stops.values():
            shutil.copytree(base, root)
        code = PULL.format(src=str(T.ROOT / "src"))
        subprocess.run([sys.executable, "-c", code], cwd=stops["pulled"], env=T.env("main", None, False), check=True)
        for stage in ("closed", "merged"):
            assert run(stops[stage], kill=(f"stage:{stage}", 1))[0] == 137
            assert stages(stops[stage]) == ["closed", "merged"][: 1 + (stage == "merged")]

        # Each stop's files: the first chunk's of each kind, or a merged file a table
        def files(stop: str) -> list[Path]:
            d = stops[stop] / SET
            if stop == "pulled":
                found = [*d.glob("data/chunk_0.parquet"), *d.glob("data/*/chunk_0.*")]
            elif stop == "closed":
                found = [*d.glob("results/*/chunk_0.*"), *d.glob("results/*/all/chunk_0.parquet")]
            else:
                found = [max(t.glob("*/chunks-*.parquet"), key=lambda p: p.stat().st_size)
                         for t in d.glob("staging/[a-z]*") if any(t.glob("*/chunks-*.parquet"))]
            return sorted(f.relative_to(stops[stop]) for f in found)

        cases = [(stop, f) for stop in stops for f in files(stop)]
        kinds = {stop: sum(s == stop for s, _ in cases) for stop in stops}
        check(f"files of every kind at each stop: {kinds}", kinds["pulled"] >= 11 and kinds["closed"] >= 11 and kinds["merged"] >= 6)

        def damaged(k: int) -> tuple[int, str, list[str]]:
            stop, f = cases[k]
            root = tmp / f"case-{k}"
            shutil.copytree(stops[stop], root)
            flip(root / f)
            code, out = run(root)
            got = code, out, stages(root)
            if f.parts[-2:] != keep[stop]:
                shutil.rmtree(root)
            return got

        # (a case of each kind of stop kept, to recover)
        keep = {stop: next(f for s, f in cases if s == stop and "labels" in f.parts).parts[-2:] for stop in ("closed", "merged")}
        keep["pulled"] = None
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(damaged, range(len(cases))))
        reached = {"pulled": [], "closed": ["closed"], "merged": ["closed", "merged", "pushed"]}
        for (stop, f), (code, out, got) in zip(cases, results):
            check(f"stopped once {stop}, {f.relative_to(SET)} damaged: refused",
                  code not in (0, 137) and str(f) in out.splitlines()[-1] and ("sha256 differs" in out or "sha256s differ" in out)
                  and got == reached[stop], (code, got, out))

        for k, (stop, f) in enumerate(cases):
            if f.parts[-2:] == keep[stop]:
                root = tmp / f"case-{k}"
                recover(root)
                check(f"stopped once {stop}, {f.relative_to(SET)} damaged, then recovered: the same files uploaded and published",
                      same(root))
        # A pulled chunk's file gone from data/, and not moved into results/
        root = tmp / "gone"
        shutil.copytree(stops["pulled"], root)
        (root / SET / "data" / "aliases" / "chunk_0.parquet").unlink()
        code, out = run(root)
        check("stopped once pulled, data/aliases/chunk_0.parquet missing: refused at the pull",
              code not in (0, 137) and "aliases/chunk_0.parquet is missing" in out, out)

        # A group whose claims were merged by a run that did not record their sha256
        root = tmp / "before"
        shutil.copytree(stops["closed"], root)
        d = root / SET
        staged = d / "staging" / "claims" / "all" / "chunks-00000-00000.parquet"
        staged.parent.mkdir(parents=True)
        shutil.copy(stops["merged"] / staged.relative_to(root), staged)
        (d / "results" / "claims" / "all" / "chunk_0.parquet").unlink()
        code, out = run(root)
        check("a group part merged before the sha256s were recorded: uploaded, and says so",
              code == 0 and "no sha256 recorded when 1 claims files were merged (all/chunks-00000-00000.parquet" in out, out)
        check("and the same files uploaded and published", same(root))

        for stop, root in stops.items():
            check(f"stopped once {stop}, nothing damaged, run again: the same files uploaded and published", same(root))
    if failed:
        sys.exit("FAILED")
    print("all passed")


if __name__ == "__main__":
    main()
