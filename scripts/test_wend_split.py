#!/usr/bin/env python3
"""Tests and benchmarks for Wikidata-PQ's Wend split/collect research branch.

Modes:
    --061-only    Test released wend==0.6.1 public API only (split_layout.py).
    (default)     Full suite including experimental data_steps verifier,
                  real dump.split() parity, stale-term-file bug detection,
                  crash/resume of _move_part, claims_refs boundary, and timings.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "20260101"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))


def _make_entity_lines(kinds: str, entities_per_chunk: int) -> list[bytes]:
    import orjson
    from dumpslice import entity_line

    out: list[bytes] = []
    for chunk_idx, kind in enumerate(kinds):
        for i in range(entities_per_chunk):
            ent_id = chunk_idx * entities_per_chunk + i + 1
            scholarly = kind == "s" or (kind in "bx" and i % 2 == 1)
            misfit = kind == "x" and i == 0
            target = "Q13442814" if scholarly else "Q5"
            value = {"entity-type": "item", "numeric-id": int(target[1:]), "id": target}
            snak = {
                "snaktype": None if misfit else "value",
                "property": "P31",
                "datatype": "wikibase-item",
                "datavalue": value,
                "datavalue_type": "wikibase-entityid",
            }
            claim = {
                "mainsnak": snak,
                "type": "statement",
                "id": f"Q{ent_id}$1",
                "rank": "normal",
            }
            own = {
                "type": "item",
                "pageid": ent_id,
                "ns": 0,
                "title": f"Q{ent_id}",
                "lastrevid": ent_id,
                "modified": "2026-01-01T00:00:00Z",
            }
            row = {
                "labels": {"en": f"n{ent_id}"},
                "descriptions": {"en": "d"},
                "aliases": {"en": ["a"]},
                "sitelinks": {},
                "claims": {"P31": [claim]},
                "entity": own,
            }
            out.append(
                entity_line(
                    {"id": f"Q{ent_id}", **{k: orjson.dumps(v).decode() for k, v in row.items()}}
                )
            )
    return out


def _write_dump_bz2(dst: Path, lines: list[bytes]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(dst, "wb") as fh:
        fh.write(b"[\n")
        for idx, line in enumerate(lines):
            if idx:
                fh.write(b",\n")
            fh.write(line)
        fh.write(b"\n]\n")


def _tree_hashes(work: Path) -> dict[str, str]:
    ignored = {"manifest.split.jsonl", "route.jsonl"}
    return {
        str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((work / "releases").rglob("*"))
        if p.is_file() and p.name not in ignored and p.parent.name != "dump"
    }


def _run_py(code: str, cwd: Path, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "WIKIDATA_RELEASE": RELEASE,
        "HF_HUB_OFFLINE": "1",
        **(env_extra or {}),
    }
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True)


def test_061_public_api() -> dict[str, object]:
    from wikidata.split_layout import (
        SplitSet,
        build_effect_graph,
        move_lenses,
        static_relations,
        validate_set_dir,
    )

    rels = {r.label: r for r in static_relations()}
    assert rels["write x write (different chunks): main part"].same == "never"
    assert rels["write x write (different chunks): main claims_refs"].same == "sometimes"
    assert rels["write x write (different chunks + starting entity): main claims_refs"].same == "never"
    assert rels["collect x collect (different chunks): main manifest"].same == "always"
    assert rels["collect x collect (different chunks + numbers): main manifest"].same == "always"
    assert rels["collect x collect (different chunks): main placed part"].same == "sometimes"
    assert rels["collect x collect (different chunks + numbers): main placed part"].same == "never"
    assert rels["write x collect (different chunks): main part vs taken"].same == "never"
    assert rels["write x collect (same chunk): main part vs taken"].same == "always"

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "releases" / RELEASE / "data"
        (data / "routed" / "claims").mkdir(parents=True)
        (data / "routed" / "chunk_3.parquet").write_bytes(b"p")
        (data / "routed" / "claims" / "chunk_3.parquet").write_bytes(b"c")
        (data / "manifest.jsonl").write_text("")
        ok_report = validate_set_dir(data)
        assert ok_report.ok, str(ok_report)

        # Lens forward/backward roundtrip
        part_lens, table_lens = move_lenses(data, split_chunk=3, number=0)
        assert part_lens.lossless and table_lens.lossless
        dst_part = part_lens(data / "routed" / "chunk_3.parquet")
        assert dst_part == data / "chunk_0.parquet"
        assert part_lens.backward(dst_part) == data / "routed" / "chunk_3.parquet"
        dst_tbl = table_lens(data / "routed" / "claims" / "chunk_3.parquet")
        assert dst_tbl == data / "claims" / "chunk_0.parquet"
        assert table_lens.backward(dst_tbl) == data / "routed" / "claims" / "chunk_3.parquet"

        # Dirty tree: stray .tmp and unknown file must both be flagged
        (data / "routed" / "chunk_3.tmp").write_bytes(b"tmp")
        (data / "routed" / "unexpected.bin").write_bytes(b"bad")
        bad_report = validate_set_dir(data)
        assert not bad_report.ok
        assert any("chunk_3.tmp" in str(p) for p in bad_report.problems), str(bad_report)
        assert any("unexpected.bin" in str(p) for p in bad_report.problems), str(bad_report)

        # Glob discovery vs regex/pathlib on 100-chunk tree
        disc_root = Path(tmp) / "disc"
        disc_root.mkdir()
        for c in range(100):
            (disc_root / f"chunk_{c}.parquet").write_bytes(b"x")
        t0 = time.perf_counter()
        for _ in range(10):
            found_wend = sorted(m["chunk"] for m in SplitSet(disc_root).numbered_part.glob())
        wend_ms = (time.perf_counter() - t0) * 1000 / 10
        assert found_wend == list(range(100))

        pat = re.compile(r"^chunk_(\d+)\.parquet$")
        t0 = time.perf_counter()
        for _ in range(10):
            found_pl = sorted(
                int(m.group(1))
                for p in disc_root.glob("chunk_*.parquet")
                if (m := pat.match(p.name))
            )
        pl_ms = (time.perf_counter() - t0) * 1000 / 10
        assert found_pl == list(range(100))

        t0 = time.perf_counter()
        val_report = validate_set_dir(disc_root)
        val_ms = (time.perf_counter() - t0) * 1000
        assert val_report.ok, str(val_report)

    # EffectGraph scaling benchmark (each chunk adds 2 steps x 10 ports = 20 ports)
    eg_times: dict[int, float] = {}
    for n in (2, 4, 8):
        t0 = time.perf_counter()
        g = build_effect_graph(Path("/releases"), RELEASE, chunks=n)
        eg_times[n] = (time.perf_counter() - t0) * 1000
        assert len(g.steps) == 2 * n

    t0 = time.perf_counter()
    for _ in range(10):
        static_relations()
    rel_ms = (time.perf_counter() - t0) * 1000 / 10

    print(
        f"[PASS] 0.6.1 public API: 9 relate_runs checks, Tree.validate ok/bad, Lens roundtrip, "
        f"glob={wend_ms:.2f}ms vs pathlib={pl_ms:.2f}ms (100 files), validate={val_ms:.2f}ms, "
        f"relate_runs(9)={rel_ms:.2f}ms, EffectGraph={eg_times}",
        flush=True,
    )
    return {
        "glob_wend_ms": round(wend_ms, 3),
        "glob_pathlib_ms": round(pl_ms, 3),
        "validate_100_ms": round(val_ms, 3),
        "relate_runs_9_ms": round(rel_ms, 3),
        "effect_graph_ms": {str(k): round(v, 2) for k, v in eg_times.items()},
    }


def test_experimental_missing_error() -> None:
    try:
        import wend._experimental.data_steps  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError("Expected wend._experimental.data_steps to be absent in 0.6.1 wheel")
    try:
        import wikidata.split_verify  # noqa: F401
    except ImportError as exc:
        assert "wheel excludes wend._experimental" in str(exc)
        print(f"[PASS] split_verify fails cleanly against released 0.6.1 wheel: {exc}")
        return
    raise AssertionError("Expected ImportError when importing split_verify without _experimental")


def test_end_to_end_parity() -> None:
    lines = _make_entity_lines("bmxs", entities_per_chunk=20)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dump_file = tmp_path / "slice.json.bz2"
        _write_dump_bz2(dump_file, lines)
        code = (
            f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
            "from wikidata import dump; dump.CHUNK_ENTITIES = 20; dump.split(workers=2)"
        )
        base = tmp_path / "base"
        wend = tmp_path / "wend"
        for d, flag in ((base, "0"), (wend, "1")):
            dst = d / "releases" / RELEASE / "dump" / f"wikidata-{RELEASE}-all.json.bz2"
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(dump_file, dst)
            p = _run_py(code, d, {"WIKIDATA_WEND_CHECK": flag, "WIKIDATA_SPLIT_TERMS": "built"})
            assert p.returncode == 0, f"wend={flag} failed:\n{p.stdout}\n{p.stderr}"
        base_hashes = _tree_hashes(base)
        wend_hashes = _tree_hashes(wend)
        assert base_hashes == wend_hashes, (
            f"parity mismatch: only_base={base_hashes.keys() - wend_hashes.keys()} "
            f"only_wend={wend_hashes.keys() - base_hashes.keys()}"
        )
        print(f"[PASS] end-to-end dump.split() byte-for-byte parity ({len(base_hashes)} files)")


def test_all_16_reruns_and_claims_refs_boundary() -> None:
    from wikidata.split_verify import SplitVerifier

    code = f"""
import itertools, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'src')!r})
sys.path.insert(0, {str(ROOT / 'bench')!r})
from wikidata import dump
from wikidata.split_verify import SplitVerifier
import orjson
from dumpslice import entity_line

def make_lines(chunk, kind):
    out = []
    for i in range(4):
        eid = chunk * 4 + i + 1
        sc = kind == "s" or (kind in "bx" and i % 2 == 1)
        mf = kind == "x" and i == 0
        tgt = "Q13442814" if sc else "Q5"
        snak = {{"snaktype": None if mf else "value", "property": "P31", "datatype": "wikibase-item",
                 "datavalue": {{"entity-type": "item", "numeric-id": int(tgt[1:]), "id": tgt}},
                 "datavalue_type": "wikibase-entityid"}}
        row = {{"labels": {{"en": f"n{{eid}}"}}, "descriptions": {{"en": "d"}}, "aliases": {{"en": ["a"]}},
                "sitelinks": {{}}, "claims": {{"P31": [{{"mainsnak": snak, "type": "statement", "id": f"Q{{eid}}$1", "rank": "normal"}}]}},
                "entity": {{"type": "item", "pageid": eid, "ns": 0, "title": f"Q{{eid}}", "lastrevid": eid, "modified": "2026-01-01T00:00:00Z"}}}}
        out.append(entity_line({{"id": f"Q{{eid}}", **{{k: orjson.dumps(v).decode() for k, v in row.items()}}}}))
    return out

unsearched = set()
for a, b in itertools.product("msbx", repeat=2):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "releases"
        sets = {{"main": root / "{RELEASE}" / "data", "scholar": root / "{RELEASE}-scholar" / "data"}}
        for d in sets.values():
            (d / "routed").mkdir(parents=True, exist_ok=True)
        v = SplitVerifier.for_release("{RELEASE}", sets)
        v.write_chunk(3, make_lines(3, a), sets["main"], sets["scholar"], dump.write_chunk)
        v.write_chunk(3, make_lines(3, b), sets["main"], sets["scholar"], dump.write_chunk)
        unsearched.update(v.receipt_summary(3)["unsearched"])
assert "main_refs" in unsearched and "scholar_refs" in unsearched, unsearched
print("OK", sorted(unsearched))
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = _run_py(code, Path(tmp), {"WIKIDATA_SPLIT_TERMS": "built"})
        assert p.returncode == 0, f"{p.stdout}\n{p.stderr}"
        print(f"[PASS] 16 rerun transitions (msbx x msbx) sealed; claims_refs confirmed unsearched: {p.stdout.strip()}")


def test_real_stale_terms_bug_caught() -> None:
    """Reproduce real bug in dump.py + partitioning/fused.py:

    Chunk written with WIKIDATA_SPLIT_TERMS=built, interrupted before its manifest
    line, then rerun with WIKIDATA_SPLIT_TERMS=json. fused.write_one_file returns
    early before unlinking prior routed/{table}/chunk_N.{parquet,json} files, and
    dump.route_parts only unlinks claims_dst and entities_dst on failure.
    Unverified dump._move_part silently promotes the stale term files into the
    numbered output directory; Wend SplitVerifier refuses to seal the rerun.
    """
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'src')!r})
sys.path.insert(0, {str(ROOT / 'bench')!r})
import orjson
from dumpslice import entity_line
from wikidata import dump
from wikidata.split_verify import SplitVerifier

def make_lines(chunk):
    out = []
    for i in range(4):
        eid = chunk * 4 + i + 1
        tgt = "Q5"
        snak = {{"snaktype": "value", "property": "P31", "datatype": "wikibase-item",
                 "datavalue": {{"entity-type": "item", "numeric-id": 5, "id": tgt}},
                 "datavalue_type": "wikibase-entityid"}}
        row = {{"labels": {{"en": f"n{{eid}}"}}, "descriptions": {{"en": "d"}}, "aliases": {{"en": ["a"]}},
                "sitelinks": {{}}, "claims": {{"P31": [{{"mainsnak": snak, "type": "statement", "id": f"Q{{eid}}$1", "rank": "normal"}}]}},
                "entity": {{"type": "item", "pageid": eid, "ns": 0, "title": f"Q{{eid}}", "lastrevid": eid, "modified": "2026-01-01T00:00:00Z"}}}}
        out.append(entity_line({{"id": f"Q{{eid}}", **{{k: orjson.dumps(v).decode() for k, v in row.items()}}}}))
    return out

mode = sys.argv[1]
root = Path("releases").resolve()
sets = {{"main": root / "{RELEASE}" / "data", "scholar": root / "{RELEASE}-scholar" / "data"}}
for d in sets.values():
    (d / "routed").mkdir(parents=True, exist_ok=True)
if mode == "first_built":
    entry = dump.write_chunk(0, make_lines(0), sets["main"], sets["scholar"])
    assert "terms_bytes" in entry["main"]
    print("WROTE_BUILT", sorted(str(p.relative_to(root)) for p in (sets["main"] / "routed").rglob("*") if p.is_file()))
elif mode == "rerun_json_unverified":
    entry = dump.write_chunk(0, make_lines(0), sets["main"], sets["scholar"])
    assert "terms_json" in entry["main"] and "terms_bytes" not in entry["main"]
    dump._move_part(sets["main"], {{"chunk": 0, "split_chunk": 0, "file": "chunk_0.parquet"}})
    promoted = sorted(str(p.relative_to(sets["main"])) for p in (sets["main"] / "labels").glob("*"))
    print("SILENTLY_PROMOTED", promoted, "manifest_terms_json=" + repr(entry["main"]["terms_json"]))
elif mode == "rerun_json_wend":
    v = SplitVerifier.for_release("{RELEASE}", sets)
    try:
        v.write_chunk(0, make_lines(0), sets["main"], sets["scholar"], dump.write_chunk)
    except Exception as exc:
        print("WEND_CAUGHT", type(exc).__name__, exc)
        sys.exit(42)
    sys.exit(1)
"""
    with tempfile.TemporaryDirectory() as tmp:
        d_unv = Path(tmp) / "unverified"
        d_wend = Path(tmp) / "wend"
        for d in (d_unv, d_wend):
            p1 = subprocess.run(
                [sys.executable, "-c", code, "first_built"],
                cwd=d if d.exists() else (d.mkdir() or d),
                env={**os.environ, "WIKIDATA_RELEASE": RELEASE, "WIKIDATA_SPLIT_TERMS": "built", "HF_HUB_OFFLINE": "1"},
                capture_output=True, text=True,
            )
            assert p1.returncode == 0, f"{p1.stdout}\n{p1.stderr}"

        p_bad = subprocess.run(
            [sys.executable, "-c", code, "rerun_json_unverified"],
            cwd=d_unv,
            env={**os.environ, "WIKIDATA_RELEASE": RELEASE, "WIKIDATA_SPLIT_TERMS": "json", "HF_HUB_OFFLINE": "1"},
            capture_output=True, text=True,
        )
        assert p_bad.returncode == 0 and "SILENTLY_PROMOTED ['labels/chunk_0.json', 'labels/chunk_0.parquet']" in p_bad.stdout, (
            f"Expected silent stale promotion, got: {p_bad.stdout}\n{p_bad.stderr}"
        )

        p_caught = subprocess.run(
            [sys.executable, "-c", code, "rerun_json_wend"],
            cwd=d_wend,
            env={**os.environ, "WIKIDATA_RELEASE": RELEASE, "WIKIDATA_SPLIT_TERMS": "json", "HF_HUB_OFFLINE": "1"},
            capture_output=True, text=True,
        )
        assert p_caught.returncode == 42 and "PathExistsError" in p_caught.stdout, (
            f"Expected Wend to catch stale term files, got rc={p_caught.returncode}: {p_caught.stdout}\n{p_caught.stderr}"
        )
        print(f"[PASS] real stale-term-file bug reproduced & caught:")
        print(f"       unverified: {p_bad.stdout.strip()}")
        print(f"       wend:       {p_caught.stdout.strip()}")


def test_interrupted_move_retry_and_stray_tmp() -> None:
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'src')!r})
sys.path.insert(0, {str(ROOT / 'bench')!r})
import orjson
from dumpslice import entity_line
from wikidata import dump
from wikidata.split_verify import SplitVerifier

def make_lines(chunk):
    out = []
    for i in range(4):
        eid = chunk * 4 + i + 1
        tgt = "Q13442814" if i % 2 == 1 else "Q5"
        snak = {{"snaktype": "value", "property": "P31", "datatype": "wikibase-item",
                 "datavalue": {{"entity-type": "item", "numeric-id": int(tgt[1:]), "id": tgt}},
                 "datavalue_type": "wikibase-entityid"}}
        row = {{"labels": {{"en": f"n{{eid}}"}}, "descriptions": {{"en": "d"}}, "aliases": {{"en": ["a"]}},
                "sitelinks": {{}}, "claims": {{"P31": [{{"mainsnak": snak, "type": "statement", "id": f"Q{{eid}}$1", "rank": "normal"}}]}},
                "entity": {{"type": "item", "pageid": eid, "ns": 0, "title": f"Q{{eid}}", "lastrevid": eid, "modified": "2026-01-01T00:00:00Z"}}}}
        out.append(entity_line({{"id": f"Q{{eid}}", **{{k: orjson.dumps(v).decode() for k, v in row.items()}}}}))
    return out

root = Path("releases").resolve()
sets = {{"main": root / "{RELEASE}" / "data", "scholar": root / "{RELEASE}-scholar" / "data"}}
for d in sets.values():
    (d / "routed").mkdir(parents=True, exist_ok=True)
v = SplitVerifier.for_release("{RELEASE}", sets)
entry = v.write_chunk(0, make_lines(0), sets["main"], sets["scholar"], dump.write_chunk)
written_whole = v.verify_written_whole("main", [0])
assert len(written_whole) == 1, written_whole

# Stop move after moving claims/chunk_0.parquet
orig_replace = Path.replace
def stop_mid_move(self, target):
    res = orig_replace(self, target)
    if self.parent.name == "claims" and self.parent.parent.name == "routed":
        raise RuntimeError("simulated interruption after claims move")
    return res

targets = [(s, sets[s], dump._set_entry(0, 0, entry[s])) for s in ("main", "scholar")]
def append_noop(name, set_dir, set_entry):
    with (set_dir / "manifest.jsonl").open("ab") as fh:
        fh.write(orjson.dumps(set_entry) + b"\\n")

Path.replace = stop_mid_move
try:
    v.collect_chunk(0, entry, targets, dump._move_part, append_noop)
    raise AssertionError("expected interruption")
except RuntimeError as exc:
    assert "simulated interruption" in str(exc)
finally:
    Path.replace = orig_replace

# Retry completes via run.keep(...)
from wikidata.split_layout import LAYOUT
from wend._experimental.data_steps import Produced, UnsettledError, Unverified
receipt = v.collect_chunk(0, entry, targets, dump._move_part, append_noop)
placed = receipt.named(LAYOUT["main"].placed)
assert len(placed) == 1 and isinstance(placed[0], Produced), placed
placed_tables = {{o.bindings["table"]: o for o in receipt.named(LAYOUT["main"].placed_tables)}}
# main_placed_tables is unowned (open main_number), so entry did not snapshot it:
# keeping claims yields Unverified rather than Retained.
assert isinstance(placed_tables["claims"], Unverified), placed_tables
assert "to be kept" in placed_tables["claims"].why, placed_tables["claims"]
assert isinstance(placed_tables["entities"], Produced), placed_tables

# main_placed uses open param main_number (not key), so gather must refuse it as unsearched
assert "main_placed" in receipt.unsearched
try:
    v.verify_whole("main", [0])
    raise AssertionError("expected UnsettledError for unowned main_placed")
except UnsettledError as exc:
    assert "main_placed" in str(exc), exc

# Stray .tmp left by a chunk write is refused at exit
def write_with_stray_tmp(idx, lines, data_dir, scholar_dir):
    e = dump.write_chunk(idx, lines, data_dir, scholar_dir)
    (data_dir / "routed" / f"chunk_{{idx}}.tmp").write_bytes(b"stray")
    return e
try:
    v.write_chunk(1, make_lines(1), sets["main"], sets["scholar"], write_with_stray_tmp)
    raise AssertionError("expected PathExistsError on stray .tmp")
except Exception as exc:
    assert type(exc).__name__ == "PathExistsError", (type(exc), exc)
print("OK", type(receipt).__name__, "unverified_kept_claims", "gather_refused_unowned", "caught_stray_tmp")
"""
    with tempfile.TemporaryDirectory() as tmp:
        p = _run_py(code, Path(tmp), {"WIKIDATA_SPLIT_TERMS": "built"})
        assert p.returncode == 0, f"{p.stdout}\n{p.stderr}"
        print(f"[PASS] interrupted _move_part retry (run.keep + Whole) and stray .tmp check: {p.stdout.strip()}")


def benchmark_overhead(rounds: int = 6) -> dict[str, object]:
    """Paired alternating wall-time benchmarks of real dump.split() with/without Wend."""
    scenarios = [
        ("20x50", "bmxs" * 5, 50),
        ("4x500", "bmxs", 500),
    ]
    results: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for label, kinds, per_chunk in scenarios:
            lines = _make_entity_lines(kinds, per_chunk)
            dump_file = tmp_path / f"{label}.json.bz2"
            _write_dump_bz2(dump_file, lines)
            code = (
                f"import sys, time; sys.path.insert(0, {str(ROOT / 'src')!r}); "
                f"from wikidata import dump; dump.CHUNK_ENTITIES = {per_chunk}; "
                "t0 = time.perf_counter(); dump.split(workers=2); "
                "print(f'ELAPSED={time.perf_counter() - t0:.6f}')"
            )
            base_times: list[float] = []
            wend_times: list[float] = []
            for r in range(rounds):
                order = (False, True) if r % 2 == 0 else (True, False)
                for flag in order:
                    run_dir = tmp_path / f"{label}-r{r}-w{int(flag)}"
                    dst = run_dir / "releases" / RELEASE / "dump" / f"wikidata-{RELEASE}-all.json.bz2"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(dump_file, dst)
                    p = _run_py(code, run_dir, {"WIKIDATA_WEND_CHECK": "1" if flag else "0", "WIKIDATA_SPLIT_TERMS": "built"})
                    assert p.returncode == 0, f"{label} r{r} w{flag}:\n{p.stdout}\n{p.stderr}"
                    m = re.search(r"ELAPSED=([0-9.]+)", p.stdout)
                    assert m, p.stdout
                    elapsed = float(m.group(1))
                    (wend_times if flag else base_times).append(elapsed)
            ratios = [w / b for b, w in zip(base_times, wend_times)]
            delta_ms = [(w - b) * 1000 for b, w in zip(base_times, wend_times)]
            n_chunks = len(kinds)
            results[label] = {
                "chunks": n_chunks,
                "entities_per_chunk": per_chunk,
                "rounds": rounds,
                "base_median_ms": round(statistics.median(base_times) * 1000, 1),
                "wend_median_ms": round(statistics.median(wend_times) * 1000, 1),
                "delta_median_ms": round(statistics.median(delta_ms), 1),
                "delta_per_chunk_ms": round(statistics.median(delta_ms) / n_chunks, 2),
                "ratio_median": round(statistics.median(ratios), 3),
                "ratio_min": round(min(ratios), 3),
                "ratio_max": round(max(ratios), 3),
            }
            print(f"[BENCH] {label}: {json.dumps(results[label])}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--061-only", action="store_true", dest="only_061")
    parser.add_argument("--bench-rounds", type=int, default=6)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    summary: dict[str, object] = {}
    summary["public_061"] = test_061_public_api()
    if args.only_061:
        test_experimental_missing_error()
    else:
        test_end_to_end_parity()
        test_all_16_reruns_and_claims_refs_boundary()
        test_real_stale_terms_bug_caught()
        test_interrupted_move_retry_and_stray_tmp()
        summary["bench"] = benchmark_overhead(rounds=args.bench_rounds)
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
