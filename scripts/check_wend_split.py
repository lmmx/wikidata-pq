#!/usr/bin/env python3
"""Developer CLI for checking Wikidata-PQ's split/collect layout with Wend.

Requires Python 3.14+ and ``wend>=0.6.1`` (released wheel for ``plan`` and
``validate``; source checkout with ``wend._experimental.data_steps`` on
``PYTHONPATH`` for ``verify`` and the experimental section of ``plan``).

Examples:
    python scripts/check_wend_split.py plan
    python scripts/check_wend_split.py validate releases/20260928/data
    python scripts/check_wend_split.py verify
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _make_entity_lines(kinds: str, entities_per_chunk: int) -> list[bytes]:
    sys.path.insert(0, str(ROOT / "bench"))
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


def cmd_plan(_args: argparse.Namespace) -> int:
    from wikidata.split_layout import build_effect_graph, static_relations

    print("=== Released Wend 0.6.1: relate_runs ===")
    for rel in static_relations():
        ex = f" example={rel.example}" if rel.example else ""
        print(
            f"  {rel.label}:\n"
            f"    same={rel.same} inside={rel.inside} contains={rel.contains}{ex}"
        )

    print("\n=== Released Wend 0.6.1: EffectGraph (4 chunks) ===")
    graph = build_effect_graph(Path("/releases"), "20260101", chunks=4)
    stages = graph.stages()
    stage_desc = f"{len(stages)}" if stages is not None else "None (conflicts prevent ordering)"
    print(f"  steps={len(graph.steps)} conflicts={len(graph.conflicts)} stages={stage_desc}")
    if graph.conflicts:
        sample = sorted({(c.first.step, c.first.name, c.second.step, c.second.name, c.certainty) for c in graph.conflicts})[:3]
        for s in sample:
            print(f"    sample conflict: {s[0]}.{s[1]} x {s[2]}.{s[3]} ({s[4]})")

    print("\n=== Experimental wend._experimental.data_steps: Runs ===")
    try:
        from wikidata.split_verify import static_plan
    except ImportError as exc:
        print(f"  unavailable ({exc})")
        return 0
    for entry in static_plan():
        links = "; ".join(entry.links) or "apart"
        assumed = f" assuming={list(entry.assumptions)}" if entry.assumptions else ""
        print(f"  {entry.label}: {links}{assumed}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from wikidata.split_layout import validate_set_dir

    target = Path(args.data_dir)
    report = validate_set_dir(target)
    print(report)
    return 0 if report.ok else 1


def _run_split_subprocess(work: Path, dump_file: Path, release: str, chunk_entities: int, wend_check: bool) -> dict[str, str]:
    dst = work / "releases" / release / "dump" / f"wikidata-{release}-all.json.bz2"
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(dump_file, dst)
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
        f"from wikidata import dump; dump.CHUNK_ENTITIES = {chunk_entities}; dump.split(workers=2)"
    )
    env = {
        **os.environ,
        "WIKIDATA_RELEASE": release,
        "WIKIDATA_SPLIT_TERMS": "built",
        "WIKIDATA_SPLIT_CLAIMS": "built",
        "WIKIDATA_SPLIT_ENTITIES": "built",
        "HF_HUB_OFFLINE": "1",
        "WIKIDATA_WEND_CHECK": "1" if wend_check else "0",
    }
    proc = subprocess.run([sys.executable, "-c", code], cwd=work, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"split failed (wend_check={wend_check}):\n{proc.stdout}\n{proc.stderr}")
    ignored = {"manifest.split.jsonl", "route.jsonl"}
    return {
        str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((work / "releases").rglob("*"))
        if p.is_file() and p.name not in ignored and p.parent.name != "dump"
    }


def cmd_verify(args: argparse.Namespace) -> int:
    # Ensure experimental API is importable before spawning subprocesses.
    from wikidata.split_verify import SplitVerifier  # noqa: F401

    release = args.release
    kinds = args.kinds
    per_chunk = args.entities_per_chunk
    lines = _make_entity_lines(kinds, per_chunk)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dump_file = tmp_path / "slice.json.bz2"
        _write_dump_bz2(dump_file, lines)

        base_dir = tmp_path / "base"
        wend_dir = tmp_path / "wend"
        base_tree = _run_split_subprocess(base_dir, dump_file, release, per_chunk, wend_check=False)
        wend_tree = _run_split_subprocess(wend_dir, dump_file, release, per_chunk, wend_check=True)
        if base_tree != wend_tree:
            only_base = sorted(base_tree.keys() - wend_tree.keys())
            only_wend = sorted(wend_tree.keys() - base_tree.keys())
            differ = sorted(k for k in base_tree.keys() & wend_tree.keys() if base_tree[k] != wend_tree[k])
            print(f"PARITY MISMATCH: only_base={only_base} only_wend={only_wend} differ={differ}", file=sys.stderr)
            return 1
        print(f"Parity OK: {len(base_tree)} files match byte-for-byte (kinds={kinds!r}, {per_chunk} entities/chunk)")

        from wikidata.split_layout import validate_set_dir

        for set_dir in (wend_dir / "releases" / release / "data", wend_dir / "releases" / f"{release}-scholar" / "data"):
            report = validate_set_dir(set_dir)
            print(f"Validate {set_dir.parent.name}/data: ok={report.ok} ({len(report.problems)} problems)")
            if not report.ok:
                print(report)
                return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="Run static path analysis (zero filesystem I/O)")
    p_val = sub.add_parser("validate", help="Validate a release set data directory")
    p_val.add_argument("data_dir", help="Path to releases/<release>/data or releases/<release>-scholar/data")
    p_ver = sub.add_parser("verify", help="Run synthetic split parity check with WIKIDATA_WEND_CHECK=1")
    p_ver.add_argument("--release", default="20260101")
    p_ver.add_argument("--kinds", default="bmxs")
    p_ver.add_argument("--entities-per-chunk", type=int, default=20)
    args = parser.parse_args()
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "validate":
        return cmd_validate(args)
    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
