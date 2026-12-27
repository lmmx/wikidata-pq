"""Declarative split/route/collect layout using Wend's released 0.6.1 public API.

Requires Python 3.14+ (PEP 750 t-strings) and ``wend>=0.6.1``. Kept separate from
``dump.py`` so Wikidata-PQ's Python 3.13 import path never parses or imports Wend.

This module uses only the public API shipped in the ``wend==0.6.1`` wheel:
- ``wend.schema.Tree`` (``File``, ``Dir``, ``validate``)
- ``wend.Lens`` (bidirectional routed <-> numbered path mapping)
- ``wend.Step`` and ``wend.effects.EffectGraph``
- ``wend.relate_runs`` (``Same``, ``Differ``)

It does NOT import ``wend._experimental``. See ``split_verify.py`` for the
experimental ``data_steps`` runtime verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wend import (
    Absent,
    Differ,
    Exists,
    File,
    Lens,
    P,
    Param,
    Same,
    Segment,
    Step,
    T,
    Writable,
    relate_runs,
)
from wend.effects import EffectGraph
from wend.schema import Dir as SchemaDir
from wend.schema import File as SchemaFile
from wend.schema import Report, Tree

BUILT: tuple[str, ...] = ("claims", "entities")
TERMS: tuple[str, ...] = ("labels", "descriptions", "aliases", "links")
TABLES: tuple[str, ...] = (*BUILT, *TERMS)
SETS: tuple[str, ...] = ("main", "scholar")

root = Param("root")
release = Param("release")
chunk = Param("chunk", type=int)
table = Segment("table", choices=TABLES)
ext = Param("ext", choices=frozenset(("parquet", "json")))
passing = Param("passing", choices=frozenset(("tmp", "json.tmp", "rowgroups")))
rows = Param("rows", type=int)
first = Param("first", type=int)
last = Param("last", type=int)
first_kind = Param("fk", choices=frozenset(("Q", "P")))
last_kind = Param("lk", choices=frozenset(("Q", "P")))
NUMBER: dict[str, Param] = {s: Param(f"{s}_number", type=int) for s in SETS}


class SplitSet(Tree):
    """Directory schema for one release set's ``data/`` directory.

    Matches the paths written and read by ``dump.py``, ``claims_build.py``,
    ``entities_build.py``, and ``partitioning/fused.py``.
    """

    routed = SchemaDir("routed", optional=True)
    routed_table_dir = SchemaDir(routed / table, many=True, optional=True)
    routed_part = SchemaFile(
        routed / T(t"chunk_{chunk}.parquet"), many=True, optional=True
    )
    routed_tables = SchemaFile(
        routed / table / T(t"chunk_{chunk}.{ext}"), many=True, optional=True
    )
    table_dir = SchemaDir(table, many=True, optional=True)
    numbered_part = SchemaFile(T(t"chunk_{chunk}.parquet"), many=True, optional=True)
    numbered_tables = SchemaFile(
        table / T(t"chunk_{chunk}.{ext}"), many=True, optional=True
    )
    manifest = SchemaFile("manifest.jsonl", optional=True)
    split_manifest = SchemaFile("manifest.split.jsonl", optional=True)
    route_log = SchemaFile("route.jsonl", optional=True)
    split_done = SchemaFile("split.done", optional=True)
    route_done = SchemaFile("route.done", optional=True)


class SetPaths:
    """Symbolic path expressions for one set (``main`` or ``scholar``).

    Maps directly onto ``releases/{release}/data`` and
    ``releases/{release}-scholar/data`` (and sibling ``claims_refs/``).
    """

    def __init__(self, name: str) -> None:
        if name not in SETS:
            raise ValueError(f"Unknown set {name!r}; expected one of {SETS}")
        self.name = name
        release_dir = T(t"{release}-scholar") if name == "scholar" else release
        work = P(root) / release_dir
        data = work / "data"
        routed = data / "routed"
        number = NUMBER[name]

        self.work = work
        self.data = data
        self.routed = routed

        part = routed / T(t"chunk_{chunk}.parquet")
        tables = routed / table / T(t"chunk_{chunk}.{ext}")
        self.part = part.ensures(File, Exists)
        self.tables = tables.ensures(File, Exists)

        # Transient files created and removed within a chunk write.
        self.part_tmp = (routed / T(t"chunk_{chunk}.tmp")).ensures(Absent)
        self.table_tmp = (routed / table / T(t"chunk_{chunk}.{passing}")).ensures(
            Absent
        )

        # Sidecar refs path omits chunk index (named by statement count and ID span).
        refs = T(t"{rows}-{first_kind}{first}-{last_kind}{last}.parquet")
        self.refs = (work / "claims_refs" / refs).ensures(File, Exists)

        # Collect/numbering move: routed chunk -> set-specific sequential number.
        self.taken = part.requires(File, Exists).ensures(Absent)
        self.taken_tables = tables.requires(File, Exists).ensures(Absent)
        self.placed = (data / T(t"chunk_{number}.parquet")).ensures(File, Exists)
        self.placed_tables = (data / table / T(t"chunk_{number}.{ext}")).ensures(
            File, Exists
        )
        self.manifest = (data / "manifest.jsonl").requires(Writable)

    def of(self, *names: str) -> dict[str, Any]:
        return {f"{self.name}_{n}": getattr(self, n) for n in names}


LAYOUT: dict[str, SetPaths] = {s: SetPaths(s) for s in SETS}
WRITE_PORTS: tuple[str, ...] = ("part", "tables", "part_tmp", "table_tmp", "refs")
COLLECT_PORTS: tuple[str, ...] = (
    "taken",
    "taken_tables",
    "placed",
    "placed_tables",
    "manifest",
)

WRITE_STEP = Step(
    **{k: e for s in SETS for k, e in LAYOUT[s].of(*WRITE_PORTS).items()}
)
COLLECT_STEP = Step(
    **{k: e for s in SETS for k, e in LAYOUT[s].of(*COLLECT_PORTS).items()}
)


def reported_tables(part_entry: dict[str, Any]) -> list[tuple[str, str]]:
    """Translate a per-set ``dump.write_chunk`` entry into ``(table, ext)`` pairs.

    Built tables (``claims``, ``entities``) report ``{table}_bytes`` when written.
    Term tables (``labels``, ``descriptions``, ``aliases``, ``links``) always write
    a JSON index when ``terms_bytes`` is present, and a Parquet file when its byte
    count is non-zero (matching ``partitioning.fused._write_index``).
    """
    out = [(t, "parquet") for t in BUILT if f"{t}_bytes" in part_entry]
    for t, size in part_entry.get("terms_bytes", {}).items():
        out.append((t, "json"))
        if size:
            out.append((t, "parquet"))
    return out


def validate_set_dir(data_dir: Path) -> Report:
    """Validate one release set's ``data/`` directory against ``SplitSet``."""
    return SplitSet(data_dir).validate()


def move_lenses(set_dir: Path, split_chunk: int, number: int) -> tuple[Lens, Lens]:
    """Bidirectional ``Lens`` pair mapping routed chunk paths to numbered paths.

    Returns ``(part_lens, table_lens)`` bound to ``set_dir``, ``split_chunk``,
    and ``number``. Both lenses are lossless for fixed chunk/number values and
    support ``.backward(...)`` to recover the routed origin path.
    """
    routed_part = P(set_dir) / "routed" / T(t"chunk_{split_chunk}.parquet")
    numbered_part = P(set_dir) / T(t"chunk_{number}.parquet")
    routed_table = P(set_dir) / "routed" / table / T(t"chunk_{split_chunk}.{ext}")
    numbered_table = P(set_dir) / table / T(t"chunk_{number}.{ext}")
    return Lens(routed_part, numbered_part), Lens(routed_table, numbered_table)


@dataclass(frozen=True)
class RelationSummary:
    """Summary of one pairwise ``wend.relate_runs`` query."""

    label: str
    port_a: str
    port_b: str
    same: str
    inside: str
    contains: str
    constraints: tuple[str, ...]
    example: str | None


def static_relations() -> list[RelationSummary]:
    """Evaluate key split/collect path relations using Wend 0.6.1 ``relate_runs``."""
    queries: list[tuple[str, str, str, Any, Any, tuple[Any, ...]]] = [
        (
            "write x write (different chunks): main part",
            "main_part",
            "main_part",
            LAYOUT["main"].part,
            LAYOUT["main"].part,
            (Same("root", "release"), Differ("chunk")),
        ),
        (
            "write x write (different chunks): main claims_refs",
            "main_refs",
            "main_refs",
            LAYOUT["main"].refs,
            LAYOUT["main"].refs,
            (Same("root", "release"), Differ("chunk")),
        ),
        (
            "write x write (different chunks + starting entity): main claims_refs",
            "main_refs",
            "main_refs",
            LAYOUT["main"].refs,
            LAYOUT["main"].refs,
            (Same("root", "release"), Differ("chunk"), Differ("first", "fk")),
        ),
        (
            "collect x collect (different chunks): main manifest",
            "main_manifest",
            "main_manifest",
            LAYOUT["main"].manifest,
            LAYOUT["main"].manifest,
            (Same("root", "release"), Differ("chunk")),
        ),
        (
            "collect x collect (different chunks + numbers): main manifest",
            "main_manifest",
            "main_manifest",
            LAYOUT["main"].manifest,
            LAYOUT["main"].manifest,
            (
                Same("root", "release"),
                Differ("chunk"),
                Differ("main_number"),
                Differ("scholar_number"),
            ),
        ),
        (
            "collect x collect (different chunks): main placed part",
            "main_placed",
            "main_placed",
            LAYOUT["main"].placed,
            LAYOUT["main"].placed,
            (Same("root", "release"), Differ("chunk")),
        ),
        (
            "collect x collect (different chunks + numbers): main placed part",
            "main_placed",
            "main_placed",
            LAYOUT["main"].placed,
            LAYOUT["main"].placed,
            (Same("root", "release"), Differ("chunk"), Differ("main_number")),
        ),
        (
            "write x collect (different chunks): main part vs taken",
            "main_part",
            "main_taken",
            LAYOUT["main"].part,
            LAYOUT["main"].taken,
            (Same("root", "release"), Differ("chunk")),
        ),
        (
            "write x collect (same chunk): main part vs taken",
            "main_part",
            "main_taken",
            LAYOUT["main"].part,
            LAYOUT["main"].taken,
            (Same("root", "release", "chunk"),),
        ),
    ]
    out: list[RelationSummary] = []
    for label, pa, pb, ea, eb, cs in queries:
        rel = relate_runs(ea, eb, *cs)
        ex = repr(rel.examples[0]) if rel.examples else None
        out.append(
            RelationSummary(
                label=label,
                port_a=pa,
                port_b=pb,
                same=rel.same,
                inside=rel.inside,
                contains=rel.contains,
                constraints=tuple(repr(c) for c in cs),
                example=ex,
            )
        )
    return out


def build_effect_graph(root_dir: Path, release_id: str, chunks: int) -> EffectGraph:
    """Build a concrete 0.6.1 ``EffectGraph`` for ``chunks`` write/collect pairs.

    ``table``, ``ext``, ``passing``, and ``claims_refs`` parameters stay unbound
    because only the data determines them; ``shared=False`` prevents treating an
    unbound parameter in one chunk as equal to another chunk's.
    """
    steps: dict[str, Step] = {}
    for c in range(chunks):
        env = {"root": root_dir, "release": release_id, "chunk": c}
        steps[f"write {c}"] = WRITE_STEP.bind(env)
        steps[f"collect {c}"] = COLLECT_STEP.bind(
            env | {"main_number": c, "scholar_number": c}
        )
    return EffectGraph(steps, shared=False, existing=[P(root_dir)])
