"""Runtime split/collect verifier using Wend's experimental ``data_steps`` API.

Requires Python 3.14+ and a source checkout of ``lmmx/wend`` providing
``wend._experimental.data_steps`` (tested at ``7cbd42d87813b1e782edd5a4eebe022a54815421``).
The released ``wend==0.6.1`` wheel excludes ``wend._experimental``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    from wend._experimental.data_steps import (
        Crossings,
        History,
        Produced,
        Receipt,
        Run,
        Runs,
        UnsettledError,
        Whole,
    )
except ModuleNotFoundError as exc:
    raise ImportError(
        "wend._experimental.data_steps is not available. The released wend==0.6.1 "
        "wheel excludes wend._experimental; run with PYTHONPATH=<wend>/src from "
        "lmmx/wend@7cbd42d87813b1e782edd5a4eebe022a54815421."
    ) from exc

from wend import Differ

from .split_layout import (
    COLLECT_STEP,
    LAYOUT,
    NUMBER,
    SETS,
    WRITE_STEP,
    reported_tables,
)

WRITE_RUNS = Runs(
    WRITE_STEP,
    key=["chunk"],
    open=["table", "ext", "passing", "rows", "first", "last", "fk", "lk"],
    optional=[f"{s}_part" for s in SETS],
)
COLLECT_RUNS = Runs(
    COLLECT_STEP,
    key=["chunk"],
    open=["table", "ext", *(n.name for n in NUMBER.values())],
    optional=[f"{s}_taken" for s in SETS],
)

type WriteChunkFn = Callable[[int, Any, Path, Path], dict[str, Any]]
type MoveFn = Callable[[Path, dict[str, Any]], None]
type AppendManifestFn = Callable[[str, Path, dict[str, Any]], None]


def require_produced(outcome: Produced[Literal["file", "exists"]]) -> Path:
    """Type-checked accessor requiring a ``Produced`` outcome."""
    return outcome.path


def require_whole(whole: Whole[Literal["file", "exists"]]) -> tuple[Path, ...]:
    """Type-checked accessor requiring a ``Whole`` collection of outcomes."""
    return tuple(o.path for o in whole)


@dataclass(frozen=True)
class PlanEntry:
    label: str
    links: tuple[str, ...]
    assumptions: tuple[str, ...]


def static_plan() -> list[PlanEntry]:
    """Compute static ``Runs.crossings`` and ``Runs.retry`` results."""
    starts = Differ("first", "fk")
    counts = [Differ(n.name) for n in NUMBER.values()]
    cases: list[tuple[str, Crossings]] = [
        ("two chunks written", WRITE_RUNS.crossings()),
        (
            "two chunks written (assuming different starting entity)",
            WRITE_RUNS.crossings(assuming=[starts]),
        ),
        ("two chunks moved", COLLECT_RUNS.crossings()),
        (
            "two chunks moved (assuming different numbers)",
            COLLECT_RUNS.crossings(assuming=counts),
        ),
        (
            "one written, another moved",
            WRITE_RUNS.crossings(COLLECT_RUNS, Differ("chunk")),
        ),
        ("interrupted move retried", COLLECT_RUNS.retry()),
    ]
    out: list[PlanEntry] = []
    for label, c in cases:
        links = tuple(sorted({f"{x.kind}: {x.first}, {x.second} ({x.certainty})" for x in c.links}))
        assumptions = tuple(sorted(a for a in c.assumptions if a.startswith("Differ")))
        out.append(PlanEntry(label=label, links=links, assumptions=assumptions))
    return out


class SplitVerifier:
    """Verifies ``dump.write_chunk`` and ``dump._Numbering`` against disk.

    ``History`` tracks runs in memory for a single process and uses an internal
    lock. ``_lock`` here guards ``written`` and ``collected`` receipt maps while
    leaving ``write_chunk`` compute/I/O fully concurrent across worker threads.
    """

    def __init__(self, root: Path, release: str) -> None:
        self.root = root.resolve()
        self.release = release
        self.history = History()
        self._lock = threading.Lock()
        self.written: dict[int, Receipt] = {}
        self.collected: dict[int, Receipt] = {}

    @classmethod
    def for_release(cls, release: str, sets: dict[str, Path]) -> SplitVerifier:
        """Build a verifier rooted at the parent of ``releases/{release}/data``."""
        main_data = sets["main"].resolve()
        root = main_data.parents[1]
        expected_main = root / release / "data"
        expected_scholar = root / f"{release}-scholar" / "data"
        if main_data != expected_main or sets["scholar"].resolve() != expected_scholar:
            raise ValueError(
                f"Expected set directories {expected_main} and {expected_scholar}, "
                f"got {sets['main']} and {sets['scholar']}"
            )
        return cls(root=root, release=release)

    def _base_env(self, chunk_idx: int) -> dict[str, Any]:
        return {"root": self.root, "release": self.release, "chunk": chunk_idx}

    def write_chunk(
        self,
        index: int,
        lines: Any,
        data_dir: Path,
        scholar_dir: Path,
        write_fn: WriteChunkFn,
    ) -> dict[str, Any]:
        """Run ``write_fn`` inside a ``WRITE_RUNS`` scope and seal its receipt."""
        with WRITE_RUNS.enter(
            self._base_env(index), history=self.history
        ) as run:
            entry = write_fn(index, lines, data_dir.resolve(), scholar_dir.resolve())
            for s in SETS:
                part = entry.get(s)
                if part is None:
                    continue
                run.at(LAYOUT[s].part)
                for t, e in reported_tables(part):
                    run.at(LAYOUT[s].tables, table=t, ext=e)
        with self._lock:
            self.written[index] = run.receipt
        return entry

    def collect_chunk(
        self,
        chunk_idx: int,
        chunk_entry: dict[str, Any],
        set_targets: list[tuple[str, Path, dict[str, Any]]],
        move_fn: MoveFn,
        append_manifest_fn: AppendManifestFn,
    ) -> Receipt:
        """Move one chunk's routed parts inside a ``COLLECT_RUNS`` scope.

        When an in-memory write receipt exists for ``chunk_idx``, confirms no
        unrelated run disturbed its files since writing. If a file is already
        absent from ``routed/`` during a retry of an interrupted move, calls
        ``run.keep(...)`` on its numbered destination so the receipt verifies
        the already-placed file was not modified.
        """
        with self._lock:
            written = self.written.get(chunk_idx)

        with COLLECT_RUNS.enter(
            self._base_env(chunk_idx), history=self.history
        ) as run:
            again = False
            if written is not None:
                for d in self.history.since(written).doubts:
                    if d.by.runs is not COLLECT_RUNS or d.by.bindings != run.bindings:
                        raise UnsettledError(
                            f"{d.by!r} may have changed what {written.run!r} wrote"
                        )
                    again |= d.by is not run

            for name, set_dir, set_entry in set_targets:
                at = LAYOUT[name]
                num_binding = {NUMBER[name].name: set_entry["chunk"]}
                part_meta = chunk_entry[name]
                tables = reported_tables(part_meta)

                routed_dir = set_dir.resolve() / "routed"
                if written is not None:
                    table_items = [
                        (o.bindings["table"], o.bindings["ext"], o.path)
                        for o in written.all(at.tables)
                    ]
                    part_items = [o.path for o in written.all(at.part)]
                else:
                    table_items = [
                        (t, e, routed_dir / t / f"chunk_{chunk_idx}.{e}")
                        for t, e in tables
                    ]
                    part_items = [routed_dir / f"chunk_{chunk_idx}.parquet"]

                for t, e, src_path in table_items:
                    tb = {"table": t, "ext": e}
                    if src_path.exists() or not again:
                        run.at(at.taken_tables, tb)
                        run.at(at.placed_tables, tb | num_binding)
                    else:
                        run.keep(at.placed_tables, tb | num_binding)

                for src_path in part_items:
                    if src_path.exists() or not again:
                        run.at(at.taken)
                        run.at(at.placed, num_binding)
                    else:
                        run.keep(at.placed, num_binding)

                move_fn(set_dir.resolve(), set_entry)
                append_manifest_fn(name, set_dir, set_entry)

        with self._lock:
            self.collected[chunk_idx] = run.receipt
        return run.receipt

    def verify_whole(self, set_name: str, chunks: list[int]) -> Whole[Any]:
        """Attempt to gather numbered parts for ``chunks`` into a typed ``Whole``.

        Because ``{set}_number`` is open on ``COLLECT_RUNS`` (not part of ``key``),
        ``placed`` is unsearched and ``History.gather`` raises ``UnsettledError``
        rather than overclaiming completeness across chunks.
        """
        if not chunks:
            raise ValueError("chunks must not be empty")
        return self.history.gather(
            COLLECT_RUNS,
            LAYOUT[set_name].placed,
            of=[self._base_env(c) for c in chunks],
        )

    def verify_written_whole(self, set_name: str, chunks: list[int]) -> Whole[Any]:
        """Gather key-owned routed parts for ``chunks`` into a typed ``Whole``.

        Succeeds before ``collect_chunk`` moves them and while no later run
        modifies those chunks' routed paths.
        """
        if not chunks:
            raise ValueError("chunks must not be empty")
        return self.history.gather(
            WRITE_RUNS,
            LAYOUT[set_name].part,
            of=[self._base_env(c) for c in chunks],
        )

    def receipt_summary(self, chunk_idx: int) -> dict[str, Any]:
        """Return compact diagnostics for a chunk's write receipt."""
        with self._lock:
            receipt = self.written[chunk_idx]
        return {
            "chunk": chunk_idx,
            "unsearched": sorted(receipt.unsearched),
            "outcomes": len(receipt.outcomes),
            "produced": sum(1 for o in receipt.outcomes if isinstance(o, Produced)),
        }
