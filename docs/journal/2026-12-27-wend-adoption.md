# 2026-12-27: Evaluating Wend for split/collect verification

Research checkpoint on branch `research/wend-split-adoption` (from `master` at `afd6549`). No production requirement, lockfile, workflow, or Rust crate is modified.

## Targets tested

- **Wikidata-PQ**: `master` at `afd6549` (`requires-python = ">=3.13"`, `reshape/` uses `pyo3` 0.25 with `abi3-py313`).
- **Wend released**: `wend==0.6.1` from PyPI (`requires-python = ">=3.14"`, zero runtime dependencies; `wheel-exclude = ["wend/_experimental"]`).
- **Wend taxi demo**: `lmmx/wend@246461b80e127813c9250fd0196d128d79f1b92c` (`examples/taxi/EVIDENCE.md`, `lake.py`, `pipeline.py`).
- **Wend data-steps experiment**: `lmmx/wend@7cbd42d87813b1e782edd5a4eebe022a54815421` (`src/wend/_experimental/data_steps.py`, `experiments/data_steps/wikidata_split.py`, `experiments/typed_core/data_steps.py`).

## Strongest use case

`src/wikidata/dump.py` split, route, and collect (`write_chunk`, `route_parts`, `_Numbering.advance`, `_move_part`) with `src/wikidata/partitioning/fused.py` and `src/wikidata/claims_refs.py`. Each chunk writes a variable set of files across two release sets (`main` and `scholar`) whose presence depends on the data (`terms_bytes`, `claims_bytes`, `entities_bytes`, or fallback to JSON), moves them sequentially into set-local chunk numbers, and writes `claims_refs/` sidecars whose filenames omit `chunk`.

Secondary candidates (`compact.py` key staging and `state.py` chunk state discovery) have simpler fixed layouts already checked by sha256 records and `manifest.jsonl`.

## What the branch adds

- `src/wikidata/split_layout.py` (Python 3.14+, released `wend==0.6.1` public API only): `SplitSet(Tree)`, `SetPaths`, `WRITE_STEP`, `COLLECT_STEP`, `reported_tables()`, `validate_set_dir()`, `move_lenses()`, `static_relations()`, `build_effect_graph()`. Transient `.tmp`/`.rowgroups` names live only on `SetPaths`/`WRITE_STEP` as `ensures(Absent)` so `SplitSet.validate()` flags leftovers.
- `src/wikidata/split_verify.py` (Python 3.14+, `wend._experimental.data_steps`): `WRITE_RUNS`, `COLLECT_RUNS`, `static_plan()`, `SplitVerifier` (with `verify_whole()` and `verify_written_whole()`), and typed helpers `require_produced()`/`require_whole()`. Fails with an explicit `ImportError` against the released `wend==0.6.1` wheel.
- `src/wikidata/dump.py` (Python 3.13-compatible, opt-in): `_default_verifier()` checks `WIKIDATA_WEND_CHECK == "1"` and lazily imports `SplitVerifier`; `split(workers=None, *, verifier=None)` and `_Numbering(sets, verifier=None)` keep the existing path unchanged when `verifier is None`.
- `scripts/check_wend_split.py`: developer CLI (`plan`, `validate <data_dir>`, `verify`).
- `scripts/test_wend_split.py`: `--061-only` suite, end-to-end parity check, 16 rerun transitions, stale-term-file bug reproduction, interrupted `_move_part` retry, stray `.tmp` check, and 6-round paired wall-time benchmarks.

## Four guarantee layers

| Layer | Mechanism | Enforced where/when | Assumptions | Left unchecked |
|---|---|---|---|---|
| Static type-checker | `ty` and `pyright` on `Produced`, `Retained`, `Unverified`, `Observed`, `Receipt`, `Whole` | Dev/CI type-check (`0` errors on `split_layout.py`/`split_verify.py`; `7/7` negative misuses rejected) | Callers annotate and run a checker; `Param.choices` requires `frozenset` and `EffectGraph.existing` requires `P(...)`/`str` | Runtime enforcement; code that bypasses types or uses `Any` |
| Symbolic pre-run analysis | `relate_runs`, `EffectGraph`, `Runs.crossings()`, `Runs.retry()` | `scripts/check_wend_split.py plan` (zero filesystem I/O) | Builtin value types, declared effects match code, lexical path identity | Actual code touching undeclared paths; `EffectGraph` O(N²) cost |
| Runtime filesystem checks | `SplitSet.validate()`, `Lens` roundtrips, `Checked`/`Confirmed` | `check_wend_split.py validate` or run entry/exit | Point-in-time `stat`/`scandir` snapshot; lexical path identity | File contents; concurrent external writers; hard links/bind mounts |
| Experimental `data_steps` instrumentation | `Runs.enter`, `Receipt`, `History`, `run.at`/`run.keep`, `History.gather` | Opt-in `WIKIDATA_WEND_CHECK=1` during `dump.split()` | Closed world, effects end with run, clock within tick (20 ms / 2 s), times not set by hand, in-memory single-process `History` | `main_refs`/`scholar_refs` (`unsearched`), `main_placed`/`scholar_placed` (unowned open `{set}_number`), crashes/restarts across processes, file contents, `claims_refs/*.tmp` |

`History` in `lmmx/wend@7cbd42d8` already holds an internal `threading.Lock()` around `_clock`, `_events`, and `_latest`. `SplitVerifier` adds a lock only for its own `written`/`collected` receipt maps, leaving `write_chunk` compute/I/O concurrent across worker threads.

## Real failure caught and static findings

- **Stale term files across `WIKIDATA_SPLIT_TERMS` rerun (`dump.py` + `partitioning/fused.py`)**: `fused.write_one_file` returns `(None, "not built (WIKIDATA_SPLIT_TERMS=json)")` before `_destinations()` unlinks prior `routed/{table}/chunk_N.{parquet,json}` files (`src/wikidata/partitioning/fused.py:212-214`), and `dump.route_parts` unlinks only `claims_dst` and `entities_dst` on failure (`src/wikidata/dump.py:1056-1058`). Rerunning chunk 0 with `WIKIDATA_SPLIT_TERMS=json` after an interrupted `built` run leaves stale files that unverified `dump._move_part` silently promotes (`['labels/chunk_0.json', 'labels/chunk_0.parquet']` with `manifest_terms_json='not built (WIKIDATA_SPLIT_TERMS=json)'`). `SplitVerifier` refuses to seal the rerun with `PathExistsError` naming `routed/aliases/chunk_0.json` and 6 more unlisted files.
- **Unowned sidecar collision (`claims_refs/`)**: `relate_runs` and `WRITE_RUNS.crossings()` flag `main_refs`/`scholar_refs` as `sometimes` colliding across different chunks unless `Differ("first", "fk")` is assumed. Because `chunk` is absent from the filename, `receipt.unsearched` includes `['main_refs', 'scholar_refs']`, so `write_chunk` exit checks do not verify those files.
- **Manifest serialization**: `collect x collect` flags `manifest.jsonl` as `always` colliding even under `Differ("main_number", "scholar_number")`, confirming numbering must stay single-threaded.
- **Interrupted move retry**: `COLLECT_RUNS.retry()` reports hazards on `taken`/`taken_tables`. On a retry after moving `claims/chunk_0.parquet`, `run.keep()` marks `claims` as `Unverified` (not `Retained`, because `main_placed_tables` is unowned and was not snapshotted at entry), and `History.gather(COLLECT_RUNS, main_placed, ...)` raises `UnsettledError` rather than overclaiming completeness across chunks. `History.gather(WRITE_RUNS, main_part, ...)` succeeds before `collect_chunk` moves the part.
- **Stray temporary files**: both `SplitVerifier` exit and `SplitSet.validate()` catch leftover `chunk_*.tmp` files.

## Released 0.6.1 vs experimental API

| Capability | Released `wend==0.6.1` | Experimental `data_steps` (`7cbd42d8`) |
|---|---|---|
| Shipped on PyPI | Yes (zero runtime deps) | No (`wheel-exclude = ["wend/_experimental"]`) |
| Layout schema, `validate()`, `Lens`, `glob()` | Yes | Uses 0.6.1 core |
| Pre-run symbolic collision check across all chunks | Yes (`relate_runs`) | Yes (`Runs.crossings`, `Runs.retry`) |
| Ordered pipeline graph | `EffectGraph` (pairwise O(N²); `stages()` returns `None` on conflicts) | Not a graph scheduler |
| Open data-dependent outputs checked at exit | No (`MissingBindingError` in `Step.check`/`Ledger.run`) | Yes (`Runs.enter`, `run.at`, `Receipt`) |
| Cross-run doubt tracking / `Whole` gathering | No | Yes (in-memory `History`, single process) |

## Python 3.13 vs 3.14 and dependency impact

- `wend==0.6.1` requires Python `>=3.14` (PEP 750 t-strings and PEP 758 unparenthesized `except A, B:`). `src/wikidata/split_layout.py` fails to compile on Python 3.13 (`SyntaxError`), while `src/wikidata/dump.py` imports and runs unchanged on Python 3.13.18.
- Installing editable `wikidata-pq` + `wikidata-reshape` + `wend==0.6.1` in a clean Python 3.14.10 venv succeeded with zero source builds outside `wikidata-reshape` (`abi3-py313`): only `numpy==2.5.5` (15.0 MiB) and `pyarrow==27.0.0` (59.8 MiB) downloaded cp314 wheels. Note that `uv pip install` without `uv.lock` resolved newer PyPI versions (`polars==2.2.0`, `pq-glue==0.5.0`, `pyarrow==27.0.0`, `huggingface-hub==2.8.0`).
- **Adoption options**:
  1. *Optional dev-time checker (lowest disruption)*: keep `requires-python = ">=3.13"` and `dump.py` free of top-level Wend imports; run `check_wend_split.py` and `ty`/`pyright` in a separate Python 3.14 environment.
  2. *Mandatory runtime dependency*: requires bumping `requires-python = ">=3.14"`, updating CI (`UV_PYTHON`), re-locking `uv.lock`, and waiting for `data_steps` to graduate out of `_experimental`.

## Measured overhead and parity

Environment: Linux x86_64, Python 3.14.10, `workers=2`, `WIKIDATA_SPLIT_TERMS=built`, `lmmx/wend@7cbd42d8`.

- **Byte-for-byte parity**: `dump.split()` on `kinds="bmxs"` (20 entities/chunk) produced 70 identical files (sha256) with `WIKIDATA_WEND_CHECK=0` and `WIKIDATA_WEND_CHECK=1`; `SplitSet.validate()` reported `ok=True (0 problems)` on both `20260101/data` and `20260101-scholar/data`.
- **0.6.1 API timings** (100-file tree; `relate_runs` over 9 queries): `SplitSet.numbered_part.glob()` **0.99 ms** (9.9 µs/file) vs `pathlib` + regex **0.60 ms** (6.0 µs/file); `SplitSet.validate()` **3.95 ms**; `relate_runs` (9 checks) **30.16 ms**.
- **`EffectGraph` O(N²) scaling** (`shared=False`, 2 steps × 10 ports per chunk): 2 chunks **1,094 ms**, 4 chunks **4,434 ms** (448 conflicts, `stages=None`), 8 chunks **17,442 ms**. An initial 32-chunk run exceeded 180 s and was canceled.
- **Paired `dump.split()` overhead** (6 alternating rounds, `WIKIDATA_WEND_CHECK=1` vs `0`):

| Workload | Baseline median | Wend median | Delta median | Per chunk | Ratio median [min, max] |
|---|---:|---:|---:|---:|---|
| 20 chunks × 50 entities | 768.3 ms | 6,562.8 ms | +5,793.4 ms | +289.7 ms | 8.672 [8.319, 8.948] |
| 4 chunks × 500 entities | 203.7 ms | 1,988.7 ms | +1,781.2 ms | +445.3 ms | 9.625 [9.161, 10.790] |

The two points imply roughly ~778 ms one-time startup/cache warmup plus ~251 ms/chunk steady-state overhead from entry/exit `glob`/`scandir`/`stat` and per-file `Confirmed` checks across both sets. On tiny synthetic chunks this dominates wall time; on a 12,000-chunk release it would add roughly ~50 minutes of checking overhead (before accounting for in-memory `History` retention).

## Alternatives

- **Direct fix without Wend**: unlink stale `routed/{labels,descriptions,aliases,links}/chunk_N.{parquet,json}` files in `dump.route_parts` when `terms is None` (3 lines).
- **Lightweight stdlib/pytest checks**: assert `routed/` contains only manifest-listed files in `scripts/test_split_claims.py` and keep `pathlib` + regex discovery.
- **Workflow tools (Snakemake, etc.)**: derive dependencies from patterns and schedule execution, but introduce a separate runner and still represent data-dependent fan-out as directory checkpoints.

## Reproduction

```bash
# Python 3.14 with released wend==0.6.1 wheel
<venv314>/bin/python -u scripts/test_wend_split.py --061-only
<venv314>/bin/python -u scripts/check_wend_split.py plan

# Python 3.14 with lmmx/wend@7cbd42d8 source checkout
PYTHONPATH=<wend>/src <venv314>/bin/python -u scripts/check_wend_split.py plan
PYTHONPATH=<wend>/src <venv314>/bin/python -u scripts/check_wend_split.py verify
PYTHONPATH=<wend>/src <venv314>/bin/python -u scripts/test_wend_split.py --bench-rounds 6

# Static type checks (Python 3.14)
uvx ty check --python-version 3.14 --extra-search-path <wend>/src --extra-search-path src \
  src/wikidata/split_layout.py src/wikidata/split_verify.py
uvx pyright -p <pyrightconfig.json> --pythonpath <venv314>/bin/python \
  src/wikidata/split_layout.py src/wikidata/split_verify.py
```
