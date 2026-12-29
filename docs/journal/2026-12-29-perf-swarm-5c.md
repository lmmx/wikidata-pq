# Performance swarm 5C: allocator, thread bounding, and Peer G shared pages on `master` (#266–268)

Date: 2026-12-29
Base: `origin/master` @ `d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72` (PRs #266 sha256 chain, #267 group merger + heavy worker reuse, #268 CI journal)
Corpus: `windows24x25m.json.bz2` (release `20261214`, 0.60 GB bz2 / 11.08 GB JSON, `SORT_IN_MEMORY_BYTES=4294967296`, `mode=serial`, 4-core Xeon @ 2.30 GHz, 16 GiB RAM, cloud workspace)
Exact byte digest (all 34 completed runs, 3,023/3,023 files): `77bff9342ebb2116c8f67315e49ffd7778fdc571f1d3051f14dc3a66cc432871`

## Summary

On top of current `origin/master` (`d5caf136`, #266–268), two composable, exact-byte changes deliver large whole-pipeline wall, CPU, and memory reductions across 4C, 2C, and 3 GB constraints while preserving every `#266` sha256 and restart guarantee:

1. **`research/swarm5c-master-opt` (`ebc48da`, ready now on `pq-glue 0.4.0`, zero Rust or dependency bumps — 3 files, `+124 / -22` lines):**
   - **M0:** default spawned heavy sort/bucket workers to `ARROW_DEFAULT_MEMORY_POOL=system` unless explicitly overridden.
   - **M5:** call `_reclaim_worker_memory()` (`gc.collect()`, `pyarrow.default_memory_pool().release_unused()`, `libc.malloc_trim(0)`) before `conn.send_bytes(result)` so parent RSS checks see true idle footprint.
   - **M4:** keep source handles open across consecutive row groups in `compact._check_glued` and reuse its computed `sha256` in `_write_run` and `sort_by_id._pack_file` (preserving `#266`'s post-glue `_unchanged` check intact).
   - **M6c + adaptive M6b:** bound `pq_glue.write_parquet(..., engine="parallel", max_workers=...)` and `_read_bucket`'s `use_threads` by estimated concurrent buckets (`est_conc` from `memory_budget()` and `memory`; `write_workers = max(1, _affinity_cpus() // est_conc)`, `read_threads = write_workers > 1`).
   - **Measured vs `master` (`d5caf136`, `pq-glue 0.4.0`):**
     - **4C GM(R0,R1):** **-13.0% wall**, **-16.2% CPU**, **-17.4% fin wall**, **-20.8% fin CPU**, **-19.9% tree RSS**, **-10.9% `max1`**, **-27.4% peak machine RAM**.
     - **2C (R0):** **-9.4% wall**, **-9.5% CPU**, **-12.2% fin wall**, **-12.1% fin CPU**, **-18.0% tree RSS**, **-11.3% `max1`**, **-25.3% peak machine RAM**.
     - **3 GB (R0):** **-19.2% wall**, **-11.1% CPU**, **-23.0% fin wall**, **-14.4% fin CPU**, **-7.8% tree RSS**, **-8.9% `max1`**, **-14.4% peak machine RAM**.

2. **`research/swarm5c-master-opt-peerg` (`5e9f344`, `+1` line on top of `master-opt`, distinct Peer G layer on `lmmx/pq-glue` `c2a5a4c1b01a4993351e79c656e873b7e761286f`):**
   - Adds `shared_levels=True` in `compact._write_file_parallel`.
   - **Pure Peer G delta vs `master-opt` (`opt-040`):** **-6.1% wall / -8.1% fin wall / -9.0% fin CPU** at 4C (GM), **-7.4% wall / -11.1% fin wall** at 2C, **-6.7% wall / -9.8% fin wall** at 3 GB (`+3.9%` tree RSS at 4C, `+5.0%` at 2C, `-2.3%` at 3 GB).
   - **Combined vs `master` (`d5caf136`, `pq-glue 0.4.0`):**
     - **4C GM(R0,R1):** **-18.3% wall**, **-21.8% CPU**, **-24.1% fin wall**, **-27.9% fin CPU**, **-33.7% `m_clm`**, **-29.4% `s_clm`**, **-16.8% tree RSS**, **-8.8% `max1`**, **-24.7% peak machine RAM**.
     - **2C (R0):** **-16.1% wall**, **-16.3% CPU**, **-21.9% fin wall**, **-22.2% fin CPU**, **-13.9% tree RSS**, **-11.7% `max1`**, **-23.1% peak machine RAM**.
     - **3 GB (R0):** **-24.6% wall**, **-18.2% CPU**, **-30.5% fin wall**, **-25.4% fin CPU**, **-9.9% tree RSS (2,951 MB)**, **-10.1% `max1` (2,621 MB)**, **-13.7% peak machine RAM**.

## Final Confirmation Tables on `origin/master` (`d5caf136`, #266–268)

All runs verified `dirty=False`, `preflight.stale_workers=0`, `post_stale_workers=0`, `SORT_IN_MEMORY_BYTES=4294967296`, and exact digest `77bff9342ebb2116c8f67315e49ffd7778fdc571f1d3051f14dc3a66cc432871`.

| run | pq-glue | tr | wall s | CPU s | fin wall / CPU s | m_clm s | s_clm s | tree RSS MB | max1 MB | mem_pk MB | sys% | other CPU s |
|---|---|---:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `m4c-r0-master-040` | 0.4.0 PyPI | Y | 240.80 | 690.9 | 170.28 / 521.3 | 55.17 | 66.58 | 11,466 | 2,874 | 12,662 | 24.2 | 7.6 |
| `m4c-r1-master-040` | 0.4.0 PyPI | N | 242.26 | 695.7 | 175.37 / 533.5 | 60.54 | 69.17 | 11,440 | 2,959 | 13,667 | 24.8 | 2.9 |
| `m4c-r0-master-050` | 0.5.0 PyPI | Y | 239.24 | 680.6 | 166.66 / 508.6 | 55.18 | 63.22 | 11,297 | 2,989 | 13,312 | 23.5 | 7.1 |
| `m4c-r1-master-050` | 0.5.0 PyPI | N | 227.81 | 650.5 | 161.46 / 488.3 | 54.22 | 62.19 | 11,154 | 2,960 | 12,686 | 22.0 | 2.0 |
| `m4c-r0-opt-040` | 0.4.0 PyPI | Y | 213.55 | 590.8 | 145.90 / 426.9 | 43.86 | 55.82 | 9,064 | 2,641 | 9,413 | 16.6 | 6.8 |
| `m4c-r1-opt-040` | 0.4.0 PyPI | N | 206.89 | 571.3 | 139.59 / 408.7 | 40.56 | 54.12 | 9,283 | 2,554 | 9,693 | 15.6 | 2.3 |
| `m4c-r0-opt-peerg` | 0.5.0 PG | Y | 198.16 | 546.9 | 132.51 / 386.0 | 38.78 | 48.45 | 9,434 | 2,662 | 9,787 | 17.9 | 5.7 |
| `m4c-r1-opt-peerg` | 0.5.0 PG | N | 196.43 | 538.0 | 129.94 / 374.3 | 37.83 | 47.41 | 9,624 | 2,659 | 10,019 | 16.7 | 2.6 |
| `m2c-r0-master-040` | 0.4.0 PyPI | N | 362.44 | 661.1 | 265.43 / 487.1 | 87.58 | 110.43 | 11,107 | 2,862 | 12,922 | 14.7 | 15.6 |
| `m2c-r0-opt-040` | 0.4.0 PyPI | N | 328.23 | 598.3 | 233.10 / 428.3 | 83.25 | 82.71 | 9,108 | 2,540 | 9,659 | 11.0 | 13.0 |
| `m2c-r0-opt-peerg` | 0.5.0 PG | N | 304.09 | 553.3 | 207.22 / 379.1 | 69.37 | 69.22 | 9,566 | 2,527 | 9,939 | 11.6 | 11.8 |
| `m3g-r0-master-040` | 0.4.0 PyPI | N | 375.28 | 635.0 | 309.29 / 473.8 | 104.71 | 161.16 | 3,277 | 2,915 | 4,236 | 12.7 | 5.0 |
| `m3g-r0-opt-040` | 0.4.0 PyPI | N | 303.39 | 564.5 | 238.19 / 405.5 | 74.25 | 116.39 | 3,021 | 2,657 | 3,628 | 8.8 | 4.3 |
| `m3g-r0-opt-peerg` | 0.5.0 PG | N | 282.94 | 519.4 | 214.91 / 353.3 | 67.25 | 99.85 | 2,951 | 2,621 | 3,654 | 9.2 | 5.0 |

### Paired ratios (`d5caf136`)

| comparison | wall | CPU | fin wall | fin CPU | m_clm | s_clm | tree RSS | max1 | mem_pk |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4C `opt-040` / `master-040` GM(R0,R1) | 0.870 (-13.0%) | 0.838 (-16.2%) | 0.826 (-17.4%) | 0.792 (-20.8%) | 0.730 (-27.0%) | 0.810 (-19.0%) | 0.801 (-19.9%) | 0.891 (-10.9%) | 0.726 (-27.4%) |
| 4C `opt-peerg` / `master-040` GM(R0,R1) | 0.817 (-18.3%) | 0.782 (-21.8%) | 0.759 (-24.1%) | 0.721 (-27.9%) | 0.663 (-33.7%) | 0.706 (-29.4%) | 0.832 (-16.8%) | 0.912 (-8.8%) | 0.753 (-24.7%) |
| 4C `opt-peerg` / `opt-040` GM(R0,R1) | 0.939 (-6.1%) | 0.934 (-6.6%) | 0.919 (-8.1%) | 0.910 (-9.0%) | 0.908 (-9.2%) | 0.872 (-12.8%) | 1.039 (+3.9%) | 1.024 (+2.4%) | 1.037 (+3.7%) |
| 4C `opt-peerg` / `master-050` GM(R0,R1) | 0.845 (-15.5%) | 0.815 (-18.5%) | 0.800 (-20.0%) | 0.763 (-23.7%) | 0.700 (-30.0%) | 0.764 (-23.6%) | 0.849 (-15.1%) | 0.894 (-10.6%) | 0.762 (-23.8%) |
| 2C `opt-040` / `master-040` (R0) | 0.906 (-9.4%) | 0.905 (-9.5%) | 0.878 (-12.2%) | 0.879 (-12.1%) | 0.951 (-4.9%) | 0.749 (-25.1%) | 0.820 (-18.0%) | 0.887 (-11.3%) | 0.747 (-25.3%) |
| 2C `opt-peerg` / `master-040` (R0) | 0.839 (-16.1%) | 0.837 (-16.3%) | 0.781 (-21.9%) | 0.778 (-22.2%) | 0.792 (-20.8%) | 0.627 (-37.3%) | 0.861 (-13.9%) | 0.883 (-11.7%) | 0.769 (-23.1%) |
| 2C `opt-peerg` / `opt-040` (R0) | 0.926 (-7.4%) | 0.925 (-7.5%) | 0.889 (-11.1%) | 0.885 (-11.5%) | 0.833 (-16.7%) | 0.837 (-16.3%) | 1.050 (+5.0%) | 0.995 (-0.5%) | 1.029 (+2.9%) |
| 3GB `opt-040` / `master-040` (R0) | 0.808 (-19.2%) | 0.889 (-11.1%) | 0.770 (-23.0%) | 0.856 (-14.4%) | 0.709 (-29.1%) | 0.722 (-27.8%) | 0.922 (-7.8%) | 0.911 (-8.9%) | 0.856 (-14.4%) |
| 3GB `opt-peerg` / `master-040` (R0) | 0.754 (-24.6%) | 0.818 (-18.2%) | 0.695 (-30.5%) | 0.746 (-25.4%) | 0.642 (-35.8%) | 0.620 (-38.0%) | 0.901 (-9.9%) | 0.899 (-10.1%) | 0.863 (-13.7%) |
| 3GB `opt-peerg` / `opt-040` (R0) | 0.933 (-6.7%) | 0.920 (-8.0%) | 0.902 (-9.8%) | 0.871 (-12.9%) | 0.906 (-9.4%) | 0.858 (-14.2%) | 0.977 (-2.3%) | 0.986 (-1.4%) | 1.007 (+0.7%) |

## Factorial Isolation on `master` (#266–268) — PyPI `0.5.0` vs Allocator vs Peer G

All 10 `m4c-*` runs are stored under `docs/journal/data/swarm5c/`.

| run | wall s | CPU s | fin wall / CPU s | tree RSS MB | mem_pk MB | sys% | other s |
|---|--:|--:|--:|--:|--:|--:|--:|
| `m4c-r0-alloc-040` | 233.48 | 658.3 | 161.84 / 486.7 | 9,722 | 9,920 | 18.4 | 7.5 |
| `m4c-r1-alloc-040` | 217.53 | 621.0 | 151.31 / 458.6 | 10,152 | 10,434 | 17.7 | 1.9 |
| `m4c-r0-alloc-050` | 250.11 | 715.5 | 172.44 / 529.3 | 9,704 | 9,921 | 19.3 | 8.9 (jitter) |
| `m4c-r1-alloc-050` | 223.61 | 633.4 | 156.35 / 470.5 | 10,145 | 10,425 | 17.8 | 2.2 |
| `m4c-r0-alloc-peerg` | 228.84 | 632.6 | 153.87 / 452.4 | 9,070 | 9,449 | 17.9 | 8.0 |
| `m4c-r1-alloc-peerg` | 209.86 | 573.4 | 138.47 / 399.9 | 9,917 | 10,321 | 17.1 | 3.4 |

Key takeaways:
- Released PyPI `pq-glue 0.5.0` alone (`master-050` / `master-040`) gave GM `-3.3%` wall / `-5.1%` fin wall (`-6.0%` / `-7.9%` in quiet R1) — distinct from Peer G.
- M0+M5+M4 alone on `0.4.0` (`alloc-040` / `master-040`) gave GM `-6.7%` wall / `-9.4%` fin wall / `-13.3%` tree RSS / `-22.7%` peak machine RAM (`-10.2%` / `-13.7%` in quiet R1).
- Peer G `shared_levels=True` on top of `alloc` (`alloc-peerg` / `alloc-050`) gave GM `-7.3%` wall / `-11.1%` fin wall / `-14.8%` fin CPU (`pg.write_parquet` dropped `150.7/22.6s` -> `89.9/7.4s`).
- `m4c-r0-alloc-050` experienced host jitter (all stages ~10–12% slower, `steal=2.8%`); quiet reversed-order R1 resolved cleanly (`alloc-050` beat `master-050` by `-1.8%` wall / `-3.2%` fin wall / `-9.0%` tree RSS / `-17.8%` peak machine RAM).

## M6 Single-Mechanism Screening (and Negative Results)

Screened on top of `research/swarm5c-master-alloc-peerg` (`47572ff`, Peer G `0.5.0`, traced 4C):

| arm | change | wall s | CPU s | fin wall / CPU s | tree RSS MB | sys% | verdict |
|---|---|--:|--:|--:|--:|--:|---|
| `m4c-r0-alloc-peerg` (ref) | baseline | 228.84 | 632.6 | 153.87 / 452.4 | 9,070 | 17.9 | ref |
| `m4c-r1-alloc-peerg` (ref, untr.) | baseline | 209.86 | 573.4 | 138.47 / 399.9 | 9,917 | 17.1 | ref |
| `m4c-screen-m6a-arena` | `MALLOC_ARENA_MAX=2` | 206.10 | 573.3 | 138.26 / 410.1 | 9,498 | 19.1 | **dropped** (regressed fin CPU +10s vs R1, `_sorted` 100.7/50.3s) |
| `m4c-screen-m6b-read-1t` | `use_threads=False` on `_read_bucket` | 204.32 | 566.4 | 136.90 / 403.7 | 9,251 | 18.4 | **kept** (`_read_bucket` 113.9/47.9 -> 86.1/32.4s) |
| `m4c-screen-m6c-write-cap` | `max_workers = max(1, cpus // est_conc)` | 200.03 | 545.9 | 134.65 / 387.8 | 9,340 | 17.4 | **kept** (`_sort_bucket` 295.9/96.8 -> 248.8/79.0s) |

## Pre-#266 Stage-1 Isolation & SP 4C Recovery (Preserved)

Earlier Stage-1 isolation on `45b51be` + `#266` cherry-picks + narrow merger (`pq-glue 0.4.0`):
- **M0+M5 (`narrow-alloc` vs `narrow-base`):** mean R0+R1 `-9.0%` wall / `-10.8%` fin wall / `-19.4%` tree RSS (`12,187 -> 9,817 MB`).
- **M1 (`_read_bucket` mmap + `ThreadPoolExecutor`) + `_check_written` mmap (`narrow-alloc-read` & `narrow-opt`):** **dropped** — gained only ~1.1s (~0.7%) beyond M4 while inflating tree RSS by `+677 to +1,086 MB` and leaving `_check_written` `sys_s` elevated (`16.8s -> 32.6–34.4s`) even after dropping mmap from `_check_written` in `narrow-opt` (`b589913`).
- **SP 4C Batch A+B recovery (pre-#266 Peer G `0.5.0`, reversed order confirmed):**
  - R0: `224.35 -> 206.77s` (-7.8% wall), `fin 156.16/469.8 -> 137.50/414.4s` (-11.9%/-11.8%), `rss 11,259 -> 9,534 MB` (-15.3%).
  - R1 (missing arm re-run cleanly after VM freeze; tainted partial dir discarded): `224.41 -> 201.38s` (-10.3% wall), `fin 153.92/461.7 -> 135.01/404.7s` (-12.3%/-12.3%), `rss 10,548 -> 9,157 MB` (-13.2%).

## Trace Attribution (R0 Traced 4C on `d5caf136`, sum `wall_s / sys_s`)

Full JSON saved in `docs/journal/data/swarm5c/trace_attribution.json`.

| arm | PIDs | `_sort_bucket` | `_read_bucket` | `_sorted` | `_check_written` | `pg.write_parquet` | `_write_file_parallel` |
|---|--:|--:|--:|--:|--:|--:|--:|
| `m4c-r0-master-040` | 13 | 391.3 / 167.6 | 163.2 / 101.8 | 77.5 / 39.9 | 72.1 / 13.1 | 151.2 / 23.2 | 134.7 / 18.9 |
| `m4c-r0-alloc-040` | 11 | 338.6 / 107.2 | 107.5 / 46.8 | 89.8 / 38.6 | 90.5 / 16.7 | 128.8 / 16.7 | 112.9 / 13.1 |
| `m4c-r0-opt-040` | 11 | 296.4 / 81.2 | 86.4 / 31.9 | 78.9 / 43.6 | 66.3 / 10.5 | 136.3 / 5.7 | 119.0 / 3.1 |
| `m4c-r0-alloc-peerg` | 11 | 295.9 / 96.8 | 114.0 / 47.9 | 93.2 / 42.5 | 84.8 / 11.8 | 89.9 / 7.4 | 70.9 / 4.7 |
| `m4c-r0-opt-peerg` | 11 | 255.5 / 83.8 | 79.9 / 27.9 | 86.2 / 48.6 | 71.5 / 14.0 | 90.2 / 4.9 | 72.7 / 2.5 |

Mechanism story:
- **M0+M5** eliminated worker respawns (`13 -> 11` unique `_sort_bucket` PIDs), cut `sort._read_bucket` kernel time in half (`101.8 -> 46.8s`), and dropped machine peak memory by ~25%.
- **M6c** removed rayon thread oversubscription inside `pq_glue.write_parquet(..., engine="parallel")`, cutting `write_parquet` `sys_s` (`23.2 -> 5.7s` on 0.4.0, `7.4 -> 4.9s` on Peer G) and eliminating cross-worker contention in `_sorted` and `_check_written`.
- **M6b** removed nested PyArrow read threads on concurrent buckets (`_read_bucket` `114.0/47.9 -> 79.9/27.9s` on Peer G; `107.5/46.8 -> 86.4/31.9s` on 0.4.0).
- **Peer G `shared_levels=True`** cut `pg.write_parquet` from `136.3s` to `90.2s` (`_write_file_parallel` `119.0 -> 72.7s`).
- Micro-probe confirmed `release_unused()` on the `system` pool is a `0.72 ms / 1000` no-op, and `pq_glue.write_parquet(..., engine="parallel", max_workers=1|2, content_defined_chunking=True, shared_levels=True)` produces byte-identical output (`sha256=457e6011c2da88af`) to `max_workers=None` on real claims.

## Integrity, Parity, and Hygiene

- **Byte-vs-content parity:** Every one of the 34 completed Swarm 5C runs published **exact `master` bytes**: `77bff9342ebb2116c8f67315e49ffd7778fdc571f1d3051f14dc3a66cc432871` (3,023/3,023 files). This contrasts with Swarm 5B `opt` (`7b8b954`, `28b64d63ff41`), where 3,021 files matched byte-for-byte and 2 claims files differed in `engine="native"` dict encoding (0 content diffs).
- **Unweakened integrity suites (using real 270M `claims/all` fixture from `sp4c-r0-narrow-base-sp/hub`):**
  - `m-alloc-040` (`c5fa051`), `m-opt-040` (`ebc48da`): `test_sort.py` **all passed** (incl. `buffered writes` 25/29/50 and `#266` sha256 scratch/source checks), `test_group_restart.py` **all passed** (16/16), `test_finalise.py` **all passed**.
  - `m-alloc-peerg` (`47572ff`), `m-opt-peerg` (`5e9f344`): `test_sort.py` **all passed**, `test_finalise.py` **all passed**.
  - `narrow-alloc-sp` (`5a42fd8`): `dump.check_chunk` (`4b76ac8`) passed valid sha256, refused 1-bit flip naming file, and fell back to size check on `sha256=None`.
  - Note: `test_fused_close.py`, `test_handover.py`, and `test_split_damage.py` require raw split `chunk.parquet ...` arguments not cached in this workspace; they were not run with raw split args.
- **Preflight & stale-worker hygiene:** `scripts/swarm5c/run_arm.py` scanned `/proc` before and after every run and recorded `memory_used_peak_mb` / `min_mem_available_mb`. All 34 completed runs had `stale_workers=0` and `post_stale_workers=0`.
- **Scope note:** No overlap with the release-transfer investigation, no PRs opened, no merges to `master`, no releases, no CI runs triggered, no actual release artifacts uploaded.

## Remote Research Checkpoints (`origin`, CI-free, 0 attribution refusals)

| branch | SHA | role |
|---|---|---|
| `research/swarm5c-narrow-base` | `db563952ff22ae1c0bb7a6e3708d28e55a36642c` | pre-#266 narrow base on `45b51be` + `7a04e91` + `4b76ac8` |
| `research/swarm5c-narrow-alloc` | `e0894e2653a3d263de125380b113ff481b57c6b3` | pre-#266 M0+M5 isolation |
| `research/swarm5c-narrow-alloc-read` | `d62b925e450f363bb45621334c6290f6a735e257` | **negative**: M1 mmap/threaded read (+RSS, +sys) |
| `research/swarm5c-narrow-opt` | `b589913a9df41ace09cf84378eb63ef9e475f442` | **negative**: dropping `_check_written` mmap did not fix M1 |
| `research/swarm5c-narrow-base-sp` | `e8e761a12029522d1031aaa340d92cf51bf0c5e7` | pre-#266 narrow base + Peer G `0.5.0` |
| `research/swarm5c-narrow-alloc-sp` | `5a42fd82e0d6d0eab26e52e98a635b7fd70a989e` | pre-#266 M0+M5+M4 + Peer G `0.5.0` |
| `research/swarm5c-master-alloc` | `c5fa05104a665d119a942927a6578857009ea76f` | `d5caf136` + M0+M5+M4 |
| `research/swarm5c-master-alloc-peerg` | `47572ff27e7d6e22853f643ac7c5907c84622512` | `master-alloc` + Peer G `shared_levels=True` |
| `research/swarm5c-m6a-arena` | `dd376703d67f75e6e21fdc24c08563d53134288c` | **negative**: `MALLOC_ARENA_MAX=2` |
| `research/swarm5c-m6b-read-1t` | `66ff2fadb7ffe6a2c0fcf4862d97655024853cb0` | **winner**: `use_threads=False` on `_read_bucket` |
| `research/swarm5c-m6c-write-cap` | `1fb3e1db7e63748cb491748e02df4a5ae595d062` | **winner**: `max_workers` capped by `est_conc` |
| `research/swarm5c-master-opt` | `ebc48da6e15e8145d30bd026c4c69ca903a409c9` | **PR 1 candidate** (`d5caf136`, `pq-glue 0.4.0`, exact bytes) |
| `research/swarm5c-master-opt-peerg` | `5e9f3445b8f3c1473defe9f141f225c89e7d4fa4` | **PR 2 candidate** (`+1` line Peer G `shared_levels=True`) |

## Staged Integration Handoff

1. **PR 1 (independent, ready now on `origin/master` `d5caf136` with `pq-glue 0.4.0`):** `research/swarm5c-master-opt` (`ebc48da`, 3 Python files, `+124 / -22` lines). Exact `master` bytes (`77bff9342ebb`), no Rust changes, no dependency bumps, preserves `#266` sha256 checks intact. Delivers -13.0% / -9.4% / -19.2% wall and -27.4% / -25.3% / -14.4% peak machine RAM across 4C / 2C / 3 GB.
2. **PR 2 (distinct, after `lmmx/pq-glue` releases Peer G `c2a5a4c1`):** bump `pq-glue` and apply the 1-line `shared_levels=True` commit from `research/swarm5c-master-opt-peerg` (`5e9f344`). Adds another -6.1% to -7.4% wall / -8.1% to -11.1% fin wall with exact `master` bytes (`77bff9342ebb`).
