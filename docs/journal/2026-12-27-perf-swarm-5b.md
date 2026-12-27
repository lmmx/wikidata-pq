# Performance swarm 5B: constructor-first bucket attribution and system-pool optimisation

## Scope and measurement contract

This follow-up continues from `research/swarm5-combined@8aa04479eae25a17596e0acfc66bcebca7bd0a85` and the qualification in PR #262 (`docs/journal/2026-12-26-perf-swarm-5.md`). It explains why the release-shaped bucket path retained only a small wall-time reduction (mostly group close) under full-corpus qualification, prices each candidate mechanism constructor-first on real compacted `claims` Parquet inputs, and benchmarks a minimal additive optimisation stack against `master`, `narrow`, `repaired`, and `origin/research/swarm5-qualified` (`a0d7f77`).

- **Base commit:** `afd6549624a37fbae12f94df7d1c389ec84a409e` (`origin/master` later advanced to `e938042`, adding only docs/CI commits #262–#264).
- **Input corpus:** `windows24x25m.json.bz2` (release `20261214`, 0.60 GB bz2 / 11.08 GB JSON, SHA-256 `153c1627a26cfa23f5dd5178be5b9c238d7b55a4c044c94a854a0581d22ca9ee`).
- **Config:** `SORT_IN_MEMORY_BYTES=4294967296` (4 GiB, forcing the release-shaped bucketed claims path), `--orchestration serial`, `pq-glue 0.4.0`, `pyarrow 25.0.1`, `polars 2.0.0`, `dirty=False`.
- **Regimes:** 4 CPUs (`--cpus all`), 2 CPUs (`--cpus 0,1`), and 4 CPUs under a 3 GB memory cap (`--memory-gb 3`).
- **Host:** Intel Xeon @ 2.30 GHz, 4 vCPUs, 16.79 GB RAM, Ubuntu 24.04.5 LTS, kernel `6.18.65`.
- **Non-duplication:** Does not adopt `pq-glue 0.5.0` / PR #23, `shared_levels` + CDC, or the sha256 restart commits on `research/swarm5-qualified-on-sha256` (`93b2910`).

### Branches checkpointed on `origin` (CI-free)

| Branch | SHA | Contents |
|---|---|---|
| `research/swarm5b-narrow` | `dbf6046238e0e8170b4b48384653ffb26a76c14c` | Group-close Rust merger (`rowgroups.rs`, `push/core.py`), pool draining/RSS (`parallel.py`), single-open `_check_glued` returning sha256, adaptive poll backoff. No changes to `sort_by_id.py` or `reshape/Cargo.toml`. |
| `research/swarm5b-repaired` | `2e4fd5268e7c2ceee18a3137ea743457049fdb90` | `narrow` + Arrow 60.2.0 deps, `reshape/src/take.rs`, streaming single-RG `engine="native"` encode, zero-combine per-chunk `_check_gathered` (fixing a 134.3 s `t.take(sample_idx)` concatenation bug), `_DIRECT_READ_BATCH=4`, and concurrent-RG-aware `_bucket_memory`. |
| `research/swarm5b-opt` | `7b8b9545f2b85428ede37a9f5ab85ea0826093c4` | `repaired` + minimal 3-file patch (`src/wikidata/compact.py`, `src/wikidata/parallel.py`, `src/wikidata/sort_by_id.py`; `+97 / -56` lines) implementing kept mechanisms M0, M1, M2, M4, and M5. |
| `research/swarm5b-ledger` | this branch | Harness (`scripts/swarm5b/run_arm.py`, `hook/sitecustomize.py`, `exact.py`, `stats.py`, `price_candidates.py`), run summaries, exact parity logs, M0–M5 pricing receipts, `trace_attribution.json`, and this journal. |

## Root cause of the release-shaped bucket gap

Measured stage attribution showed why `narrow` saved only ~6.6% wall at 4 CPUs (almost entirely `main/close_group` dropping from `16.25 s` to `7.59 s`) and why `research/swarm5-qualified` (`a0d7f77`) actually regressed `finalise` wall time (`179.37 s` vs `master` `166.88 s` at 4 CPUs; `358.07 s` vs `master` `297.06 s` at 3 GB):

1. **PyArrow 25 default `mimalloc` allocator storm (M0):** On deeply nested `claims` tables, PyArrow's default `mimalloc` backend triggers 12–14× higher kernel `sys` CPU and `+455 MB` extra peak RSS compared to `jemalloc` or `system`. In `b4c-r0-qualified`, `sort._check_written` spent `105.90 s` (`107.07 s sys`), `sort._read_bucket` spent `67.99 s` (`46.14 s sys`), and `sort._bucket_source` spent `14.44 s` (`8.81 s sys`).
2. **Batched `pq_glue.read_parquet` and `<= 512 MiB` cliff (M1):** `pq_glue` read batching (`batch=4`) removed some overhead relative to `master` but remained slower and heavier in RSS than per-thread `pq.ParquetFile(src, memory_map=True).read_row_group(g, use_threads=False)`.
3. **Unnecessary full-table concatenation in `_check_gathered` (`repaired` round 0 bug):** Before fix `2e4fd52`, `t.take(sample_idx)` concatenated all 93 nested columns of a 1.6 GB bucket 96 times just to inspect 64 sample rows (`134.34 s`, `max1=5,088 MB`). Replacing it with `bisect_right` per-chunk slicing reduced `sort._check_gathered` to `2.24 s` (`b3g-r1-repaired`, `-98.3%`).
4. **Over-conservative `mimalloc`-calibrated `_bucket_memory` (M2):** Under a 3 GB cap, `qualified` and `repaired` were forced to `write_workers=1` (`engine="native"`), leaving 3 of 4 cores idle during encoding and single-RG verification. Calibrating for `system` pool lets 3 GB mode run `max_w=1, write_workers=2, read_workers=4` while keeping peak single-process RSS at `2,781 MB` (vs `qualified` `3,223 MB`).
5. **Redundant `sha256` hashing (M4):** `_check_glued` always hashed output files even for scratch buckets (`with_sha=False`), and `_pack_file` discarded the returned digest and re-hashed via `_entry`.
6. **Un-reclaimed heavy worker RSS (M5):** Without post-job reclamation, workers stayed above `recycle_bytes`, causing synchronous `retire(w)` + fresh `spawn()` + full Python import between buckets (`~0.70 s/bucket` overhead).

## Constructor-first pricing (M0–M5)

All measurements ran in isolated fresh subprocesses on real compacted `scholar/claims` bucket 0 (`817,890` rows, `18` direct RGs, `0` spill RGs, `10` output RGs) captured into `prof-claims/` (`main/chunks-00000-00082.parquet` 277 MB, `scholar/chunks-00000-00081.parquet` 245 MB). Raw logs are recorded in `scripts/swarm5b/results/pricing_m0_m5.json`.

### M0: Arrow memory pool and RSS reclamation

10-RG verify read of `M2-repaired-w1-b0.parquet` (`41 MB`, `817,890` rows) and 18-RG read of `scholar/claims`:

| Pool | Variant | Wall (s) | User (s) | Sys (s) | VmHWM (MB) |
|---|---|--:|--:|--:|--:|
| `mimalloc` | `v_seq_mmap0_ut0` | 14.608 | 2.533 | 11.741 | 1,850.7 |
| `mimalloc` | `v_seq_mmap1_ut0` | 5.987 | 2.494 | 3.386 | 1,898.8 |
| `mimalloc` | `v_par4_mmap1_ut0` | 1.348 | 2.452 | 1.614 | 2,062.1 |
| `mimalloc` | `s_seq_mmap0_ut1` | 4.849 | 2.768 | 3.294 | 2,003.0 |
| `mimalloc` | `s_par4_mmap1_ut0` | 1.744 | 3.017 | 1.080 | 2,116.2 |
| `jemalloc` | `v_seq_mmap0_ut0` | 3.502 | 2.495 | 0.978 | 1,398.5 |
| `jemalloc` | `v_par4_mmap1_ut0` | 1.351 | 2.996 | 1.440 | 1,630.5 |
| `jemalloc` | `s_par4_mmap1_ut0` | 1.664 | 3.621 | 1.343 | 1,715.3 |
| `system` | `v_seq_mmap0_ut0` | 3.725 | 2.756 | 0.860 | 1,376.4 |
| `system` | `v_par4_mmap1_ut0` | 1.470 | 3.508 | 1.477 | 1,637.8 |
| `system` | `s_par4_mmap1_ut0` | 1.577 | 3.377 | 1.173 | 1,704.8 |

RSS after deleting the 18-RG `scholar/claims` table, `gc.collect()`, `release_unused()`, and `malloc_trim(0)`:

| Pool | Peak RSS (MB) | Idle RSS after trim (MB) | Trim time (ms) |
|---|--:|--:|--:|
| `jemalloc` (`decay_ms=0`) | 1,563.6 | 1,203.4 | 1.8 |
| `system` | 1,535.6 | **65.2** | 132.7 |
| `mimalloc` | 1,990.8 | 77.8 | 17.9 |

**Verdict: KEEP `system`** for heavy sort/bucket workers (`_heavy_worker_env`), combining lowest peak RSS, lowest `sys` CPU, and clean reclamation to `65.2 MB`.

### M1: `_read_bucket` reader bakeoff

Under `mimalloc` (baseline) vs `jemalloc` (pool-isolated):

| Variant | Wall (`mimalloc`) | Sys (`mimalloc`) | VmHWM (`mimalloc`) | Wall (`jemalloc`) | VmHWM (`jemalloc`) | Exact Arrow parity |
|---|--:|--:|--:|--:|--:|---|
| `M1-master` | 10.98 s | 9.96 s | 1,999.7 MB | 3.96 s | 1,609.8 MB | True |
| `M1-pqglue-b4` | 2.99 s | 1.93 s | 2,035.2 MB | 3.22 s | 1,983.9 MB | True (RG-0 verified; IPC chunking differed) |
| `M1-pqglue-b18` | 1.75 s | 1.45 s | 2,362.6 MB | — | — | True (chunking differed) |
| `M1-par-pa-t4-mmap0` | 2.55 s | 4.79 s | 2,156.1 MB | 1.72 s | 1,810.1 MB | True |
| `M1-par-pa-t4-mmap1` | **1.30 s** | **0.65 s** | **2,172.6 MB** | **1.73 s** | **1,791.0 MB** | **True** |
| `M1-par-pa-t4-mmap0-skipf` | 2.03 s | 1.48 s | 2,104.5 MB | 2.18 s | 1,781.4 MB | True |

**Verdict: KEEP** per-thread `pq.ParquetFile(src, memory_map=True).read_row_group(g, use_threads=False)` with unconditional `_filter_rg` (removes the `512 MiB` cliff and preserves strict per-RG range checking).

### M2: Bucket sort + write + verify (`scholar/claims` b0)

| Variant | Wall (`mimalloc`) | VmHWM (`mimalloc`) | Wall (`jemalloc`) | VmHWM (`jemalloc`) | SHA-256 | `eq_master` | Verdict |
|---|--:|--:|--:|--:|---|---|---|
| `M2-master` | 23.57 s | 4,014.9 MB | 17.32 s | 3,448.0 MB | `7ab62cdd2bb7` | True | baseline |
| `M2-repaired-w1` | 16.59 s | 2,346.2 MB | 14.90 s | 2,171.1 MB | `2dab7c60ddb8` | False | keep |
| `M2-repaired-w2` | **10.91 s** | **2,805.8 MB** | **11.31 s** | **2,463.1 MB** | `2dab7c60ddb8` | False | **keep (`<= 3 GB`)** |
| `M2-repaired-w4` | **5.70 s** | **3,533.1 MB** | **7.00 s** | **3,183.7 MB** | `2dab7c60ddb8` | False | **keep (4c)** |
| `M2-col-gather-pa-w1/w2/w4` | 22.26 / 18.95 / 14.31 s | 3,913–4,066 MB | — | — | `7ab62cdd2bb7` | True | drop (RSS) |
| `M2-col-gather-rs-w1/w2/w4` | 14.69 / 12.67 / 8.26 s | 2,947–3,818 MB | 13.97 / 10.51 / 7.45 s | 2,977–3,587 MB | `7ab62cdd2bb7` | True | drop (+670–800 MB vs streaming) |

`M2-repaired-breakdown-w1` (`mimalloc`, 10 RGs): `take=2.107 s`, `check_gather=0.267 s`, `write=7.533 s`, `verify_pa_read_false=5.342 s` (vs `use_threads=True` `6.613 s`), `verify_equals=0.745 s`, `concat_check=0.269 s`.

**Verdict: KEEP** streaming single-RG `_write_and_check_indexed` with `memory_map=True` verify, calibrated `_bucket_memory` (`floor=250 MiB`, `peak_per_byte=1.25`, `rg_inflight=2.5 * COMPACT_ROW_GROUP_BYTES`), and `read_workers = max(1, cpus // max_w)`. **DROP** `M2-col-gather`.

### M3: Parallel RG `_bucket_source`

| Set | Variant | Wall (s) | Sys (s) | VmHWM (MB) | Parity | Verdict |
|---|---|--:|--:|--:|---|---|
| `main` | `M3-seq` | 5.29 | 0.77 | 821.0 | True | baseline |
| `main` | `M3-par-t2` / `t4` | 8.22 / 5.04 | 3.58 / 4.16 | 1,405.1 / 1,811.6 | True | **DROP** |
| `scholar` | `M3-seq` | 2.69 | 0.38 | 795.5 | True | baseline |
| `scholar` | `M3-par-t2` / `t4` | 3.64 / 4.09 | 1.91 / 6.81 | 1,311.5 / 1,987.0 | True | **DROP** |

M0 alone later cut `sort._bucket_source` from `14.44 s (8.81 s sys)` to `8.28 s (1.49 s sys)` with no parallelism added.

### M4: Redundant `sha256` in `_check_glued` / `_pack_file`

On an `81.87 MB` glued file: `pq_glue.concat=0.126 s`, `_check_glued(compute_sha=True)=0.375 s`, `_check_glued(compute_sha=False)=0.095 s`, standalone `_sha256=0.265 s` (`sha_match=True`).

**Verdict: KEEP** optional `compute_sha=with_sha` and reuse the returned digest in `_pack_file`.

### M5: Heavy worker pool reclamation

5 synthetic 1.2 GB jobs (with real `wikidata.sort_by_id` import): `sync_retire_spawn=9.438 s` (`1.70–1.80 s/job`, `rss_after=120.2 MB`) vs `recycle_release_trim=6.156 s` (`1.81 s` cold first job, `1.04–1.08 s` reused jobs 1–4, `rss_after=119.5 MB` flat).

**Verdict: KEEP** `_reclaim_worker_memory()` before returning results in `_serve_heavy`.

## Matched end-to-end benchmark results

All runs used `windows24x25m.json.bz2`, `SORT_IN_MEMORY_BYTES=4294967296`, `serial`, `dirty=False`.

| Run | Commit | Wall (s) | CPU (s) | `finalise` (w/c) | `m_close` | `m_clm` | `s_clm` | Tree RSS (MB) | `max1` (MB) | `other` (s) | Digest |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| `b4c-r0-master` | `afd6549` | 240.52 | 689.6 | 164.76 / 514.1 | 16.30 | 57.47 | 63.07 | 11,088 | 2,813 | 2.7 | `77bff9342ebb` |
| `b4c-r1-master` | `afd6549` | 236.72 | 668.7 | 168.99 / 516.0 | 16.21 | 54.99 | 69.73 | 12,793 | 2,961 | 7.6 | `77bff9342ebb` |
| `b4c-r0-narrow` | `dbf6046` | 226.32 | 631.0 | 168.94 / 490.2 | 7.69 | 57.86 | 68.39 | 11,307 | 2,933 | 3.4 | `77bff9342ebb` |
| `b4c-r1-narrow` | `dbf6046` | 219.55 | 606.7 | 162.08 / 466.3 | 7.48 | 53.83 | 64.59 | 10,435 | 2,954 | 7.8 | `77bff9342ebb` |
| `b4c-r0-qualified` | `a0d7f77` | 244.85 | 621.6 | 179.37 / 465.1 | 8.49 | 67.69 | 66.28 | 6,641 | 3,530 | 12.7 | `28b64d63ff41` |
| `b4c-r2-repaired` | `2e4fd52` | 214.68 | 555.5 | 155.19 / 414.8 | 7.78 | 56.48 | 58.74 | 7,115 | 3,752 | 22.0 | `28b64d63ff41` |
| **`b4c-r0-opt`** | `7b8b954` | **189.77** | **521.8** | **130.62 / 377.5** | 7.36 | **46.90** | **42.54** | **5,424** | **2,667** | 7.7 | `28b64d63ff41` |
| **`b4c-r1-opt`** | `7b8b954` | **183.84** | **504.4** | **125.27 / 357.9** | 7.24 | **40.12** | **43.98** | **5,223** | **2,665** | 3.8 | `28b64d63ff41` |
| `b2c-r0-master` | `afd6549` | 365.22 | 654.6 | 269.26 / 487.4 | 14.91 | 90.20 | 113.66 | 12,998 | 2,818 | 20.5 | `77bff9342ebb` |
| `b2c-r0-narrow` | `dbf6046` | 335.54 | 595.4 | 247.00 / 438.1 | 7.38 | 74.78 | 115.85 | 6,516 | 3,119 | 11.8 | `77bff9342ebb` |
| `b2c-r0-qualified` | `a0d7f77` | 361.12 | 609.4 | 264.55 / 438.1 | 8.58 | 106.97 | 97.11 | 5,674 | 2,931 | 22.4 | `28b64d63ff41` |
| `b2c-r1-repaired` | `2e4fd52` | 299.63 | 516.1 | 211.27 / 357.5 | 7.27 | 80.07 | 78.95 | 5,551 | 3,062 | 33.2 | `28b64d63ff41` |
| **`b2c-r0-opt`** | `7b8b954` | **270.47** | **478.3** | **183.68 / 323.1** | 7.26 | **61.88** | **67.42** | **4,314** | **2,535** | 18.2 | `28b64d63ff41` |
| `b3g-r0-master` | `afd6549` | 366.03 | 625.3 | 297.06 / 469.3 | 16.64 | 97.74 | 154.75 | 3,911 | 2,968 | 10.1 | `77bff9342ebb` |
| `b3g-r0-narrow` | `dbf6046` | 395.83 | 641.9 | 331.19 / 487.1 | 7.84 | 106.04 | 183.43 | 3,472 | 3,000 | 11.5 | `77bff9342ebb` |
| `b3g-r0-qualified` | `a0d7f77` | 431.04 | 631.3 | 358.07 / 457.3 | 9.61 | 146.65 | 164.86 | 3,692 | 3,223 | 16.9 | `28b64d63ff41` |
| `b3g-r1-repaired` | `2e4fd52` | 402.93 | 559.6 | 340.91 / 410.0 | 7.67 | 141.50 | 158.57 | 3,243 | 2,771 | 12.7 | `28b64d63ff41` |
| **`b3g-r0-opt`** | `7b8b954` | **321.37*** | **615.4*** | **234.74 / 399.1** | 9.10 | **71.02** | **115.70** | **3,249** | **2,781** | 15.0 | `28b64d63ff41` |

*Note on `b3g-r0-opt`:* `split` had a cold-read spike (`61.4 s / 173.1 CPU-s` vs typical `~39–47 s / ~110–129 CPU-s`); `finalise` itself was `234.74 s / 399.1 CPU-s` (`-21.0%` wall vs `master`, `-34.4%` wall vs `qualified`), with `max1=2,781 MB` safely under the 3 GB cap (whereas `b3g-r0-qualified` hit `3,223 MB`).
*Note on `b2c-r1-repaired`:* `other_cpu_s=33.2 s` from transient load (`8.1`) at start.
*Note on earlier pre-fix `repaired` (`2867d9f`):* `b4c-r0/r1-repaired` (`232.71 / 228.35 s`), `b2c-r0-repaired` (`345.80 s`), and `b3g-r0-repaired` (`483.93 s`) are preserved in `scripts/swarm5b/results/` for full provenance.

### Headline deltas (`opt` vs `master` and `qualified`)

- **4 CPUs (`b4c-r0/r1-opt` mean `186.81 s / 513.1 CPU-s / 5,324 MB`):**
  - vs `master` (`238.62 s / 679.2 CPU-s / 11,941 MB`): **-21.7% wall, -24.5% CPU, -55.4% tree RSS**.
  - vs `qualified` (`244.85 s / 621.6 CPU-s / 6,641 MB`): **-23.7% wall, -17.5% CPU, -19.8% tree RSS, -24.5% `max1`**.
- **2 CPUs (`b2c-r0-opt`):**
  - vs `master`: **-25.9% wall (`-94.8 s`), -26.9% CPU, -66.8% tree RSS**.
  - vs `qualified`: **-25.1% wall (`-90.7 s`), -21.5% CPU, -24.0% tree RSS, -13.5% `max1`**.
- **3 GB cap (`b3g-r0-opt` `finalise` `234.74 s`):**
  - vs `master` (`297.06 s`): **-21.0% `finalise` wall (`-62.3 s`), -16.9% tree RSS, -187 MB `max1`**.
  - vs `qualified` (`358.07 s`): **-34.4% `finalise` wall (`-123.3 s`), -12.7% `finalise` CPU, -12.0% tree RSS, -442 MB `max1`**.

## Stage-by-stage trace attribution (`qualified` vs `opt`)

### 4 CPUs (`b4c-r0-qualified` vs `b4c-r0-opt`)

| Function | `qualified` wall / sys / hwm | `opt` wall / sys / hwm | Delta |
|---|---|---|---|
| `sort._read_bucket` (11 b) | `67.99 s / 46.14 s / 2,697 MB` | `30.57 s / 12.13 s / 2,416 MB` | `-37.4 s` / `-34.0 s sys` |
| `sort._bucket_source` (2) | `14.44 s / 8.81 s / 769 MB` | `8.28 s / 1.49 s / 946 MB` | `-6.2 s` / `-7.3 s sys` |
| `sort._write_and_check_indexed` (11 b) | `118.27 s / 74.71 s / 3,374 MB` | `96.03 s / 41.88 s / 2,416 MB` | `-22.2 s` / `-32.8 s sys` |
| `sort._sort_bucket` (11 b) | `194.48 s / 126.54 s / 3,374 MB` | `130.97 s / 56.18 s / 2,416 MB` | `-63.5 s` / `-70.4 s sys` |
| `compact._check_glued` (13) | `5.11 s / 0.81 s` | `2.65 s / 0.60 s` | `-2.5 s` |
| `sort._pack_file` (2) | `5.55 s / 1.41 s` | `2.88 s / 0.98 s` | `-2.7 s` |
| Unique `_sort_bucket` PIDs | `8 / 11` | **`4 / 11`** | 100% reuse across 2 waves |

### 3 GB cap (`b3g-r0-qualified` vs `b3g-r0-opt`)

| Function | `qualified` wall / sys / hwm | `opt` wall / sys / hwm | Delta |
|---|---|---|---|
| `sort._read_bucket` (11 b) | `54.28 s / 40.20 s / 2,555 MB` | `19.13 s / 15.06 s / 2,493 MB` | `-35.2 s` (`2.8×`) |
| `sort._bucket_source` (2) | `14.53 s / 8.88 s / 755 MB` | `10.00 s / 1.97 s / 801 MB` | `-4.5 s` / `-6.9 s sys` |
| `sort._write_and_check_indexed` (11 b) | `211.03 s / 65.00 s / 3,081 MB` | `134.03 s / 26.60 s / 2,652 MB` | `-77.0 s` (`-36.5%`) |
| `sort._sort_bucket` (11 b) | `274.51 s / 111.88 s / 3,081 MB` | `157.21 s / 43.27 s / 2,652 MB` | `-117.3 s` (`-42.7%`) |
| `sort.sort_buckets` (2) | `292.54 s` | `171.72 s` | `-120.8 s` (`-41.3%`) |
| `compact._check_glued` (13) | `4.89 s / 0.84 s` | `2.82 s / 0.60 s` | `-2.1 s` |
| `sort._pack_file` (2) | `4.96 s / 1.27 s` | `3.18 s / 1.10 s` | `-1.8 s` |
| Unique `_sort_bucket` PIDs | `11 / 11` (`18.03 s` gap) | `10 / 11` (`14.51 s` gap) | 3 GB guard retired 9 idle workers |

Under the 3 GB cap, `recycle_bytes = budget // 2 = 1.5 GB`, so the budget guard retired idle workers when their post-job RSS (including Rayon/Arrow mmap pages) exceeded `1.5 GB` rather than risking exceeding the cap. At 4 CPUs, all 11 buckets reused just 4 worker PIDs.

## Exact parity and release-shaped output verification

- **`qualified` vs `opt` (`scripts/swarm5b/results/b4c-exact-qualified-vs-opt.txt`):**
  `files 3023 3023 same names True` — `{'files': 3023, 'same_bytes': 3023, 'rows': 40778355} files differing in content: 0`.
- **`master` vs `narrow` (`scripts/swarm5b/results/b4c-exact-narrow.txt`):**
  `3,023 / 3,023` identical bytes, `40,778,355` rows, `0` content diffs (`77bff9342ebb2116c8f67315e49ffd7778fdc571f1d3051f14dc3a66cc432871`).
- **`master` vs `repaired` / `opt` (`scripts/swarm5b/results/b4c-exact-repaired.txt`):**
  `3,023 / 3,023` files, `same_bytes: 3,021`, `other_bytes: 2` (`claims` only; `8,928` chunks, `165` dictionary-encoding differences, `1,150` same-dict size differences from `engine="native"`), `40,778,355` rows, `0` content diffs (`28b64d63ff411e29bcf31c68086f3d0e7960dbe71f0cba5e142fbdd37a684923`, identical across 4c, 2c, and 3 GB for both `qualified` and `opt`).
- **Release-shaped `claims` files (`b3g-r0-opt`):**
  - `permutans__wikidata-claims/build-20261214/all/part-0-of-1.parquet`: `282,171,778` B, `5,248,105` rows, `36` RGs (`min=99,081`, `max=158,656`, `rg0=158,656`, `last=142,215`), `sorting_columns=[(0, False, False)]` on all RGs, `sha256=048429ef33b91c19c194fde21b3fa874da652fecedf313ec62ca505713ddb9c5`.
  - `permutans__wikidata-scholar-claims/build-20261214/all/part-0-of-1.parquet`: `252,152,651` B, `4,903,907` rows, `60` RGs (`min=23,218`, `max=88,172`, `rg0=85,940`, `last=57,035`), `sorting_columns=[(0, False, False)]` on all RGs, `sha256=d7ccab3bdeda05d7dc36c50a3298ebf9e589564704532ee455b2a40c564daeaf`.

## Reconciliation against `research/swarm5-qualified` and `research/swarm5-qualified-on-sha256`

The `research/swarm5b-opt` delta (`2e4fd52..7b8b954`) touches only 3 files (`+97 / -56` lines) and has zero overlap with the already-qualified `rowgroups.rs`, `push/core.py`, `take.rs`, `test_gather.py`, `sha256` restart checks (`7a04e91`, `4b76ac8`), or `pq-glue 0.5.0`:

| File in `7b8b954` | Change | Integration onto `a0d7f77` or `93b2910` |
|---|---|---|
| `src/wikidata/compact.py` | Add `compute_sha: bool = True` to `_check_glued`. | Applies cleanly; default preserves all existing callers. |
| `src/wikidata/parallel.py` | Add `_reclaim_worker_memory()` (`gc.collect()`, `release_unused()`, `malloc_trim(0)`) before `conn.send` in `_serve_heavy`. | Applies cleanly; orthogonal to `_run_heavy` scheduling. |
| `src/wikidata/sort_by_id.py` | `_heavy_worker_env()` (`ARROW_DEFAULT_MEMORY_POOL=system`), parallel `memory_map=True` PyArrow `_read_bucket`, `memory_map=True` RG verify, calibrated `_bucket_memory`, `read_workers` threading, `compute_sha=with_sha` in `_write_and_check_indexed`, and digest reuse in `_pack_file`. | Port the delta directly onto `a0d7f77` or `93b2910` (keeping `qualified`'s `_check_gathered` and `93b2910`'s restart sha256 checks intact). |
