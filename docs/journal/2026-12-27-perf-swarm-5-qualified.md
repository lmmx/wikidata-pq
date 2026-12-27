# Performance swarm 5, qualified: the memory gain holds, most of the wall gain does not reach a release

2026-12-27. Local measurements on one 4-core machine: CI's bench is the authority. This is the readback of the research swarm's combined stack, [2026-12-26-perf-swarm-5.md](2026-12-26-perf-swarm-5.md), on current master. No production code changed. The raw records are in [2026-12-27-perf-swarm-5-qualified/](2026-12-27-perf-swarm-5-qualified).

## Result

- **On the swarm's own corpus and settings the stack is faster and smaller, by less than it reported.** Corrected as below, it takes 15 to 17% less wall time than master, serial or overlapped, where the swarm reported 22 to 26%. With several groups it takes 17% less, as the swarm reported. Peak memory falls by 36 to 44%, which agrees with its 30 to 44%.
- **A release sorts its claims by another path, and there the wall gain is 4.3%** [1.9, 6.7]. That corpus's main claims are just small enough to be sorted in memory, which a release's never are. With every claims file sorted through buckets, as a release does it, finalise takes as long as on master (1.013 [0.986, 1.041]). What is left is the group close, which takes 2.4 times less.
- **The stack as the swarm left it is not fit to merge.** It could write different bytes after a restart, hang for ever after a failed job, and use far more memory than its own limit. These are fixed, with tests, on the unmerged branches below.
- **The output is right.** All 3,023 published files hold master's values in master's order. Two differ in their bytes, the two claims files.
- **CI's bench will show more than a release would gain.** On its workload finalise takes 60% less wall time here, mostly process start-up that a release hardly notices.
- **T2d's shared levels with content-defined chunking add nothing measurable.** An earlier pq-glue patch for the same purpose ("peer G's", below) takes off another 5.5% at 4 CPUs and 10.1% at 2.

## What was measured

| arm | commit | what it is |
|---|---|---|
| master | `afd6549624a37fbae12f94df7d1c389ec84a409e` | pq-glue 0.4.0, polars-genson 1.6.1, as locked. Only CI and docs changed since the swarm's baseline, `c757354` |
| original | `d758059` | the swarm's stack, `8aa04479eae25a17596e0acfc66bcebca7bd0a85`, rebased onto that master without a conflict |
| fixed | `2e21ef6`, `153e4e3`, then `a0d7f77` | the original with the corrections below. The serial runs are of the first, the later ones of the second, and the bucket, bench and last overlapped runs of the third. The three differ in the merger's fallback and in the memory estimate, which chose the same worker counts on this machine's memory |

pq-glue 0.5.0 is published, but master does not use it, so neither do these runs.

- **Machine:** 4 cores of a 2.3 GHz Xeon, 15 GB of memory, no swap. Not the swarm's machine.
- **Corpus:** the swarm's, 598 MB of the 20261214 dump, by its sha256.
- **Runs:** whole pipeline, each in a fresh process and directory, the order rotated by round. Intervals are 95%, on the log ratio paired by round. Other processes took at most 4 CPU seconds in any run.
- **It is the same work:** master and the original stack gave the byte digests the swarm's journal lists, at 4 and at 2 CPUs.

## Measured: the whole pipeline on the 598 MB corpus

Ratios to master. "Peak memory" is the whole process tree's.

| mode, CPUs, rounds | arm | wall | wall, s | CPU | peak memory | peak memory, GB |
|---|---|---|---|---|---|---|
| serial, 4, 6 | original | 0.863 [0.819, 0.910] | 103.1 to 89.0 | 0.906 | 0.694 | 12.9 to 9.0 |
| serial, 4, 6 | fixed | 0.829 [0.775, 0.887] | 103.1 to 85.5 | 0.923 [0.854, 0.997] | 0.593 [0.585, 0.602] | 12.9 to 7.7 |
| serial, 2, 6 | original | 0.851 | 138.9 to 118.2 | 0.869 | 0.633 | 12.1 to 7.6 |
| serial, 2, 6 | fixed | 0.853 [0.815, 0.892] | 138.9 to 118.4 | 0.890 [0.850, 0.932] | 0.563 [0.549, 0.578] | 12.1 to 6.8 |
| overlapped, 4, 4 | fixed | 0.832 [0.775, 0.892] | 109.8 to 91.3 | 0.919 [0.858, 0.985] | 0.636 [0.588, 0.687] | 12.2 to 7.7 |
| several groups, 4, 4 | fixed | 0.828 [0.776, 0.884] | 127.8 to 105.8 | 0.904 [0.841, 0.971] | 0.644 [0.611, 0.679] | 12.0 to 7.7 |
| overlapped, 2, 4 | fixed | 0.854 [0.818, 0.892] | 139.8 to 119.4 | 0.902 [0.867, 0.938] | 0.558 [0.530, 0.589] | 12.2 to 6.8 |

The overlapped runs at 2 CPUs were made twice. A first set of 2 rounds disagreed with itself (0.81 and 0.97), so 4 more were run, and those are the row above.

Peak disk went from 1.21 to 1.32 GB at 4 CPUs (1.093 [1.024, 1.167]).

### On a release's path

`SORT_IN_MEMORY_BYTES` is 8 GiB decoded. The corpus's scholar claims are over it and its main claims just under. A release's are both far over. Lowering it to 4 GiB in every arm sends both through buckets. 4 CPUs, 6 rounds:

| arm | wall | wall, s | CPU | finalise wall | peak memory | largest process |
|---|---|---|---|---|---|---|
| master | | 92.2 | | | 12.8 GB | 2.9 GB |
| original | 0.937 [0.898, 0.978] | 86.4 | 0.879 [0.839, 0.921] | 0.979 [0.935, 1.026] | 0.689 [0.661, 0.719] | 1.558 |
| fixed | 0.957 [0.933, 0.981] | 88.2 | 0.918 [0.889, 0.949] | 1.013 [0.986, 1.041] | 0.529 [0.512, 0.547] | 1.211 [1.179, 1.243] |
| fixed, buckets read by pyarrow | 0.971 [0.947, 0.995] | 89.5 | 0.908 [0.879, 0.939] | 1.037 [1.013, 1.062] | 0.491 [0.486, 0.497] | 1.061 |

An earlier set of 4 rounds, on the head before the last correction, did not resolve the wall: 0.984 [0.874, 1.106]. The machine restarted between the two sets and ran faster after it.

**Where the time goes, in seconds of wall:**

| step | in memory: master | fixed | in buckets: master | fixed |
|---|---|---|---|---|
| closing the main group | 7.1 | 2.8 | 6.9 | 2.8 |
| sorting the main claims | 22.4 | 13.4 | 16.7 | 22.1 |
| sorting the scholar claims (buckets in both) | 25.2 | 24.2 | 23.8 | 22.2 |

- **The sort's gain is on the in-memory path.** It no longer holds a second, sorted copy of the rows.
- **In buckets it does the same work.** A bucket costs 9.3 CPU seconds, against master's 8.8 and the original's 8.3 (11 buckets, one profiled run each). Master sorts all 5 of the main claims' at once, then 4 and 2 of the scholar claims', at 9.5 s each; the stack 2 at once at 5.7 s each. With the cores already busy there is nothing to win.
- **So in buckets the lower peak memory comes from sorting fewer at once**, not from smaller sorts: the largest process is 21% larger than master's.
- **The main claims are slower in buckets here** partly because 5 buckets, 2 at a time, leave the last one alone. A release has hundreds.
- **Other worker counts do not help.** Two, three or four buckets at once with other writer and thread counts gave 0.98 to 1.01 of the stack's own wall, none resolved, and up to 65% more peak memory (3 rounds each).
- **The swarm's machine spent most of these steps in the kernel**, faulting in memory (72 to 96% of the CPU time of the reads, copies and takes it profiled). This one does not, and the savings there were larger for it.

### Under a tight memory limit

With `WIKIDATA_FINALISE_MEMORY_GB=3` and the claims in buckets, 3 rounds, the fixed stack is **slower than master: 1.174 [1.118, 1.233]** (120.6 to 141.5 s). Its estimate then allows one bucket and one row group at a time. Its largest process was 3.0 GB, master's 2.8. Before its estimate counted the row groups written at once, the fixed stack (`153e4e3`) took 101 s where master took 145 s, by using 4.6 GB: one run of each. The original was not run at this limit.

### CI's bench, run here

Bench 18.0.0's PR-tier workload, 4 CPUs, 4 rounds, parity passing in every run. The release figures are the bench's model, not measurements.

| figure | master to fixed | ratio |
|---|---|---|
| finalise wall | 29.5 to 11.9 s | 0.403 [0.369, 0.441] |
| finalise wall, three times the rows | 38.7 to 20.8 s | 0.537 [0.501, 0.574] |
| finalise peak memory | 3.7 to 4.6 GB | **1.252 [1.226, 1.278]** |
| finalise peak memory, three times the rows | 8.2 to 8.1 GB | 0.987 [0.959, 1.016] |
| release ETA, modelled | 3h17m to 2h41m | 0.820 [0.762, 0.882] |
| of it, the pipeline | 70 to 43 min | 0.623 [0.595, 0.651] |
| of it, finalise | 86 to 76 min | 0.882 [0.755, 1.030] |

**Most of finalise's measured gain is start-up.** The bench scales the in-memory threshold down to its sample, so 62 small description keys count as "larger", and master starts a process for each: 35 CPU seconds of imports. The bench times each step only in its run of three times the rows. There that one table goes from 16.4 to 1.7 s (the mean of the 4 rounds). The stack keeps its workers. A release's larger keys take far longer than a start-up. The claims' bucket sorts, which are what grows with a release, take 9.0 s on master and 8.7 s with the stack: no difference that 4 rounds resolve.

The model takes out costs that don't grow with the rows, so its finalise figure is not resolved. Its pipeline figure agrees with the real corpus, where the two pipeline stages take 37% less.

## Predicted for a release

**A few per cent to the low teens less wall time, nearly all of it from closing groups.** 4.3% is the whole pipeline's on the real corpus, by a release's path. 13% is the bench's model with its pipeline part alone (27 of 197 minutes) and nothing for finalise. Neither is a measurement of a release. The swarm's 22 to 26% should not be quoted for one.

Peak memory should fall where a key is sorted in memory, from 12.9 to 7.7 GB on the largest such key here, which is near all of a 16 GB laptop's on master.

## The bytes: what differs and why

The published digest hashes files. It changes when an equal table is encoded differently, so it shows reproducibility, not correctness. Correctness was checked apart, value for value, with master's outputs and each stack's side by side (`exact.py`):

- **3,023 files, the same names and part counts. 3,021 are the same bytes.**
- **All 40,778,355 rows are equal and in the same order**, with the same row group sizes, schemas and their metadata, sorting columns and statistics. Each column chunk has a page index in both or in neither. What the indexes say was not compared, and where pages end elsewhere (below) it must differ.
- **The two that differ are the main and scholar claims.** Of their 8,928 column chunks, 178 made the other choice of dictionary, and 1,212 more have the same dictionary and another size. They are 534.1 MB against master's 534.8.

**The bucket path was checked the same way,** on the final head: again 3,021 files the same bytes, the same two others, and every value equal. There 165 column chunks made the other choice and 1,150 have another size.

**Why.** pq-glue decides whether to keep a column's dictionary from the first 16,384 values of the table it is handed, and the stack hands it other tables: a few row groups, not the whole part file. That explains the 178. The other 1,212 are most likely arrow-rs's content-defined chunking, which counts list elements from the start of the array it is given and so ends pages elsewhere. That second cause is inferred from what peer G found of the chunker, not isolated here. The swarm's journal gives only the first.

**Reproducibility is a separate property, and the original had lost it.** It wrote as many row groups to a call as it had writers, so the bytes depended on the cores, the free memory, and the buckets left at a restart: its digest is `194190e75bf7` at 4 CPUs and `a62650ee6bc1` at 2. The corrected stack encodes each row group alone, so on one sort path its bytes no longer depend on the CPUs, the mode or the memory limit. They do depend on the path, and so on `SORT_IN_MEMORY_BYTES`, as master's do:

| digest | main claims sorted in memory | in buckets |
|---|---|---|
| master | `6ff9c3dc3a0b` | `77bff9342ebb` |
| corrected stack | `31cc60359118` | `28b64d63ff41` |
| original | `194190e75bf7` (4 CPUs), `a62650ee6bc1` (2) | `e4b83933efcc` (4) |

Each is the same in every run of its kind. **Merging changes the claims files' bytes once.**

The swarm's `parity_full.py` compares values but passes a difference in part counts. The file names here cover those.

## What was wrong in the stack, and what was done

| problem in the original | how it was shown | correction |
|---|---|---|
| Bytes depend on the worker count, so a bucket sorted again after a restart is other bytes | `test_sort` fails when its small tables are sent down the new path | each row group encoded and checked alone, then glued and compared byte for byte |
| `_check_sort` compared pyarrow's take with itself, so the new Rust gather was unchecked | by reading | `_check_gathered`: the row count, the whole id column, and 64 rows of each row group in every column |
| A failed job hangs finalise for ever, if another worker's result is large | reproduced; master raises | the pool drains its workers, and a killed worker is an error naming its job |
| Idle workers' memory was not counted, and 24 row groups were read at once | by reading and by test | idle workers are ended when the budget needs the room; 4 at once |
| A bucket's estimate ignored how many row groups it writes at once | by reading. In the first corrected stack, which had the same estimate, by the 3 GB run: 4.6 GB where 2.7 was estimated | the estimate counts them, and the worker counts are chosen to fit |
| The Rust merger held a key's whole compressed bytes, and its fallback to Python failed on its own leftovers | `test_fused_close` fails on the original | read a part at a time; the partial files removed first |

**Tests on the fixed head:** 15 suites pass (corrected the same day from 16: `test_partitioning` had no data to test), among them the malformed fields, schema evolution, kills and restarts, overlap and cross-run ones. After the last correction the sort and finalise suites were run again (42 and 67 checks). All the suites pass on top of the two sha256 commits below too. There the sort (45), finalise (67), split damage and early finalise suites were run after the last correction, and the others before it. `cargo test` passes and is empty: the extension has no Rust tests, so the swarm's note that it passed shows only that it builds. The new Rust is tested from Python (`test_fused_close`, `test_gather`).

**Checks kept:** pyarrow still reads back every row group and compares every value. That check is of the file against the gathered rows, so it does not cover the gather itself.

## Each mechanism

| mechanism | verdict here |
|---|---|
| T2a, the group merger in Rust | **keep.** All of the wall gain on the bucket path here. The same bytes as the Python's |
| T4, worker counts by affinity, and a pool that keeps its workers | **keep, corrected.** Most of the bench's gain, little of a release's |
| T5, one read for the glue check and the sha256 | **keep** |
| T3, a poll that backs off | **keep.** Small |
| T2c, gather and write a row group at a time | **keep, corrected.** The in-memory path's gain in memory and time. None on the bucket path |
| T2b, buckets read by pq-glue in batches | **keep, narrowly.** Against pyarrow's reads: wall 0.986 [0.964, 1.008], finalise 0.977 [0.952, 1.002], peak memory 1.077 [1.047, 1.108]. Without it finalise is slower than master. #110 tried this design and CI showed no gain |

**Rejected by the swarm, and still rejected:** parsing and allocation work (T1, under 0.5% to win), `polars.sort()` on whole claims (out of memory at 16 GB), linking a table's runs in threads (2x slower under the interpreter's lock), and writing tables while others sort (failed its overlap test twice).

**Rejected here:** T2d (below), and the original's waves of row groups, which cost reproducibility for 2.1% of wall [−0.4, 4.7].

## Shared levels with content-defined chunking, kept apart

T2d is preserved as it was built, with its test, on lmmx/pq-glue `research/swarm5-t2d-shared-levels-cdc` at `2d71a9337789d3ee6778664872081ed4486c218b`, from `c67fc9961f232a512bb641b3c5adb70ba1a2afe3`. "Peer G's" is a patch from an earlier finalise swarm, of 24 December, which does the same job another way. It is now on lmmx/pq-glue as `c2a5a4c1b01a4993351e79c656e873b7e761286f` (branch `claude/project-thread-carqvn`), ported to 0.5.0. The version timed here is the one for 0.4.0, a local commit, `5a90eb2`. Both on top of the fixed stack (`153e4e3`, with `shared_levels=True` in its two claims writers), 6 rounds each:

| arm | CPUs | wall | CPU | finalise wall | bytes |
|---|---|---|---|---|---|
| T2d | 4 | 0.998 [0.956, 1.042] | 0.997 | 1.008 [0.983, 1.034] | other than without it |
| T2d | 2 | 0.980 [0.931, 1.033] | 0.980 [0.927, 1.037] | 0.996 [0.952, 1.041] | |
| peer G's | 4 | 0.945 [0.911, 0.980] | 0.926 [0.890, 0.963] | 0.921 [0.883, 0.961] | the same as without it |
| peer G's | 2 | 0.899 [0.856, 0.945] | 0.892 [0.845, 0.941] | 0.855 [0.819, 0.892] | the same |

- **T2d's reported 3.9% and 6.0% are not reproduced.** It shares levels only for columns too small for the chunker to split, and gives the rest to arrow-rs whole.
- **Peer G's shares them for nearly all**, by repeating arrow-rs's chunking itself. That is its risk: it has to follow a private part of arrow-rs.
- **It is a later step.** These gains are of pq-glue 0.4.0, and may not carry over to 0.5.0. The port needs its own measurement, and a pq-glue release.

## Integration and CI plan

**On hold since 27 December, by Louis's decision.** Heavy CI waits, and a narrower candidate (the group merger, the pool and the poll alone) is to be tested locally first. This is the plan as it was proposed: two pull requests, one heavy CI campaign, and no pq-glue change in either.

1. **The two sha256 checks first**, a correctness fix from another thread: a restart reuses a sorted scratch file, and accepts a split's chunk, by sha256 and not by size (`7a04e91`, `4b76ac8` here). They touch the same restart code. The stack is already built on them, with one conflict resolved in `_sort_bucket`, and every suite passes. The timings above are without them: what their hashing costs is for their own pull request's bench to show.
2. **The corrected stack as one pull request**, on top: `93b2910c5f02781d542cb1b1568d075d9cb08baf`, whose `src` tree is `1736bf6a802ad21cfa6c979265e750350f3a8ec8` and `reshape` tree `d3825ac714da4bea9d5d2ce7e0e0d0859f17848c`, with the label `bench:full`. The pull request drops the swarm's journal and `scripts/swarm5` from it, and keeps those two trees. One campaign, because the parts were measured together and depend on each other: the sort's memory needs the pool's budget.

**Merge only if all of these hold:**

- parity, every check, and `no-ai-attribution` pass at the exact head;
- the release ETA or the pipeline ETA improves with its interval clear of zero. The measured finalise wall alone does not count, as most of it is start-up. This is stricter than the standing rule, not looser;
- the claims' bucket sorts, on three times the rows, are not slower beyond noise;
- the higher finalise peak on the small run (about 25%, 3.7 to 4.6 GB here) is accepted by Louis as a trade, or fixed.

**If the bucket sorts come out slower on CI**, the fallback is the group merger, the pool and the poll alone. They should hold the wall gain measured on the bucket path here, with none of the sort's risk. The memory gain is then given up.

**Risks that remain:**

- The gather is checked whole only for the ids. The other columns are sampled, 64 rows a row group, backed by tests against pyarrow's take.
- A machine with little free memory is slower than on master.
- The extension gains the Arrow crates as dependencies, so its build is longer. How much on CI is not measured.
- About 1,600 lines of new Rust to maintain, with the merger's Python kept as the fallback.
- The claims files' bytes change once.
- Everything here is one machine and one 598 MB corpus. A machine with many cores was not measured, and the worker choice there is a model.

Both states of the stack were pushed as research branches on 27 December, at Louis's request (below). No pull request is open for either.

## Research branches

All on lmmx/wikidata-pq, unmerged:

| branch | commit |
|---|---|
| `research/swarm5-qualified`: the fixed stack, as timed | `a0d7f775214a0942e7393760616669d28dc94db5` |
| `research/swarm5-qualified-on-sha256`: the same on the sha256 checks | `93b2910c5f02781d542cb1b1568d075d9cb08baf` |
| `research/swarm5-combined` | `8aa04479eae25a17596e0acfc66bcebca7bd0a85` |
| `research/swarm5-ledger` | `cc51d7d03cd965a24b89d594af535380199dfdde` |
| `research/swarm5-t2-parquet-datamove` | `e7772d4ce3ed9b57ec2d63b924be85383f2d90eb` |
| `research/swarm5-t3-overlap-backpressure` | `77c52f9af1ea5430e90ae600d685b2f3b0821720` |
| `research/swarm5-t4-mem-concurrency` | `a5b6538e0e865bfead47370b761ce325f51c3377` |
| `research/swarm5-t5-merge-finalise` | `ea74e967a13158393957c9bc1c6331b9c9b45154` |
