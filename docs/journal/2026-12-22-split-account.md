# The split's limit is its parse workers, not its decoder (mibz2 0.5.35)

2026-12-22. Follows #243, the bump from mibz2 0.5.7 to 0.5.35. The registration, its additions and the results as they came are on #97, from [this comment](https://github.com/lmmx/wikidata-pq/issues/97#issuecomment-7966129419).

## Result

- **The bump (#243) saves CPU. No gain in the split's wall is shown.** CI's full tier has split CPU −2.3% ±0.3% and its wall within noise.
- **The split waits on its parse/write workers.** Both are busy about 99% of the steady window, under either decoder, while 2.7 to 3.2 of the 4 cores are in use.
- **More decoder slots, or fewer decoder threads, gain nothing clear.**
- **A third parse worker with a smaller pending window passes the registered gates:** wall 0.757 [0.712, 0.804], CPU 0.984, peak anonymous memory 1.038. **CI then rejected it** (#245): no wall gain there, and more CPU and memory. See [the third worker on CI](#the-third-worker-rejected-on-ci-245).
- **A smaller pending window alone, with today's two workers, more than halves the split's peak memory here** (5.9 → 2.8 GB), with no statistically resolved change in wall or CPU. **Merged as a memory-use improvement** (#246), not a throughput one. See [the window alone](#the-window-alone-merged-246).
- **While the dump is still downloading, the gain is capped by the download.**

**The investigation is closed** (2026-12-23). It leaves the split's worker counts and decoder settings as they were, a newer decoder that costs less CPU, and a smaller pending window. No change to the split's throughput is shown on CI.

## Method

- **Machine:** a 4-core container, one thread a core. Not the workstation; nothing was queued there. Local figures are indicative, and CI is the authority.
- **Corpus:** 598,475,436 bytes of the 20261214 dump, 24 windows of 25 MB spread across it, made by `bench/full/splice.py`. 21,410 of its blocks are the dump's own, bit for bit, and 86 at the windows' edges are re-encoded. It decodes to 11.07 GB. Its ranges and sha256 are in `2026-12-22-split-account/corpus.json`.
- **Runs:** each is the real `dump.split()` in a fresh process and directory, in balanced order (`scripts/split_account/driver.py`). For the account and the sweeps nothing under `src/` was changed: the harness wraps the stages and sets the worker count, slots and window from outside.
- **Parity:** every run's 1,963 files (chunks, built tables, manifests) are hashed. All runs of a corpus, in all sets, gave the same digest.
- **Backpressure:** the main workload holds the pending window to 1 GiB, so that 11 GB of JSON fills it as a release's 1 TB fills the shipped 4 GiB. The shipped window is measured too.
- **Intervals:** 95%, on the log ratio paired by round. Four rounds make wide ones. The sweeps' many comparisons are not adjusted for, so they only choose.

## The bump

0.5.35 over 0.5.7:

| run | pairs | wall | CPU | peak RssAnon |
|---|---|---|---|---|
| first, 1 GiB window | 6 | 0.945 [0.900, 0.992] | 0.868 [0.830, 0.907] | 0.963 [0.943, 0.983] |
| again, 1 GiB window | 4 | 0.981 [0.941, 1.023] | 0.893 [0.862, 0.925] | 0.968 [0.929, 1.008] |
| shipped 4 GiB window | 6 | 1.000 [0.951, 1.051] | 0.907 [0.863, 0.953] | 0.990 [0.976, 1.004] |

**The first run's wall gain did not replicate.** #243's description and squash message quote that run alone; read them with this table.

The saving is the decoder's code. 0.5.7 held to 3 threads costs what it does at 4: wall 1.020 [0.955, 1.089], CPU 1.023 [0.959, 1.091]. (0.5.35, asked for 4 threads on one CPU a core, runs 3 lazy workers.)

## Where the time goes

Medians of the first bump run. **CPU seconds**, which add up across threads:

| stage | 0.5.7 | 0.5.35 |
|---|---|---|
| feeding compressed bytes | 0.3 | 0.3 |
| decoding: block scanner | 4.9 | 3.1 |
| decoding: workers | 30.6 | 14.2 |
| main thread (line assembly, batching) | 7.4 | 7.2 |
| parse workers' own threads | 65.3 | 61.5 |
| – of which reshaping | 47.1 | 44.4 |
| – of which compressing and writing | 17.0 | 16.2 |
| writer pools (compression) | 44.1 | 42.5 |

**The main thread's wall seconds**, which are disjoint; the other threads' stages overlap them and are not added:

| the main thread is | 0.5.7 | 0.5.35 |
|---|---|---|
| waiting for the decoder | 15.1 | 6.2 |
| copying decoded bytes | 1.4 | 1.3 |
| cutting lines | 6.7 | 6.9 |
| blocked on the full window | 24.2 | 29.3 |
| draining the last chunks | 4.6 | 4.2 |

- The feeder is blocked by the decoder for 42 to 45 s: it is never short of bytes from a whole dump.
- The faster decoder's saved wait turns into a longer block on the window. Hence CPU saved and no wall.
- Time to the first record: 31 → 23 ms.

## The choosing sweeps

0.5.35, 4 rounds, ratios to 2 parse workers and a 1 GiB window:

| arm | wall | CPU | peak RssAnon |
|---|---|---|---|
| 4 slots a decoder worker | 0.971 [0.910, 1.036] | 0.963 [0.904, 1.025] | 1.020 [0.953, 1.092] |
| decoder set to 2 threads | 1.032 [0.908, 1.172] | 1.125 [1.002, 1.263] | 1.004 [0.976, 1.033] |
| decoder set to 3 threads | 1.037 [0.945, 1.139] | 1.111 [1.027, 1.201] | 1.007 [0.944, 1.074] |
| 3 parse workers | 0.761 [0.683, 0.849] | 0.987 [0.889, 1.095] | 1.163 [1.124, 1.202] |
| 3 parse workers, 2 writer threads | 0.802 [0.727, 0.885] | 0.983 [0.904, 1.070] | 1.149 [1.070, 1.233] |
| 3 parse workers, 2 decoder threads | 0.783 [0.717, 0.855] | 1.062 [0.976, 1.156] | 1.139 [1.068, 1.214] |
| 4 parse workers, 2 decoder threads | 0.762 [0.695, 0.835] | 1.073 [0.984, 1.170] | 1.319 [1.278, 1.360] |

A second sweep, added to the registration before its data, looked for the third worker's memory in the window:

| 3 parse workers, window | wall | peak RssAnon | all three busy |
|---|---|---|---|
| 1 GiB | 0.750 [0.695, 0.808] | 1.186 [1.123, 1.253] | 98% |
| 768 MiB | 0.753 [0.676, 0.839] | 1.096 [1.052, 1.142] | 98% |
| 512 MiB | 0.825 [0.705, 0.966] | 0.968 [0.934, 1.004] | 56% |

## The candidate, confirmed

Fixed on #97 before its runs: `os.cpu_count() - 1` parse workers, and a window of 216 MiB a worker, at most 4 GiB. Here that is 3 workers and 648 MiB. 6 fresh rounds:

| the candidate over | wall | CPU | peak RssAnon |
|---|---|---|---|
| 2 workers, 1 GiB (the registered control) | 0.757 [0.712, 0.804] | 0.984 [0.927, 1.045] | 1.038 [0.996, 1.081] |
| 2 workers, 4 GiB (as shipped) | 0.734 [0.676, 0.798] | 0.960 [0.889, 1.036] | 0.489 [0.474, 0.503] |

- **Every gate is met.** Memory's is met by its estimate (+3.8% against +5%); its interval reaches +8.1%.
- **Against the shipped split** it takes 51.3 → 37.2 s and 5.9 → 2.9 GB. The worker gives the wall and the smaller window gives the memory: 2 workers do no better with 4 GiB than with 1 GiB (wall 1.030 [0.961, 1.104]).
- Time to the first record is 20 → 25 ms, 1.210 [0.996, 1.469]: unresolved, and milliseconds.

**With the dump still downloading** (a `.part` growing at 14.5 MB/s, 4 rounds, against the shipped split): wall 0.910 [0.823, 1.007], within noise. The decoder finishes with the download in both arms (1.001 [1.000, 1.003]), so what is left to save is the drain after it, 5.0 → 1.0 s. The overlap itself is intact. A faster link or a dump already on disk gets more of the gain.

## The third worker, rejected on CI (#245)

**First version (`e00f7ff`): the confirmed candidate above.** CI's slice is 4 chunks of large entities, about 400 MB of lines each. A 648 MiB window holds one of those, so one worker ran: split wall 5.46 → 6.34 s, +16.0% ±10.1%, slower in all 6 pairs. The 598 MB corpus could not show it, as its chunks average 130 MB. Reproduced here on two 33,220-entity samples of the same dump, 6 rounds each, over the shipped split:

| sample | arm | wall | CPU | peak RssAnon |
|---|---|---|---|---|
| large entities (over 22 kB) | first version | 1.239 [1.189, 1.291] | 0.966 [0.939, 0.994] | 0.720 [0.709, 0.730] |
| large entities | 3 workers, 4 GiB | 0.807 [0.757, 0.860] | 1.031 [1.014, 1.049] | 1.233 [1.192, 1.275] |
| ordinary entities | first version | 0.838 [0.742, 0.947] | 0.995 [0.929, 1.065] | 1.178 [1.100, 1.262] |
| ordinary entities | 3 workers, 4 GiB | 0.822 [0.744, 0.909] | 1.010 [0.959, 1.064] | 1.162 [1.063, 1.269] |

**Second version (`81b9b70`): each worker always gets a batch**, within 4 GiB. Here, 6 rounds each:

| second version over | wall | CPU | peak RssAnon |
|---|---|---|---|
| 2 workers, 1 GiB, 598 MB corpus (registered) | 0.765 [0.736, 0.796] | 0.993 [0.953, 1.035] | 1.059 [1.017, 1.102], gate 1.05: missed |
| the shipped split, 598 MB corpus | 0.762 [0.725, 0.801] | 0.991 [0.952, 1.032] | 0.496 [0.472, 0.521] |
| the shipped split, large entities | 0.828 [0.781, 0.878] | 1.039 [0.982, 1.100] | 1.238 [1.192, 1.285] |

CI's full tier on it, 3 rounds:

| figure | before → after | change |
|---|---|---|
| split wall | 4.73 → 4.66 s | within noise |
| split and both pipelines at once, wall | 8.95 → 9.03 s | within noise |
| dump on disk to output on disk, modelled | 3h38m05s → 3h35m06s | within noise |
| split CPU | 12.4 → 13.7 s | +10.6% ±2.2% |
| split peak RSS | 3.00 → 3.23 GB | +7.4% ±2.4% |
| peak RSS, split and both pipelines at once | 3.40 → 3.62 GB | +6.3% ±2.4% |

Nothing improves beyond noise, so it is rejected. The likely reason is the runners' 2 cores of 2 threads: the third worker shares a core where here it had an idle one. That is inferred, not tested. On a machine with 4 or more physical cores the worker may well be worth having, and the bench can't confirm it.

## The window alone, merged (#246)

The controls of both confirmations had 2 workers use half the memory with 1 GiB that they do with the shipped 4 GiB, at the same wall. So a new candidate was fixed on #97 before its runs ([the comment](https://github.com/lmmx/wikidata-pq/issues/97#issuecomment-7970417107)): the workers unchanged, a window of 512 MiB a worker, at most 4 GiB, and always a batch for each worker. That is 1 GiB on 4 CPUs, and today's window from 10 CPUs (8 workers) up.

The change itself over the shipped split, 6 fresh rounds each:

| corpus | wall | CPU | peak RssAnon |
|---|---|---|---|
| 598 MB | 1.008 [0.969, 1.048] | 1.012 [0.972, 1.053] | **0.473** [0.457, 0.490], 5,890 → 2,795 MB |
| large entities, 4 chunks | 0.959 [0.908, 1.013] | 0.970 [0.941, 1.001] | 0.977 [0.951, 1.003] |

- **Every gate is met:** memory at least 5% lower on the 598 MB corpus, wall and CPU no more than 2% higher on either by their estimates, identical files. The intervals still allow a wall up to 4.8% longer on the first.
- **It saves memory, not time.** The lines past each worker's next batch only wait.
- **CI can't show the saving.** Its 4 chunks are 1.3 GB of lines and cannot exercise the original 4 GiB limit. It can show harm.

CI's full tier on `fa4f1b0`, 3 rounds, parity passed (with the misfit chunk and the new claims field):

| figure | before → after | change |
|---|---|---|
| split wall | 5.53 → 5.36 s | within noise |
| split CPU | 14.6 → 14.2 s | within noise |
| split peak RSS | 2.96 → 2.96 GB | within noise |
| split and both pipelines at once, wall | 9.91 → 9.94 s | within noise |
| split and both pipelines at once, peak RSS | 3.36 → 3.38 GB | within noise |
| release wall, modelled, 7 MB/s link | 10h12m02s → 10h11m55s | within noise |
| release wall, modelled, 30 to 120 MB/s links | | −0.7% ±0.3% to −0.9% ±0.6% |
| peak RSS, the process step finding a new claims field | 1.768 → 1.811 GB | +2.4% ±0.4% |

The last two rows exclude zero, and neither is claimed as an effect: the table has dozens of rows, no measured split figure moved, and the process step doesn't use this window.

**Decision (Louis, 2026-12-23): merged for its memory.** The case is the local figure, 5.9 → 2.8 GB on the 598 MB corpus, with no statistically resolved change in wall. No throughput improvement is claimed, and the worker counts stay as they are.

## Not shown

- **Machines with more than 4 CPUs.** Both rules there are extrapolations. The window's is today's 4 GiB from 10 CPUs up.
- **SMT.** CI's runners have 2 cores of 2 threads, and ask for 2 decoder threads.
- **The window's saving with the pipeline alongside.** Measured only with the split alone.
- **The pipeline alongside.** In an overlapped release the pipeline's workers share these cores, and a third parse worker may take time from them. CI's overlapped wall was the test, and #245 did not improve it.
- **CI's split ETA** is its CPU over the cores, so it can't show a gain in wall.

## To repeat

```
python scripts/split_account/driver.py --src src --dump win.json.bz2 --out runs --rounds 6 \
  ctl,HARNESS_MAX_PENDING_BYTES=1073741824 ship \
  cand,HARNESS_WORKERS=3,HARNESS_MAX_PENDING_BYTES=679477248
python scripts/split_account/account.py runs/runs.jsonl --control ctl
```

`ext=DIR` in an arm imports another build of `wikidata_reshape`, as the bump's runs did, and `src=DIR` runs another checkout's `src/`, as the last sets did. In `four`, `big`, `big2` and `confirm2` the arm `cand` is #245's version of the time; in `win-big` and `win-full` it is the window alone. The raw records of every set are in `2026-12-22-split-account/`. `smoke.jsonl` is the harness's own check, one round, left out of every figure here.
