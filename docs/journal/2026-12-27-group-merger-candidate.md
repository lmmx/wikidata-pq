# The group merger, the pool and the poll alone, and shared pages on pq-glue 0.5.0

2026-12-27. The narrower candidate that [the qualification of performance swarm 5](2026-12-27-perf-swarm-5-qualified.md) left as its fallback, built and measured on its own. Local measurements on one 4-core machine: CI's bench is the authority, and none of this has run on it. No production code changed. The raw records are in [2026-12-27-group-merger-candidate/](2026-12-27-group-merger-candidate).

## Result

- **The narrower candidate is the one to integrate.** It takes 7.1% less wall time than master [6.2, 8.1] with the claims sorted through buckets, as a release sorts them, and 5.9% less [3.8, 7.9] with the main claims sorted in memory. Its peak memory is master's.
- **It publishes master's files, byte for byte,** in every run here.
- **The swarm's full stack shows no gain on a release's path today.** Its wall time there was 1.008 of master's [0.964, 1.054], which does not settle it: the earlier readback had 0.957 [0.933, 0.981]. What is settled today is that its finalise takes 9% longer there [5, 14]. It wins where the main claims fit in memory: 16.6% less wall time and 35% less peak memory.
- **pq-glue 0.5.0 with shared pages ported to it takes off another 5.7% [4.8, 6.5],** again with the same bytes. The upgrade is not the cause: against 0.5.0 as released they take off 6.2% [5.4, 7.0]. Together the two take 12.4% less wall time than master [12.0, 12.8]. That needs a pq-glue release first.
- **The full stack's slowdown under a 3 GB limit is explained,** and the narrower candidate does not have it.

## The candidate

| | commit | on |
|---|---|---|
| timed | `8c8059a43189d64179160b6015e8572d8cff496b` | master `afd65496` (what changed on master since is CI and docs) |
| to integrate | `5c3902172b006731aaaeb8e8430f87715b281ad4` | the six integrity commits, `f5408dc7`, on master `e938042d` |

The two hold the same change. **Neither is on GitHub, nor is `f5408dc7`:** they are local commits, kept as git bundles with the project's files (`swarm5-qualify/narrow/narrower.bundle` and `narrower-on-integrity.bundle`). The change has three parts:

- **The group merger:** a group's key files are merged from the split's row groups by the extension, not in Python under the interpreter's lock. The Python stays as the fallback. No new Rust dependency.
- **The pool:** finalise's heavy workers are kept for another job, and not started again for each.
- **The poll:** waits look again after 50 ms, then less and less often, up to half a second.

The sort, its checks, pyarrow's readback of every row group, the settings and the numbers of workers are master's. The threads that copy a group's row groups now follow the cores the process may use, not the machine's.

**The swarm's lower worker default was taken out.** The first version of the candidate still had it (a worker a core, not 6). On 4 cores it left the fifth of the main claims' five buckets to run alone, which cost 3.3 s and hid the gain: 0.982 [0.937, 1.028].

## Measured: the whole pipeline on the 598 MB corpus

Method, machine and corpus as in the earlier readback: whole runs in fresh processes, the order rotated by round, 95% intervals on the log ratio paired by round. In any run the other processes took at most 2.4 CPU seconds, and 7.0 in the first set. The machine was started again before today's runs, so compare ratios across the days, not seconds. "With shared pages" is the candidate with the ported pq-glue and `shared_levels=True` in finalise's writer.

### Through buckets, as a release sorts its claims

`SORT_IN_MEMORY_BYTES` lowered to 4 GiB in every arm.

| CPUs, rounds | arm | wall | wall, s | CPU | finalise wall | peak memory |
|---|---|---|---|---|---|---|
| 4, 8 | candidate | **0.929 [0.919, 0.938]** | 108.5 to 100.8 | 0.952 [0.943, 0.962] | 0.969 [0.957, 0.981] | 1.012 [0.991, 1.034] |
| 4, 8 | with shared pages | **0.876 [0.872, 0.880]** | 108.5 to 95.0 | 0.882 [0.876, 0.888] | 0.883 [0.876, 0.890] | 0.960 [0.913, 1.009] |
| 2, 4 | candidate | 0.955 [0.939, 0.970] | 160.4 to 153.1 | 0.967 [0.947, 0.986] | 0.974 [0.957, 0.991] | 0.979 [0.892, 1.075] |
| 2, 4 | with shared pages | 0.880 [0.862, 0.899] | 160.4 to 141.2 | 0.886 [0.868, 0.904] | 0.860 [0.850, 0.871] | 1.020 [0.919, 1.131] |
| 4, 3, a 3 GB limit | candidate | 0.986 [0.974, 0.997] | 146.4 to 144.2 | 0.971 [0.955, 0.987] | 1.025 [1.008, 1.043] | 0.859 [0.781, 0.945] |
| 4, 3, a 3 GB limit | with shared pages | 0.923 [0.888, 0.959] | 146.4 to 135.1 | 0.897 [0.864, 0.930] | 0.935 [0.903, 0.967] | 0.866 [0.757, 0.990] |

An earlier set had the full stack in it, and the candidate with the lower worker default. It was stopped in its sixth round, so two arms have 5:

| arm | wall | finalise wall | peak memory |
|---|---|---|---|
| full stack | 1.008 [0.964, 1.054] | 1.092 [1.047, 1.140] | 0.613 [0.599, 0.627] |
| full stack with shared pages (5 rounds) | 0.950 [0.920, 0.982] | 1.004 [0.960, 1.051] | 0.602 [0.578, 0.627] |
| candidate, lower worker default | 0.982 [0.937, 1.028] | 1.045 [0.999, 1.093] | 0.957 [0.918, 0.998] |
| the same with shared pages (5 rounds) | 0.919 [0.856, 0.987] | 0.938 [0.861, 1.021] | 0.912 [0.874, 0.951] |
| the same on pq-glue 0.5.0 as released | 0.953 [0.929, 0.978] | 1.008 [0.978, 1.039] | 0.950 [0.930, 0.970] |

A set between the two is not used: other work on the machine took 60 to 76 CPU seconds of three of its 8 runs (`void-buckets-4cpu.jsonl`). The candidate was corrected after it.

### With the main claims sorted in memory

The settings as they are, 4 CPUs, 4 rounds. A release's claims are never sorted so.

| arm | wall | wall, s | finalise wall | peak memory |
|---|---|---|---|---|
| candidate | 0.941 [0.921, 0.962] | 108.4 to 102.1 | 0.980 [0.956, 1.004] | 0.997 [0.918, 1.082] |
| with shared pages | 0.877 [0.870, 0.884] | 108.4 to 95.1 | 0.881 [0.875, 0.886] | 1.012 [0.978, 1.047] |
| full stack | 0.834 [0.825, 0.842] | 108.4 to 90.4 | 0.831 [0.820, 0.842] | 0.652 [0.614, 0.693] |

### Where the time goes

Seconds of wall, through buckets, 4 CPUs, 8 rounds:

| step | master | candidate | with shared pages |
|---|---|---|---|
| closing the main group | 7.8 | 3.2 | 3.2 |
| closing the scholar group | 2.0 | 1.6 | 1.6 |
| sorting the main claims | 22.9 | 22.2 | 19.8 |
| sorting the scholar claims | 25.5 | 24.6 | 21.1 |

About two thirds of the candidate's gain is the closing of groups. Most of the rest is in finalise, where the pool is what changed. That is inferred: the parts were not timed apart.

### CI's bench, run here

Bench 18.0.0's PR-tier workload, 4 CPUs, 3 rounds, parity passing in every run.

**Measured:**

| figure | master to candidate | ratio |
|---|---|---|
| end-to-end wall | 40.4 to 20.1 s | 0.497 [0.460, 0.536] |
| end-to-end CPU | 100.5 to 46.8 s | 0.466 [0.438, 0.495] |
| finalise wall | 33.6 to 14.4 s | 0.429 [0.415, 0.443] |
| finalise wall, three times the rows | 43.6 to 24.4 s | 0.559 [0.552, 0.567] |
| finalise peak memory | 3.7 to 3.7 GB | 1.005 [0.962, 1.049] |
| finalise peak memory, three times the rows | 8.3 to 8.2 GB | 0.996 [0.944, 1.052] |

**These halvings are not a release's.** The bench's small sample makes master start a worker for each of dozens of small keys, and that start-up is most of what is saved. The real corpus above is the better guide. The full stack's 25% higher finalise peak on this workload is not here.

**Modelled by the bench, not measured:** the pipeline ETA of a release, 76 to 45 minutes (0.591 [0.562, 0.622]); its finalise ETA, 0.980 [0.934, 1.027], and the whole, 0.850 [0.846, 0.854], neither of which applies as it stands (below).

## Predicted for a release

**About 5 to 7% less wall time for the candidate, and more with shared pages. This is a guess from the runs above, not a measurement of a release and not a model's figure.** Closing groups and encoding claims grow with the rows, as the rest does. The start-ups saved do not, so their share will be smaller there.

**The bench's modelled finalise ETA, and the release ETA that includes it, do not apply to this change.** `bench/release.py` adds a worker's start for every claims job of a release, and here a worker takes several, while its last job left it little memory and the budget has room. The figures to judge it by are the measured ones on the real corpus, and the modelled pipeline ETA.

## The 3 GB limit

The candidate's finalise takes 2.5% longer than master's under the limit [0.8, 4.3], and the whole run still less. Its workers' leftover memory rarely fits beside a next job there, so most jobs start a worker, as on master.

Under `WIKIDATA_FINALISE_MEMORY_GB=3` the full stack was 17% slower than master, in [the earlier readback](2026-12-27-perf-swarm-5-qualified.md) (1.174 [1.118, 1.233]). One profiled run of each (11 buckets) shows why: a bucket takes 10.2 s, against master's 7.0. Of that, encoding is 4.3 s against 1.4. The stack may then hold only one row group at a time, and pq-glue's content-defined chunking encodes row groups side by side, not a row group's columns. So one core encodes while the others wait, as far as the times tell. Master hands it the whole bucket. Reading (2.2 and 2.0 s) and the readback (2.4 and 2.3 s) are alike.

## Output

- **The candidate's published digest is master's:** `6ff9c3dc3a0b` with the main claims in memory, in every run at 4 CPUs; `77bff9342ebb` in buckets, in every run at 4 and 2 CPUs and under the limit. With shared pages it is the same. The digest is over every published file's bytes, so the 3,023 files, their part counts, schemas, row order and values are master's too.
- **Damaged footers:** 7,239 were tried, of bits flipped and of sizes no file has. Each was refused, or merged into the bytes the Python gives. None crashed the process.

- **The joined candidate,** `5c390217`, was run whole once on each path, and gave master's digest on both. It was not timed against master.

A first run of it was killed for want of memory. The cause was not the candidate: 3 GB was held by worker processes that the restart suites had left. **Master leaves them too:** when finalise is killed outright, the workers of its shared pool stay, about 250 MB each. Each holds both ends of the pipe it waits on, so it never sees its parent gone. The heavy workers end by themselves, on master and here. After such a kill, look for them before running again. The in-memory sort peaks near 12 GB on this corpus, on master as here, which leaves a 16 GB machine little room.

## What the review found

An independent review of the first version found two faults that had to be fixed, both in the swarm's merger:

| fault | correction |
|---|---|
| It opened every file of a group at once, so a group over the open-file limit failed at every rerun. The Python on master had a guard | files are kept open only within a quarter of the limit, and otherwise opened for each read |
| A damaged footer could panic or abort the process, past every handler, so the message naming the damaged file was never shown | every size, count and offset is bounded by the file, nesting is limited, and any fault is a `ValueError` that the close acts on |

It also found that memory left in a reused worker was not in the budget (now counted with its next job), and that some failures were reported without their cause. It then found the corrected version ready for a pull request, with two smaller gaps, since closed.

A review of the port compared 20,300 random files written with the option on and off, and 3,000 against 0.5.0 as released: no difference. It noted that a large column without a dictionary takes more memory than arrow-rs's encoder: 639 MB against 424 on one 180 MB column. wikidata-pq's one such claims column, `statement_id`, has an encoding of its own and does not go that way.

**Tests:** 16 suites pass on `5c390217`: restarts, kills and overlap, both sets' finalise across runs, malformed fields and schema evolution, the damaged-file suites of the integrity commits (`test_split_damage`, `test_handover`), and new ones for the faults above, in `test_fused_close` (94 checks) and `test_finalise` (65). `test_partitioning` was run too, but tests nothing without a file that is not here. The earlier readback counted it, and is corrected.

## Shared pages

lmmx/pq-glue `claude/project-thread-carqvn`, `c2a5a4c1b01a4993351e79c656e873b7e761286f`, on 0.5.0. It repeats arrow-rs's content-defined chunker to find where the pages end, so columns with the same levels share them, and it samples for dictionaries at less cost. The two were not measured apart.

- **The gain on 0.5.0 is its own measurement,** not the 5.5% found on 0.4.0. The table's ratio is over master, which is on 0.4.0. So the candidate was also run on 0.5.0 as released, against the same with shared pages (through buckets, 4 CPUs, 6 rounds): wall 0.938 [0.930, 0.946], CPU 0.919 [0.913, 0.926], finalise wall 0.910 [0.902, 0.918].
- **T2d is rejected.** It added nothing measurable on 0.4.0 ([the readback](2026-12-27-perf-swarm-5-qualified.md)), and this does the same job. It is kept on `research/swarm5-t2d-shared-levels-cdc`.
- **The risk:** it follows a private part of arrow-rs. pq-glue's tests compare the bytes with the version in its lock file, so an upgrade that changes the chunker fails there.

## Integration and CI plan

Nothing here has a pull request. Heavy CI waits for Louis.

1. **The integrity commits,** `f5408dc7`, from their own thread. The candidate is on top of them. Their checks read the merger's inputs and outputs, so it does not weaken them.
2. **The candidate,** `5c390217`, as one pull request with one CI campaign. Merge if parity and the attribution check pass at the exact head, the modelled pipeline ETA improves with its interval clear of zero, and no other figure gets worse beyond noise. The bench's measured wall and CPU do not count alone, as most of what they save is start-up, and the modelled finalise ETA does not count either way. This is stricter than the standing rule.
3. **Shared pages,** later and apart: a pq-glue pull request and release, then `shared_levels=True` and the new version in wikidata-pq, with a campaign of its own.

**Risks that remain:**

- One machine and one 598 MB corpus. A release has hundreds of buckets and groups of hundreds of files.
- A worker given no memory estimate (bucketing, claims' refs) can carry up to 1 GB from one job to the next. Peak memory did not rise here.
- About 1,100 lines of Rust to maintain beside the Python it repeats.
- Leaving out the full stack's sort gives up its lower peak memory. That gain is real where a large key is sorted in memory, and could be taken up again apart.

## Rejected

- **The full stack,** for now: no wall gain resolved on a release's path today, new Rust dependencies, and a sampled check of the gather. Kept on `research/swarm5-qualified`.
- **T2d,** above.
- **A worker a core as the default,** above: slower on 4 cores when a key has few buckets.
