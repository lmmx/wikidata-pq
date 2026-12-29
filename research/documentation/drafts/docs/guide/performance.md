# Performance

Suppose we halve the time a small sample takes from the split to the sorted files. How much sooner could we publish the next dump?

## A change we can follow through the figures

[The group merger](https://github.com/lmmx/wikidata-pq/pull/267) moved work into the extension, kept heavy finalise workers between jobs and shortened some waits. Here’s what happened in [the recorded campaign](https://github.com/lmmx/wikidata-pq/blob/master/docs/journal/2026-12-28-group-merger-on-ci/ci-rounds.jsonl), three paired rounds on the benchmark sample. Each round has two jobs, one in each order.

| On the sample | Before | After | Paired change |
|---|---:|---:|---:|
| Split and route + pipeline + compact and sort, wall | 39.58 s | 20.20 s | −49.1% ± 3.4% |
| CPU charged to group closes | 1.77 s | 1.42 s | −19.5% ± 9.8% |
| Split and both sets’ runs together, wall | 8.26 s | 7.11 s | −14.3% ± 12.5% |
| Three finalise runs with a simulated 7 MB/s upload, wall | 51.63 s | 51.72 s | +0.2% ± 0.9% |

The first line adds timers from separate stages. It leaves out collecting claim references, building claims_labels and the publication transfers. The last two lines are separate experiments. We haven’t timed a release by adding those to the first line.

The middle columns are arm means. For the change, take after over before within each job, take the geometric mean of the two ratios in a round, then average the three rounds. The ± is the benchmark’s 95% t interval half-width in percentage points. The rounded intervals describe the variation between these three pairs. For example, the peak RSS reported for one pipeline worker went up by 1 MB in three jobs and stayed the same in three. Each pair gave the same ratio at that precision, hence +0.3% ± 0.0%. The memory measurement itself isn’t that precise.

The [benchmark history](bench-history.md#what-changed-in-one-comparison) shows −47.65% on the same measure for #267. It uses the separate jobs on master. The 49.1% here comes from the six jobs in the campaign.

### From the sample to a release

A run starting a worker for each of many small jobs spends much of its time starting workers. Make the jobs bigger and you can spend much longer processing the rows without adding another start. The benchmark models those costs separately. There’s still a limit to the comparison. Its claims estimate counts a start for each of a release’s bucket and packing jobs even though the workers can now be reused.

| Modelled on a release scale | Before | After | Paired change |
|---|---:|---:|---:|
| Pipeline alone | 1 h 23 min 23 s | 1 h 06 min 23 s | −20.4% ± 6.7% |
| Split, pipeline and finalise added | 4 h 09 min 35 s | 3 h 51 min 58 s | −6.9% ± 1.4% |
| Stages overlapped, already downloaded, no transfers, including refs | 3 h 27 min 43 s | 3 h 22 min 10 s | −2.7% ± 2.1% |
| Stages overlapped with transfers, upload at 7 MB/s | 10 h 07 min 58 s | 10 h 07 min 57 s | +0.002% ± 0.47% |

The last two estimates model the stages working together. The last includes the dump download, the group uploads and finalise’s transfers and claims_labels work. Its paired change is very close to zero. Even its sign can differ from the change between the two means.

What happened to the 17 minutes saved in the pipeline? In this model, the split follows a download taking 1 h 59 min. In both arms the pipeline can finish its computation inside that time. Groups have been going up as they close. At 7 MB/s it takes until about 3 h 25 min for the **main** set’s uploads to finish. Only then can its first finalise start. Some scholarly groups can still be going up.

```text
0 h             2 h             4 h             6 h             8 h            10 h
├───────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
├───────────────┤
├──────────────────────────┬───────────┤
                           └─────────────────────────────────────────────────────┤
```

The three spans show download and split, group uploads, and finalise. Rounded to the nearest eighth of an hour, the two arms look the same here. At the other modelled rates (30, 60 and 120 MB/s), finalise could start as the split ended. None of those comparisons separated the two release times clearly either.

The scale mixes inputs. It uses the 20260928 entity counts below, a bz2 input of 103,488,697,311 bytes (the size in the [20261019 dump record](https://github.com/lmmx/wikidata-pq/blob/master/bench/full/results/20261027-095900-windows24x25m-local-serial/result.json)), a download at 14.5 MB/s, 30 groups per set and estimates of the tables’ sizes. These are [benchmark assumptions](https://github.com/lmmx/wikidata-pq/blob/master/bench/release.py). A release on another host can have different groups, download speed, CPU contention and upload waits.

### A different sample

The [run notes and data](https://github.com/lmmx/wikidata-pq/blob/master/docs/journal/2026-12-28-group-merger-on-ci.md) also give six local pairs on a 598 MB slice with four CPUs, forcing the main claims key through buckets by lowering the memory threshold to 4 GiB in both copies. Mean wall fell from 122.1 to 115.8 s. The geometric mean ratio was 0.948 (95% interval 0.921 to 0.975). The split alone went **up** from 23.8 to 24.6 s, ratio 1.032 (1.002 to 1.063). The record doesn’t establish why. The twelve reported file digests agree.

See [benchmark history](bench-history.md) to follow a figure across commits. Check the runner, workload, stage boundaries and benchmark version before comparing.

## The release

The 20260928 release was built in October 2026. These are observations made while the pipeline was changing during the run. The host had 20 cores. The original account gives 125 GB of memory and an encrypted home volume. The [dump](https://github.com/lmmx/wikidata-pq/blob/master/docs/journal/2026-10-01-official-dump-releases.md) was 103,272,886,026 bytes as bz2.

| Set | Chunks | Entities | Median rows per chunk | Source (Parquet, zstd 9) |
|---|--:|--:|--:|--:|
| scholarly | 10,853 | 46,383,002 | 3,643 | 49.5 GB |
| main | 12,182 | 75,432,640 | 7,128 | 44.7 GB |

That’s 121,815,642 entities. The 12,182 source chunks became 23,035 chunks across the two sets. A source chunk can contribute to both.

### Processing one chunk at a time

The last scholarly chunk partitioned before the stop at 09:17 UTC on 4 October was number 2476, counting from zero. Each chunk ran in its own process. Here are the gaps between consecutive audit files for eight chunks numbered 118 to 125, in order of source size.

| Rows | Source | Time |
|--:|--:|--:|
| 15 | 0.0 MB | 4.4 s |
| 290 | 0.6 MB | 5.3 s |
| 333 | 0.8 MB | 5.6 s |
| 1,119 | 2.0 MB | 7.4 s |
| 861 | 2.2 MB | 7.7 s |
| 1,452 | 3.7 MB | 10.5 s |
| 3,525 | 8.7 MB | 17.3 s |
| 2,827 | 9.1 MB | 17.9 s |

Fitting a straight line to these rounded observations gives **4.49 s per chunk plus 1.48 s per MB**. The run started a process and imported the code for each chunk. It also read the state of about 13,000 files several times per chunk. The fit alone can’t put a time on each cause.

At 09:10 the past hour gave about 330 chunks/h and 0.93 GB/h. From the 23:35 resume to 09:10 the [journal](https://github.com/lmmx/wikidata-pq/blob/master/docs/journal/2026-10-03-release-20260928-run.md) records 11.9 GB in about 9.6 h, or 1.24 GB/h including uploads. Those windows cover different chunks and pauses.

### Group uploads

Back then the merge, upload and verification ran inline. The gaps from each group’s last audit to the next chunk’s were 326, 305, 316, 314, 307, 1,096 and 330 seconds for the first seven groups. They include work on the next chunk. Today the [pool](../reference/run.md) can process more chunks while it closes a group.

### Workers

The run was stopped for this trial. Twelve scholarly chunks spread over 2477 to 10155, 42,153 rows in about 31 MB, were processed and merged locally at each setting.

| Workers | Wall | Chunks/h | MB/h | Speedup over 2 | CPU (machine) | Peak trial RSS |
|--:|--:|--:|--:|--:|--:|--:|
| 2 | 56 s | 778 | 1,981 | 1.00× | 42% | 16.1 GB |
| 3 | 46 s | 930 | 2,367 | 1.20× | 50% | 16.6 GB |
| 4 | 44 s | 980 | 2,493 | 1.26× | 53% | 18.2 GB |
| 5 | 41 s | 1,053 | 2,680 | 1.35× | 58% | 16.0 GB |
| 6 | 40 s | 1,090 | 2,773 | 1.40× | 61% | 17.5 GB |
| 7 | 38 s | 1,136 | 2,891 | 1.46× | 63% | 19.7 GB |
| 8 | 38 s | 1,151 | 2,929 | 1.48× | 64% | 18.5 GB |

The rates use more precise times than the wall column shows. CPU is for the whole machine. Peak RSS is sampled over trial processes. With so few jobs, a single slow chunk and the last merge can account for much of the wall. Six workers remain the default for a single run. The table doesn’t establish a best setting on another machine. The old trial script copies too little of today’s split output. See [tuning](tuning.md).

### Later in the run

[The main claims sort](https://github.com/lmmx/wikidata-pq/blob/master/docs/journal/2026-10-05-sort-speed.md) had 30 compacted files, 44.7 GB, 667 buckets and 86 output parts. Bucketing took 53 min 42 s and sorting the buckets one at a time took 2 h 2 min. The packing code changed during the run.

## Not yet measured

To answer the opening question for a particular release we’d need to follow it through the last promotion. Did the split wait for bytes? Were merged groups still waiting to go up when processing finished? When were both sets of labels ready? The measurements above don’t include such a run on the present code. Read the estimated savings with those waits in mind.
