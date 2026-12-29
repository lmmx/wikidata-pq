---
hide:
  - navigation
  - toc
---

# Benchmark history

At [#134](https://github.com/lmmx/wikidata-pq/pull/134) the pipeline took nearly half as long, yet the sample from split through finalise took only about 3% less time. Where did the work go? Try **Measured wall**, **Core 1× run**, **All (total + stages)**, then **Paired change**.

<div id="bench-hero" data-src="../../assets/bench-history.json"></div>

<div id="bench-history" data-src="../../assets/bench-history.json"></div>

## How to read the dashboard

At #134 the split started building claims the pipeline would otherwise have had to parse. On the six jobs for that change, the pipeline went from 6.44 to 3.40 seconds on average. The split and route went from 7.43 to 9.09. Part of the saving reappears in the previous stage.

Here are the sums of the three mean times before and after. The divisions mark the ends of the split and the pipeline, rounded to the nearest second. Finalise takes nearly 35 seconds on each line.

```text
0         10        20        30        40        50 s
┊         ┊         ┊         ┊         ┊         ┊
├──────┼──────┼──────────────────────────────────┤  48.79
├────────┼──┼──────────────────────────────────┤    47.23
```

In the three paired rounds the split and route took 22.39% longer, the pipeline took 47.26% less time and the total fell 3.22%. A percentage of a short stage is worth less elapsed time than the same percentage of a long one. We need the total from each run. Subtracting one percentage from another won’t give it.

At #140, partitioning work moved to the group close. Partition CPU fell 79.53%, CPU attributed to closes rose 171.2%, and total measured CPU rose 3.24%. At #148, building terms and links moved work into the split. Total measured wall changed by +0.82% with a 95% interval spanning about 3.1 percentage points either side. A change of stage can go with a saving, an increase or very little change in the total.

### Which total?

Choose a metric group, then a scope where there’s a choice. The series menu offers an overlay where it makes sense to read the values together. Some stage views give a companion total. Check its label and commit. You can also choose the total directly.

| Selection | What a point describes |
|---|---|
| Measured wall or CPU, core | Sum of the sample’s split and route, pipeline through closing the groups, and one compact and sort. The **+ claims refs** variant adds collecting references. Building the language lookup and promotion are outside this sum. |
| Scaling and finalise phases | Scaling times finalise on three times the rows. A **3× − 1×** phase subtracts that timer’s CPU on the original input from its CPU on the larger one. The unit is seconds. |
| Pipeline and finalise sub-stages | Finalise CPU adds compact and sort. The pipeline breakdown includes narrower or overlapping counters. For instance, group close CPU uses the parent’s process clock. Don’t add the four pipeline curves. |
| Emulated link | Timed sample jobs using a local substitute. For the three finalise passes 0 means no link delay. The other settings simulate 7 or 60 MB/s uploads. Overlap at 7 MB/s times the split and both pipelines. |
| Release ETA | A model. Serial compute, the overlapped estimate without finalise transfers and four link scenarios have different assumptions. The scale mixes entity counts, dump sizes and measured rates. See [performance](performance.md). |
| Peak memory | Distinguish one worker from a process tree, one pass from three times the rows, and the observed peaks from extrapolations. The stages needn’t peak together. |
| Disk & files | Extra space at peak, cumulative device writes and number of group files outside `claims/all` entering finalise are separate choices. |
| Relative overview | Percent changes from the same baseline. Choose a measured or a modelled preset. Focus a legend entry to follow its curve and interval. Select it to hide or show the curve. |
| Bench duration | From bench 17.15.0 where setup was recorded, the job’s setup, both timed cores and parity, the other sections and their sum. These are quick-workload jobs recorded for master. This view has no paired or cumulative mode. |

Some counters carry an “MB” label but count MiB. For example, the current bench shifts the scratch and device byte counts right by 20 bits. The dashboard displays larger values of those counters divided by 1,000. For a capacity calculation use the [counter’s own conversion](https://github.com/lmmx/wikidata-pq/blob/master/bench/README.md#what-is-recorded).

The function list is selective. The generator takes up to five functions per span at 8% or more of the sum of positive mean times, using the **last input entry** with usable after-arm figures for that span. Backfills are appended. They can determine which names you see, including functions no longer called. In the 3× − 1× view a timer present on just one side contributes zero on the other. A missing curve isn’t a measurement of zero cost.

### A time on which runner?

**One runner CPU** keeps one CPU model. With no saved selection the dashboard starts with the CPU with the most observations of the original ETA series, EPYC 7763 in the history through #267. Two jobs on that CPU can still run on different machines.

**All runners (mixed)** averages observations, including both appearances of a commit when it was the candidate in one comparison and the baseline in another. A more frequently sampled CPU contributes more. In the history through #267 there were 122 commit and harness-major combinations with both EPYC 9V45 and 7763 estimates. The mean of the ratios of their mean ETAs, 9V45 / 7763, was 0.65. The ratios ranged from 0.56 to 0.80. Those are estimates from sample timings. They’re a reason to check the mix, not a conversion factor for a different machine.

### What changed in one comparison?

**Paired change** first divides after by before within a job on the same runner. For a round run in both orders, the dashboard takes the **arithmetic mean** of the two ratios. It then reports the mean percentage change across complete rounds. A positive change means more time, bytes or files for that metric.

For example, if the two ratios are ½ and 2, the dashboard gives (½ + 2) / 2 = 1.25, a 25% increase. The current [PR comparison](https://github.com/lmmx/wikidata-pq/blob/master/bench/README.md#whose-machine) uses their geometric mean for positive ratios, giving 1 and no change. On ordinary rounds these can be close. Before the paired design, a job counts on its own. A missing or zero baseline blocks a half. Zero round ratios are omitted.

Which jobs are you comparing? At [#267](https://github.com/lmmx/wikidata-pq/pull/267) the [master record](https://github.com/lmmx/wikidata-pq/actions/runs/52493037719) gives −47.65% for combined sample wall. In its first job elapsed time went from 43.72 to 23.23 seconds. In the [campaign used in the performance guide](performance.md#a-change-we-can-follow-through-the-figures) that first pair was 38.26 and 19.72 seconds and the mean change was −49.1%. Switching averages on the master jobs alone changes the answer by less than 0.01 percentage point.

**Backfill (vs #132)** adds ten older milestones, #84 to #127, run with bench 11.0.0 against the same reference. In these jobs the reference was the after arm. The chart inverts each round’s averaged ratio to put the milestone over the reference. For the example above, 1 / 1.25 gives −20%. The added zero at #132 is the reference. The dashed joins don’t describe successive changes. Absolute views can use these observations even with the paired toggle off.

### How much variation?

For a point with repeated observations the half-width is a Student multiplier times the sample standard deviation divided by √n. The multiplier goes from 12.71 for two observations to 4.30 for three and stays at 2.26 from ten onwards. On paired changes n counts rounds, on ordinary times it counts runs. The displayed 95% intervals are approximate. Means and half-widths are rounded in the data, and long whiskers can be clipped at the plot edge.

Filled paired markers mean the plotted range lies wholly to one side of zero. Hollow ones include zero. **Check n first.** The generator assigns zero width to a single observation. At #29, for instance, pipeline wall has one change of +2.534%. A filled marker here cannot tell us how variable the effect is.

### How much has changed since a baseline?

**Cumulative change** and **Relative overview** chain paired comparisons in master order. The default baseline is #133 when available. Two successive reductions of 20% and 10% leave 0.8 × 0.9 = 0.72, a reduction of 28%. Each point uses the stored, rounded paired change. The calculation can cross a major version boundary because both arms of each step use the same harness.

A commit with **no record** contributes no factor. That needn’t mean it had no effect. If a record exists but the requested change is absent, the chain stops before it. For a series introduced later, choose a later baseline. For example, try #163 for the overlapped release estimate without finalise transfers, #165 for the finalise sample with an emulated 7 MB/s link. Backfill comparisons never enter this calculation.

The interval treats the steps as independent. For a step with change m percent and half-width e percentage points the dashboard approximates the half-width on a log scale by e / (100 + m). It adds the squares of these widths, takes the square root and goes that far either side of the sum of log ratios before converting back. The two ends needn’t be equally far from the plotted change.

In the summary below the plot, the last column makes a different comparison. It uses one CPU model’s **unpaired means**, joining two harness versions at a commit measured under both where possible. Check the endpoint. In the history through #267 the EPYC 7763 cross-check for core wall from #133 reaches #149. The paired chain reaches #267.

## Harness major-version discontinuities

A version belongs to the **measurement**. The same commit can appear under two versions when it was the candidate before a harness change and the baseline afterwards. For instance #254 merged before #253. The version 18 run of #253 measured #254 too. There was no EPYC 7763 observation of #254 in that run. The version 18 ETA line on that CPU starts at #253.

Ordinary time and resource lines use separate segments for each harness major version. The plot can mark the first available point of a new segment. On individual series **Earlier models** can add dashed lines from recalculations on the same runs. They tell us what the old formula gives on those inputs. They don’t recover the timings an earlier implementation would have produced.

| Version introduced | PR | What to check before comparing |
|---|---:|---|
| 18 | #253 | The main bz2 slice writes snaks with datavalue before datatype. The split input and its timings can change. |
| 17 | #159 | Both sets can follow the split. The overlap experiment and source-based grouping enter the benchmark. |
| 16 | #160 | Verification extends to the lookup’s published parts. Timing for the lookup is separate. |
| 15 | #151 | Each part’s entities file travels separately. The pipeline claims counter narrows. |
| 14 | #148 | The split builds term and sitelink tables for use by the pipeline. |
| 13 | #141 | Check built claims by decoded rows, order, schema and row groups. Different bytes can pass. |
| 12 | #133 | Use parts from the split as pipeline input. In quick, four source files give five parts. |
| 11 | #130 | Combined sample times, a change to escaping in the slice and a model for starting pipeline workers. |
| 10 | #128 | Claims work gets its own scale by rows and bytes. |
| 9 | #119 | Finalise worker startup is treated separately and memory at release scale estimated. |
| 8 | #111 | Triple-pass layout for claims and peak memory during finalise. |

See the [benchmark changelog](https://github.com/lmmx/wikidata-pq/blob/master/bench/CHANGELOG.md) for earlier breaks and **changes within** a major version. These include the file and table adjustments in 15.1 and 15.2, overlap and transfer estimates in 17.1 and 17.2 and the difference between early and later measurements of a split. A continuous line doesn’t guarantee an unchanged definition.

## Remaining caveats and boundaries

A timing can be missing because the code changed, the job failed, or the measurement hadn’t been introduced yet. Look at the individual jobs before inferring that a stage disappeared.

### Where these observations come from

[scripts/bench_history.py](https://github.com/lmmx/wikidata-pq/blob/master/scripts/bench_history.py) takes quick entries with raw jobs from [bench-results](https://github.com/lmmx/wikidata-pq/tree/bench-results), appends [committed backfills](https://github.com/lmmx/wikidata-pq/tree/master/docs/benchmarks/backfill) and orders commits by the first-parent history. It doesn’t add local workstation timings or results from research branches to these curves. A missing raw job file can omit a record. The newest measured commit can predate the site.

The [site workflow](https://github.com/lmmx/wikidata-pq/blob/master/.github/workflows/site.yml) asks for a build on pushes to master and on completion of Benchmark there. The second build can pick up records that weren’t ready at the push. For a local build, with a separate checkout of the results branch at `../bench-results` and a local master history, generate the asset before building the docs.

```sh
python scripts/bench_history.py --store ../bench-results --master master
just mkdocs build
```

The summary and charts come from that asset. In a text-only copy use the linked records and the [guide to a comparison](performance.md).
