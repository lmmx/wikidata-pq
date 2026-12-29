# Benchmark

A change can halve the time it takes to sort the sample and leave a release waiting on exactly the same upload. Start with the comparison you can run on a pair of commits, then ask what has to be true of the rest of the release for the saving to carry through.

## The score

For one job, divide the time of the commit before by the time of the commit after. If the times are 11 and 10 seconds, the change is 1.10× as fast. It took 1/11, or 9.1%, off the time.

Which time? In bench 18.0.0 you can get all these answers from one job. Each longer line keeps the preceding work.

```text
                       process and close
                    ├──────────────────────┤                            wall
                    ├──────────────────────┴─── compact ──── sort ───┤  total_wall
├── split + route ──┴────────────────────────────────────────────────┤  measured_wall
├────────────────────────────────────────────────────────────────────┴── refs ──┤
                                                               measured_wall_refs
```

The [record](RECORDS.md) takes `wall`. The comment and summary headline take `total_wall` when all rounds have it, otherwise `wall`. The measured wall sum in the table includes the split. It’s a **sum** of stage times. Refs is the collection of ids needed for claims_labels. Neither that last sum nor the headline includes looking the ids up, writing claims_labels or sending files over a network. Times spent making the job ready and checking the results have their own clocks below.

### Whose machine?

Both commits run on the same runner **in a job**. The [workflow](../.github/workflows/bench.yml) asks for three rounds. Each round has two jobs, one in each order. They can land on different CPU models.

```text
                       job 1                         job 2
round 1         before → after                after → before
                       job 3                         job 4
round 2         before → after                after → before
                       job 5                         job 6
round 3         before → after                after → before
```

Take the after / before ratio in each job. For two positive ratios `x` and `y` the round’s ratio is `√(x × y)`. If whichever commit goes second takes an extra 10%, with no other difference, the ratios are 1.1 and 1/1.1. The round gives 1. This cancels a common multiplicative order effect. Different runners needn’t have the same effect.

* The score is the **mean of the reciprocal round ratios**. The headline wall change is the reciprocal of that mean, expressed as a change. Its `±` on speed is a sample standard deviation.
* In a metric row, each arm’s figure is averaged across the two jobs, then across rounds. The relative change uses the mean of the **round ratios**. Those are three different averages. See [a worked example](RECORDS.md).
* For the change, `combine.py` uses a two-sided 95% Student interval for the mean ratio, using the variation between complete rounds. In three rounds its half-width is about `4.30 × sample s.d. / √3`. A change marked `≈` is consistent with no change on that calculation. The harness uses rounded multipliers and stops at 2.26 from ten rounds onward. A single round supplies no estimate of the scatter, even where the display prints a zero width. Small samples, correlated runs and variation between machines limit what the interval tells us.
* For a nonpositive ratio the pair falls back to an arithmetic mean. A zero baseline doesn’t define a ratio. A missing half withholds that pair. For a missing paired ratio the renderer can fall back to the ratio of the two arm figures. Check which measurements exist and how many pairs have arrived.

### Why is the change blank?

Suppose we’ve measured compaction twice.

| Job | Before | After | After / before |
|---|---:|---:|---:|
| Forward | 1 s | 2 s | 2 |
| Reverse | 9 s | 8 s | 8/9 |

One lost a second. The other saved a second. Each commit averages 5 s, so you’ll see `=` and no change in the table. Now ask how big that second was **for each job**. One doubled its time, the other saved a ninth. Their paired ratio is √(2 × 8/9) = 4/3. The two ways of looking at it can give different answers even before rounding.

A blank can also mean the interval includes no change, or that every round has zero difference in seconds. If there’s no usable ratio, 0 s to 2 s can display simply `+2.00s`. A ratio from just one round can sit beside a difference averaged over several. Check both orders in the raw results when values get close to zero.

## Two tiers

The input and the checks are separate choices. `tier` sets the workload. `suite` chooses when and whether to run additional checks. The `bench:full` label asks for checks. It leaves the PR workload quick.

| Workload | Source files | Different entities | Trips through the parts | Pipeline parts | Workers | Close when ready |
|---|---:|---:|---:|---:|---:|---:|
| quick | 4 | 33,220 | 1 | 5 | 4 | 5 |
| full | 11 | 60,000 | 6 | 42 | 6 | 14 |

### The data

The [input at e8c97e1](https://github.com/lmmx/wikidata-pq/tree/e8c97e1d2b5f66c296e1b880deb66d31b4aeb006) is eleven Parquet files from the 12 October 2026 Wikidata dump, 96,068,000 bytes. Each stores an id plus six columns of JSON text, `labels`, `descriptions`, `aliases`, `sitelinks`, `claims` and `entity`. The workflow uses `DATA_COMMIT` and checks `SHA256SUMS`. A branch name alone could move. To clone just the code, use `--single-branch`.

For quick, take `c0`, `r50`, `s30` and `s90` in that order. The first two are main, the other two scholarly (sch). Here are the counts **before and after** the split. The three lines mark the boundaries of the input files, the new chunks and the set parts, in that order. One position is about 500 entities.

```text
         c0               r50           s30             s90
       10,000           7,000          7,301           8,919
├───────────────────┼─────────────┼──────────────┼────────────────┤
├───────────────────┼───────────────────┼───────────────────┼─────┤
├───────────────────┼─────────────┼─────┼───────────────────┼─────┤
       10,000           7,000     3,000        10,000       3,220
        main             main       sch         sch           sch
```

The four files contain 10,000 + 7,000 + 7,301 + 8,919 rows. Recreate the lines, then split them at 10,000 entities. The second chunk crosses the change of set, so it gives two parts. The third includes the remaining 4,301 from `s30` and the first 5,699 from `s90`. The pipeline gets two main parts and three scholarly ones. Full adds `r10`, `r30`, `r70`, `r90`, `s10`, `s50` and `s70` in file-name order. Its one split gives four main and three scholarly parts.

The harness [reconstructs the slice](dumpslice.py) from these rows, including the envelope of a datavalue, its position before the datatype, escaped non-ASCII characters and slashes, and the formatting of floats. The spelling can affect which code reads a line. It doesn’t recover the original compression or every possible spelling of a dump. There are a bz2 and a gz slice and a separate bz2 with orjson’s spelling. A cached slice must belong to the input list and the builder in use.

[The test](test_dumpslice.py) reconstructs a December dump line for Q52734216 byte for byte. You can recover the same line from either dump-style file. Why stop at a particular line? During escaping the builder marks numbers with a temporary string. Give it the literal JSON string `"\u0000F7\u0000"` and you’ll get the number `7`. The procedure assumes those markers don’t occur in the data.

### Does quick predict full?

The [October account](../docs/journal/2026-10-23-public-benchmark.md) gives these three-round comparisons on the former workload (bench 1.1.0). The full runs appear in the store on 23 and 24 October.

| Change | Quick, as reported | Full, 66 chunks then |
|---|---|---|
| #25, `2d25be6` → `c69dcac` | 1.77× ± 0.04, group close CPU ÷17.2 | 1.87× ± 0.11, group close CPU ÷23.7 |
| #26, `c69dcac` → `6090f4f` | 1.36× ± 0.06, partition CPU ÷5.4, peak RSS −46% | 1.54× ± 0.01, partition CPU ÷5.1, peak RSS −44% |

Both times the quick run found the stage that improved and gave a smaller speedup. That’s useful evidence for looking there again. It can go the other way. Save one second starting a worker and the saving can be a large part of a four-second sample. Reuse it for a minute’s work and the same second matters much less. Neither workload measures publication of a complete release.

## The workload

[`ab.TIERS`](ab.py) still says four and 66 chunks, groups of four and 22. Those are settings in **input units**. The split runs once on the distinct files. [`pipeline.py`](pipeline.py) uses the parts it wrote, in manifest order within each set, main then scholarly. It cycles the parts for full, giving 360,000 entity occurrences in processing. The throughput alongside `wall` divides occurrences by pipeline seconds. Use 60,000 for a rate over the full workload’s single split.

The harness calls `pool.process_chunks` with up to eight chunks per worker process. A quick run can give a worker a second part. It closes at five, once all parts are ready. The rule is to round up `configured group × pipeline parts / configured chunks`. Full gives `22 × 42 / 66 = 14`. That’s a readiness threshold. The next close can take more if another close is busy. A real release uses [source bytes](../docs/reference/push.md) and runs the sets separately.

1. Time the split command. On this revision a fresh split calls [`route()`](../src/wikidata/dump.py) before it returns. The harness then times the route command separately. You can see `route.done` in the log. The second call has little left to do, so its time won’t tell you how long routing took. Add the two times for `split_wall_total`. Then link each part and its companion files under its processing number. Where the split already made a table, processing can use those files. A part can also leave JSON to process.
2. Process and partition each part. At a close, record the stages, merge the group and put the files where a download would have put them. This is the timed pipeline. It doesn’t upload the group.
3. Compact the tables, claims first, then check, sort, write and record their metadata. Time compaction and sorting separately. The harness shuts down the shared pool at each step so its exited workers are counted. It replaces the core’s download, commit and verification entry points with functions that raise and sets `HF_HUB_OFFLINE=1`.
4. Collect refs and build, compact and sort claims_labels, timed separately. In this pass both sets’ labels are already together and the other labels directory can be empty. In a release the other set’s labels have to be available.
5. Run finalisation again on **three copies of the group files**, with separate chunk ranges. This tests more rows with the same keys. More copies of an id needn’t add a name. The first and triple passes each produced 199,569 claims_labels rows in the [four bench 18 records through 4b0ce7d](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/RECORDS.md).

### What sort did we time?

A release can’t hold its whole claims key in memory. The harness reduces the in-memory threshold by the ratio of sample to release entity counts, tripling it for the triple pass. The bucket target stays at 64 MiB. For the triple pass the compaction target is the mean size of a claims group file times `(500 MiB × 30) / 44.7 GB`. Changing the group boundaries can change that target.

Here’s what the quick runs above actually did, across 48 arm measurements. For the last line the numerator is spilled claims rows. The denominator counts recorded `_ipc_stream` calls across the run. For example, 46 spilled rows and one flush give 46. A second flush for a different key would bring that figure down to 23. Check which keys spilled.

| Claims | First pass | Triple pass |
|---|---:|---:|
| Sources after compaction | 1 | 3 |
| Buckets | 2 | 4 |
| Rows per bucket, mean | 587,556 | 881,334 |
| Output parts | 1 | 4 |
| Rows spilled | 0.46% | 13.1% |
| Rows per spill flush | 5,373 | 21,988 |

The triple pass used a 25.0 MB target. The largest other key at that scale took 2.6 MB. Those counts tell you which work the sample exercised. They don’t determine the spill rate for the hundreds of buckets in [a full sort](../docs/guide/performance.md). For the earlier estimates and assumptions see [7.4 and 8.0](CHANGELOG.md).

## What the numbers mean

The quick sample is 51% main and 49% scholarly by entities. In [the September 2026 account](../docs/guide/performance.md) the proportions were 62% and 38%. Even within the main set, the first 10,000 entities have nearly 62 statements each, the 7,000 in `r50` about 6.5 each. The whole quick input has 1,175,112 statements, 35.37 per entity. A single number of seconds per entity won’t tell us how long the claims will take.

### How much work?

The serial ETA asks what the stages would take one after another, under the following assumptions. The starting figures in [release.py](release.py) combine several dates. The two sets have 75,432,640 and 46,383,002 entities, 121,815,642 in all, from 28 September. The compressed dump sizes come from 20 October. The sample is from 12 October.

* **Split.** Scale split and route CPU seconds by the ratio of compressed dump bytes (103,488,697,311 for bz2) to the slice’s reported size, then divide by the tier’s worker count. This assumes the work can occupy that many cores. The release wall model below asks how many it actually occupied on the sample.
* **Pipeline.** Begin with the ratio of entity counts. Scale claims **build** CPU where it occurs here by statement counts in each set. Placing a claims file that was already built stays with the other work scaled by entities. In the four bench 18 comparisons above the reported pipeline claims build CPU was zero. The split did that work and its scaling applies there. Estimate the pipeline wall by multiplying the sample wall by the resulting ratio of CPU times, after accounting for starts.
* **Starts.** Take out the CPU workers spent outside chunks and put it back at the projected number of starts. The quick sample allows eight chunks per process. The current checkout’s release setting is 32. With four workers in the count model, 12,182 and 10,853 chunks give 384 and 340 starts. The old setting of eight gives 2,884 together. `pool_starts` is a calculation for the harness, not an observation of how many processes a two-set release actually spawned.
* **Claims.** Assume 780 million main statements and 44.7 GB of main claims. For scholarly, use the sample’s statement and claims byte counts per byte of **input Parquet** and 49.5 GB of such input. That gives about 999 million scholarly statements on quick. Using the bytes of the split’s parts and built files instead would change the denominator. The `_17` figures keep that earlier comparison.
* **Finalise.** Use the extra CPU in the triple pass to estimate the cost of two more copies, removing measured worker overhead where available. Retain a fixed part. Scale the claims share by claims bytes. Estimate claims worker overhead separately from measured starts. At four workers the formula still charges for **1,300** starts at release scale, drawing on a main sort with 30 sources, 667 buckets and 86 output parts. Heavy workers can now be reused. A good fit on the triple pass tells us about the two inputs used in fitting. For instance, across these 48 arm measurements the fitted triple time differed from the observation by at most 3.32%. Neither run exercised hundreds of buckets or a different release.
* **Other tables.** Estimate planning and other per-file work separately, leaving an allowance for hashing with the work per byte. The 2,323 keys outside claims in the sample times 30 groups per set give 139,380 files **if each of those keys occurs in every group**. A release can have other keys too. Across the 48 measurements this component contributed 37 to 95 seconds to the estimate. Scale the remaining label, description, alias and link work by each table’s rows. Main counts start from [the earlier build](../docs/dataset_cards_metadata.json) grown by 2%. Scholarly counts use the sample’s rows per scholarly entity. Residual work uses entities.

For **memory**, start with 780 million main statements over 667 buckets. In the triple pass the largest bucket has 882,834 rows against a mean of 881,334. Carry that imbalance into the projection. It gives an estimated 1,171,406 rows for the large bucket. Use the line through the two observed worker peaks against the two largest row counts, separately for each measurement. If the increase in rows is less than a fifth of the second count, scale the second peak directly by rows instead. Finally add six projected peaks to the parent’s peak sampled during the triple pass’s claims bucket sorts. This assumes simultaneous peaks, even if the [scheduler](../docs/guide/tuning.md) would run fewer workers or one worker handled several jobs.

`eta` adds split, pipeline and local finalise. It can differ by a second from adding the displayed stage estimates because the calculation rounds at several steps. `eta_refs` adds the estimate for collecting refs, based on claims bytes. Neither serial total includes transfer time or building claims_labels.

### When can we start the next stage?

First measure what the code does on the **sample**, with a stand-in for the Hub. The `overlap` section sets `WIKIDATA_GROUP_SOURCE_GB=0.001`. This is 0.001 GiB, so the first part in a group can fill it on its own if it and its companion files reach **1,073,742 bytes**. A smaller part can share a group. It runs the split, scholarly and main in turn, then, where supported, lets the two runs follow the split at nice +10 with half the workers each. The process tree’s wall and sampled peak RSS include their contention. This test differs from the single mixed pipeline in the core.

[link.py](link.py) also times the sample with delays for transfers. It scales up the bytes by set, then scales down the delays to fit the sample’s time. One upload and one download can occupy their respective links at once. It times the overlapping runs with group pushes at 7 MB/s. On the output of the unthrottled runs it times three finalise runs (main, scholarly, main again) without the emulated link and with uploads at 7 and 60 MB/s. The download rate here is 75 MB/s. Watch where the stand-in first gets a README. The initial group push can upload one for a new table. On the four quick files we counted 30 group calls and 12 first cards. The group byte count includes only the Parquets. The finalise measurement skips the subsequent statistics and card updates. The intervals of successive finalise processes can overlap, so don’t add their individual times to recover the interval from first start to last finish.

To read one delay, suppose a main-set file has a million bytes. The quick sample’s main input is 51,213,436 bytes. Multiply by 44,700,000,000 / 51,213,436. Now those bytes stand for about 873 MB. At 7 MB/s they take about 125 seconds. The concurrent test would be dominated by that wait, so it asks the stand-in to sleep for about **0.12 s** (divide by 1,020). The finalise test asks for **0.31 s** (divide by 408). The factors come from earlier ratios of projected to measured stage times. For another workload multiply each divisor by 76,465,617 over the workload’s total input bytes. Count whole files with distinct paths here, even where the core cycles through them again.

`_oh` adds a cost for making each call. The assumptions include 5 seconds per commit after its bytes and 0.2 seconds per new file for queries, eight at a time by default, which can overlap the transfer. The sample’s counts stand for estimated release counts. The sum of the waits added to individual calls can exceed their contribution to the wall time. Look at `finalise_link_7_hidden` the same way. Subtract the undelayed wall from the delayed one. Divide by **the sum** of busy seconds up and down. The figure is one minus that ratio. If 8 busy seconds up and 4 down add 6 seconds to the wall, it’s 50%. Other things can change between the two runs. Try [round two, forward, after, at 60 MB/s](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/runs/quick/8eb5b6a74c9c756e74e21e1f8f0fd9edd3d8c161.json) in bench 17.2. Wall went from 17.61 to 27.34 s, an increase of 9.73 s. Busy time came to 5.27 + 4.06 = 9.33 s. That gives **−4.3%**. “Negative overlap” would make little sense as a duration. Here we’ve subtracted the time of another run.

Now [model the release](overlap.py). No release-size transfer took place in that experiment.

| Figure | Included |
|---|---|
| `release_local_wall_modelled` | Dump already on disk, split and runs sharing cores, finalise and refs, no transfers or claims_labels build |
| `release_wall_modelled` | Follow a dump download at 14.5 MB/s, upload group files at 7 MB/s, wait for both sets, add local finalise and refs |
| `release_wall_link_{7,30,60,120}_modelled` | Include finalise’s own transfers and a 300 s allowance for claims_labels, using the corresponding upload rate for both stages. Allow early starts and overlap according to the commit’s settings |
| `release_wall_oh_link_{7,30,60,120}_modelled` | As above, with estimated effective upload rates from call cost, file counts and concurrency |

The model estimates core use from CPU and wall time. It bounds the split by supply and competition, using weights 1024 and 110 for nice 0 and 10. Where the runs can follow the split they get the capacity left over, then the whole machine. It assumes 60 equal pushes, alternating sets as work becomes ready, and gives waiting main groups priority after the split for early finalise. With early start, main finalise can begin when compute and main pushes are done. Its uploads may still have to wait for the last scholarly pushes. The table schedule uses the byte bounds and commit order in `finalise_link`. This is a model of a scheduler. The order of tables in the model is fixed by `FINALISE_TABLES`. It needn’t track a change in the actual order. The estimated upload rates with call costs use 20 updates for the share after the split when `early` is set. They assume eight concurrent file queries. Neither the measured nor the modelled numbers give the speed of your network.

Suppose the last group takes 10 s to send and the upload finishes 10 s after processing. The model reports **zero backlog**. It has already allowed those ten seconds. If the upload finishes 13 s after processing, the backlog is 3 s. This tells you why a faster pipeline might leave most of the projected time unchanged. To decide whether faster downloading could help, compare `release_split_end_modelled` with the estimate starting from disk. A download longer than `split_eta` can still finish before the split would finish on its own. The serial estimate assumes all workers can stay busy.

For example, in [the 29 December push comparison](RECORDS.md) adding measured stage times gave **−47.65% ± 1.30 percentage points** from the three paired ratios. At 7 MB/s the model including finalise transfers gave **−0.195% ± 0.017 points**. Most of the saving can happen while we’d have been waiting for the link anyway. The intervals describe repeated pairs using the same assumptions. They don’t cover uncertainty about the link, how many groups will close or how well rows scale. The [performance guide](../docs/guide/performance.md) follows a separate set of jobs for the same change.

## The PR tier and the full tier of checks

The workflow uses the same checked-out harness for both arms. On a PR the workflow checkout can be the merge ref. On dispatch the selected candidate and the workflow ref can differ too. Each measured commit has its own checkout and `uv sync --frozen`. Dependencies and native builds count.

For each arm the timed core includes preparation, the split and both scales of processing the group files as described above. Then come the **inline** sections. After both arms comes the comparison of their retained outputs. In the PR suite the workflow can report those results before rerunning `ab.py --resume` for deferred sections on that same runner.

| Section | What it adds | In a PR suite |
|---|---|---|
| `bz2native` | Native vs lbzip2 split and route, per-path SHA-256 on files outside the dump folder, and decoder-only timings where supported | Inline. A change to the `mibz2` lock entry also selects it |
| `split_gz` | gz split with a manifest digest check against bz2, and the orjson spelling on bz2 | Deferred for changes such as `dump.py`, `config.py`, `reshape/**`, `bench/pipeline.py` or `bench/dumpslice.py` |
| `overlap` | Both sets, simulated transfers and release models above | Deferred for orchestration and transfer paths such as `main.py`, `config.py`, `pool.py`, `push/**` and `bench/link.py` |
| `misfit` | Add a reference with a coordinate to one entity in `c0`. Time writing the chunk and processing its part | Deferred for selected claims paths, `bench/misfit.py`, `bench/dumpslice.py` and a changed `polars-genson` lock entry |
| `evolve` | Add a new mainsnak field. Time discovery, the known field, writing an older file in the newer schema and conforming on read. Check the value and the widened data | Deferred for selected claims paths, `bench/evolve.py` and a changed `polars-genson` lock entry |

[`tiers.PATHS` and `LOCKED`](tiers.py) give the exact tests. For example `src/wikidata/compact.py` alone selects no extra, `src/wikidata/dump.py` selects three, `reshape/src/claims_arrow.rs` selects the same three and `bench/dumpslice.py` selects two. The full suite runs all sections inline in the order split_gz, overlap, misfit, evolve, bz2native. Asking for all checks on a PR keeps the four extras deferred. Selecting `suite: pr` manually still applies the path and lock tests.

There are two places to look for a decoder timing. In `split_gz` the standalone **bz2** command is lbzip2 here, even if the core split used the native decoder. The gz table compares two splits. A failure of the third one (alternative spelling, bz2) can turn the job’s `gz_split_parity_ok` false while both displayed splits pass. The `bz2native` section times each decoder separately too. Check the split log for its thread count. For example the default on a five-CPU host here was four threads in the split and five for the decoder alone.

The name `misfit` comes from an older schema. Look at `misfit_claims_json`. All 48 bench 18 arm measurements above report **zero** parts left as JSON. For a built part the harness compares the output with a fresh inference. When the tested part itself takes the JSON fallback, that flag for parity is set true without a second comparison. The new-field test covers a separate path. Start with one mainsnak in `c0`. Insert `zz_evolve` and let processing find it. Now give the widened schema to the split. Check the discovered value, agreement between that first result and the seeded build and that the latter kept no claims JSON. For the **unmodified** chunk compare an upgrade and a conformed read of version 0 separately with a direct version 1 result. Only the upgrade comparison requires matching metadata too. Timing the known-schema JSON run adds no sixth comparison. On an older implementation `evolve_halts` can record a stop before all the comparisons exist.

A selected check can still be missing. Say `misfit` fails before `evolve` on both arms. The script moves on to the next arm after the error. It can then mark `evolve` as run and take an absent parity flag as true. Check the job exit, each arm’s `section_s` and its measurements before taking a “ran” at face value. A second `--resume` reads the pending list. Once the script has cleared it, that command can exit successfully without retrying either section.

### Keeping the PR tier fast

The target is six minutes. [latency.py](latency.py) times from workflow start (creation if unavailable) to the end of the last successful “Comment: PR tier” step. It expects at least six round jobs with that step and drops a run if one of its matched jobs lacks a successful, timed step. It looks at up to 40 runs including the current one to find up to ten qualifying PR runs. A median **over** eight minutes triggers the warning. Even one qualifying run can supply that median. At 480 s there’s no warning. At 480.1 s there is, though the log still says 8.0 min. The test counts jobs by name pattern and doesn’t check uniqueness of each round and order. It uses the first step of that exact name in each matching job. This measures neither the first result a reader saw nor completion of the deferred work.

Keep new scenarios in the full suite by default. To add one to the PR suite, explain what needs to be checked on every change and give its cost in seconds per round against that target. Where the cost is relevant to certain changes, use a path or a lock entry.

## Rules

### What has to match?

1. **Input to split output.** Check the ids per set after sorting, using the source files to say which set. Within each part look up the corresponding rows in part order. Compare JSON columns where they remain. For built claims and entities the reference is the commit’s own processing of those columns, checking decoded rows, order, Arrow schema with metadata and row-group lengths. For built terms and links check the expected rows per key in order, with the columns and dtypes. The four indexes travel together. An empty table can have its index alone. This doesn’t require the source files’ row order across parts.
2. **Staging across commits.** [parity.py](parity.py) compares counts and two sums of Polars row hashes per key. A separate check with row positions reports changes of intermediate order. Swap two different ids at this point and they can still sort into the same output. A staging reorder alone can pass.
3. **Published files across commits.** For each key compare the stream in file order with positions in the hashes, including claims_labels. Swapping two different rows here can fail even when the unordered counts and sums agree. The schema fingerprint, including metadata, comes from **the first file** of each key, both here and in staging. The checks don’t establish byte identity of all Parquet files. They can miss a metadata change on a second file. Hashes are evidence, not a proof.
4. **Other files.** Quarantined Parquet paths and file digests must match. Check the audit sidecar set and per-column digests after shortening paths. A `file_size` difference is permitted. If the ordinary comparison fails, there’s a specific allowance for moving coordinate components into `__number`. Both sides must then agree by the rule, with the new output already conforming. See `parity.compare` for the tests.

Each workflow job runs one internal round, retaining that round’s outputs for comparison. For several rounds **within one local invocation** only the first is retained for that comparison. With differing Polars versions, the first arm’s environment fingerprints the second output again. For two standalone fingerprints check this yourself. `parity.py compare` accepts a change to the recorded version alone. The triple-pass files are available to the [group test](../scripts/test_group_rule.py) separately. Empty or skipped sections aren’t evidence of parity. Check `suite`, individual figures and failure flags as well as the aggregate. The aggregator treats several missing flags on earlier implementations as passing.

Before each arm the harness reads the inputs, imports packages and touches 3 GiB of memory. These steps are in the job’s core duration and outside the stage measurements. They don’t guarantee identical cache states.

### Does grouping change the published files?

Give [the group test](../scripts/test_group_rule.py) the quick inputs. It varies how many chunks close together and compares each output file byte for byte, in the ordinary finalise and in the run on three times the rows. With the four quick inputs, groups of 1, 2 and 5 gave the same files in both comparisons.

For a different input check the file target as well. On four synthetic chunks the first pass wrote seven files every time. The triple pass wrote 32, 23 and 13. The rows for each key still compared equal in order. Why? The triple pass sets a target from the **mean compressed size of a claims group file**. Closing larger groups changed that mean. Holding the target fixed at the first run’s 188,544 bytes in a diagnostic copy gave 32 identical files every time. The production release has a separately configured target. A failed file comparison is worth investigating even if the rows match.

## The pull request comment

| Event | Before and after | Workload and checks | Destination |
|---|---|---|---|
| Eligible PR | Merge base with the target branch, PR head | quick, PR selection | Summary and a comment updated in place where possible |
| Matching master push | Pre-push tip, new tip | quick, full suite | Summary and eligible record |
| Scheduled at 03:17 UTC | First parent, workflow commit | quick, full suite | Summary |
| Manual | First parent or `before`, `candidate` or dispatched ref | quick/full workload, full/PR suite | Summary, eligible record if full on both choices |

The path filter covers `src/**`, `reshape/**`, root `pyproject.toml` and `uv.lock`, `bench/*.py` and the benchmark workflow itself. A change only to this README or a nested script in `bench/full/` doesn’t match it. PR events are opened, synchronize, reopened, ready for review and labeled. The gate skips draft PRs, a head subject beginning with the word `wip` or containing `[wip]` (case insensitive), and a labeling event for a different label. `bench:full` requests all checks. A separate `bench: full` line in the body is read on the next qualifying event. Editing the body isn’t itself a trigger.

A later PR run can cancel one in progress. Read the SHA in the table before interpreting the score. A pending or failed tag can leave the **previous** comparison visible. [comment.py](comment.py) can show the new head on the status line while it’s still waiting for the first complete pair.

Here are three forward results, with all the reverse jobs launched.

```text
🟦🟦  🟦🟦  🟦🟦
🟩⬅️  🟩⬅️  🟩⬅️
```

That’s **zero** rounds to compare so far. Now the last reverse job reports.

```text
🟦🟦  🟦🟦  🟦🟦
🟩⬅️  🟩⬅️  🟩🟩
```

The first comparison uses round three alone. Read the round count too. At the end a missing half shows red and its partner still doesn’t contribute.

Even six green cells can accompany **Parity FAILED**. Green means the half came in. The check combines the two verdicts. The expandable JSON shows just one report and, if one half passed and one failed, it shows the **passing** one. To diagnose it, look at `parity_ok` and `parity` in **both** result files for the round. Look at the checks below the score and the job logs. Some checks can still be running. The time beside “done” is the longest interval the comment can work out from launch to **first** result for the halves it has. Setup precedes launch. Posting a half again with its extra checks doesn’t extend that interval. Compare this with [the workflow clock](#keeping-the-pr-tier-fast).

Comment updates are best effort. The workflow collects result files separately and can rebuild the table from them. In a completed table check the units on each row. Changes beyond twice or below half can be shown as multiples. `=` can mean the displayed numbers round to the same values.

## The commit before, from the store

An opening table can show a stored baseline as a preview. The workflow measures both commits for the result. A local `--cache` can instead reuse measurements and the fingerprint of the first arm, checking CPU model and Polars. The key includes the committed `src`, `pyproject.toml`, `uv.lock`, the harness’s top-level Python files except `record.py`, input checksum list, tier settings and version. An edit to the Rust source under `reshape/` alone isn’t in those tree ids. Nor does the key identify every local edit. For an actual paired comparison run both arms afresh.

## What is recorded

If you’re looking for one measurement, start with the job and arm. The [workflow](../.github/workflows/bench.yml) collects top-level JSON, JSONL, log and `summary.md` files from each job’s results directory as `round-<number>-<order>`. A job’s `results.json` includes the runner, commit and package identities, the SHA-256 of the checksum list, the workload, comparisons, suite and timings. The [store](RECORDS.md) takes those result objects. Per-arm JSON has `chunks` and `samples` arrays which `ab.py` specifically leaves **out** of `results.json`.

| Where to look | What to read |
|---|---|
| `wall`, `cpu_total`, `chunk_cpu`, `process_cpu`, `partition_cpu`, `closes`, `close_cpu` | Pipeline only. Overall CPU uses the parent and waited-for children. Close CPU comes from the parent process clock. Close elapsed times can overlap work on chunks |
| `pipeline_tables`, `pipeline_claims_*`, `pipeline_workers`, `pipeline_workers_counted` | By set and table, rows, files and attributed CPU. Observed worker count and the count rule’s result, worker CPU outside chunks and startup. In the per-arm files `t0`, `t` and `pcpu0` mark each chunk’s interval and starting process CPU |
| `split_*`, `route_*` | Split command, separate call to route, their totals, census and manifest checks. The gz and alternate spellings have their own prefixes. Check whether the section ran |
| `peak_sum_rss_mb`, `worker_peak_mb` | RSS of the parent and its visible direct children sampled at about 0.2 s during processing, and a worker’s recorded high-water mark. Summing processes can count shared memory twice. Sampling can miss a peak |
| `phases`, `timeline` | [Call accounting](phases.py) and [samples](timeline.py) at 0.5 s for finalise and related stages. Distinguish machine-wide busy cores and idle core-seconds from process-tree CPU. Check workers observed starting and exiting, stage spans, concurrency, RSS and long jobs |
| `disk_peak_mb`, `device_written_mb`, `tmp_left` | Sampled rise in used space on the output filesystem and device sector changes between syncs, where available. Other activity can contribute. Also new `tmp*` entries left in the temporary directory |
| `compact_*`, `sort_*`, `finalise_*` | Wall, CPU, sampled memory, shape and the `_x3` counterparts. Check the three-times wall fit against the observation. `refs_*` and `claims_labels_*` are separate |
| `release_*`, `*_eta`, `eta` | Read the scale assumptions above. Version suffixes keep earlier calculations on these inputs for comparison. `eta_10_core` lacks the orjson-slice adjustment made for `eta_10` when `split_gz` has run |
| `overlap_*` and `finalise_link_*` | Sample timings, including delays. `finalise_link_bytes` gives the per-set and per-table inputs to the model. `_up_s` and `_down_s` count link time. `_hidden` compares the added wall with link time, so variation in compute affects it. `_added_s` sums per-call delays |
| `durations`, `bench_duration` | In the job, setup if timed, arm sections and parity. In a record with setup times, averages across those jobs. Timed seconds include the cores and parity. Supplementary seconds sum other sections. Total adds rounded averages. The slowest job is the maximum of individual sums. None gives the time from opening a PR to seeing a comment |

### Which set paid for the build?

Think of a worker processing two parts. For main it places a claims file the split already made. For scholarly it builds one from JSON.

```text
main       ├──── place ────┬─ partition ─┤
scholarly                                  ├──── build ────┬─ partition ─┤
```

We know which part needed the build. The first `normalise_claims_direct` call was in the **second** part. But `claims_measured` counts occurrences separately for each function per process. It pairs the first occurrence of **each** function with the worker’s **first** chunk. In this example that puts the scholarly build CPU in main. The sum still looks right. The mistake matters because the estimate uses different statement multipliers for each set.

Check the calls against the PID and each chunk’s start and end times in the per-arm files. The separate `pipeline_tables` attribution uses time intervals. The four stored bench 18 comparisons above report zero pipeline build CPU. The mixed case describes what to check if a part still has claims JSON.

### Which clock?

`phases.py` uses thread CPU in `dump`, `claims_build` and `claims_refs`, process CPU elsewhere. Work handed to another thread can be absent from the first clock. `wall` includes time inside nested calls. `self` subtracts the CPU of directly nested instrumented calls. Be careful subtracting readings from different clocks. The summary counts a call by the time it **ends**, even if it started before the interval.

A timing detail in `timeline` matters when workers aren’t busy throughout. A job runs from 0 to 1 s. Another runs from 9 to 10 s. `alone_at_end` is 10 − 1 = **9 s**. Only one second of that was spent running the last job. Look at `longest` and `mean_running` too. Here they’re 1 s and 0.2.

On Linux check `/proc/PID/task/TID/children`. Without those files the RSS sum can cover just the parent. The [timeline](timeline.py) uses these lists recursively. [The pipeline](pipeline.py) stops at direct children. A worker’s exit record and a sample of the processes alive at one instant answer different questions.

A warning about units. Source and published byte counts converted with `/ 1e6` are decimal MB. Pipeline RSS from Linux KiB divided by 1,024, space and device bytes shifted by 20, and some file sizes like `evolve_upgrade_mb` are **MiB**, even when the report calls them MB. For example, a saved 1,234 MiB is 1.234 **thousand MiB**, about 1.205 GiB. Look for the multiplier in the heading. Older displays can call the same value 1.234 GB. Use the raw field and its conversion for a comparison with a disk or memory limit.

`ab.Heartbeat` prints the latest complete marker it saw and the lowest **sampled** available memory on the machine over the last interval. It reports about every 30 s during the core. Its “GB” means thousands of MiB, rounded to one decimal place.

If a result is missing, [lost.py](lost.py) looks for a matching round job and collects clues from its log, with annotations as a fallback. It selects the last arm start and the last heartbeat independently. If the job stopped just after starting `after`, you might be reading `before`’s memory sample. “Never ran” means no matching job was found. A shutdown, lost communication or exit 143 can produce the out-of-memory label even with ample memory. Check the original log before drawing a conclusion.

## Running it

For a local comparison use a dedicated Linux checkout of the intended harness, clean committed arms, the [build prerequisites](../docs/guide/setup.md), space for the input, intermediate files and two environments, and the tools used on CI (`lbzip2`, `igzip` from isal, `pigz`). Keep the work on one filesystem for hard links. Use a fresh output directory. Leave release overrides unset. Give the sort its own card-figures directory too.

Here the two commits are HEAD and its first parent. Substitute a compatible baseline if that parent doesn’t run under this harness. The example assumes the sibling directories don’t already exist.

```sh
set -eu
data=e8c97e1d2b5f66c296e1b880deb66d31b4aeb006
git fetch origin bench-data
git worktree add --detach ../data "$data"
(cd ../data && sha256sum -c SHA256SUMS)
git worktree add --detach ../before HEAD^
export UV_PYTHON=3.13
(cd ../before && uv sync --frozen)
uv sync --frozen
out=$(mktemp -d "$PWD/../bench-result.XXXXXXXX")
export HF_HUB_OFFLINE=1 WIKIDATA_CARD_FIGURES_DIR="$out/figures"
.venv/bin/python bench/ab.py --data ../data --out "$out" \
  --arm before=../before --arm after=. --tier quick --rounds 1 --order forward
```

That’s **one forward job** with the full suite of checks. `--rounds 3` alone repeats the same order. To use the pairing in the workflow, run each order for each round number in its own output directory with matching `--seed`, `ROUND` and `ORDER`. Pass all six `results.json` files to `python bench/combine.py 3 summary.md …`. A single local machine and six CI runners needn’t give the same scatter. The [separate compute benchmark](full/README.md) takes a dump or a selection of compressed windows.

## Measuring another repository’s unreleased change

To measure an unreleased dependency, an arm can carry `bench/wheels` with one `owner/repo run-id artifact-name` per line. Choose a compatible Linux wheel. The workflow uses `gh run download` into that arm’s `wheels/` before sync. It needs access to an artifact that still exists. For a local check put the same wheel there too. Specify its exact relative path in `[tool.uv.sources]` in `pyproject.toml` and refresh that arm’s lock. Check the hash. Leave the wheel itself out of Git. A Git source builds on the runner instead. The manifest alone isn’t a benchmark trigger.

### The workstation bench (`just bench-i9`)

Sometimes the change to check is in the part of the code that chooses how much work goes to each core. An arm can choose a different path on a four-CPU runner and on the maintainer’s i9-10900K. The workstation recipe keeps four pipeline workers for quick. It doesn’t pin the whole job to four CPUs, and a variable you export for the experiment affects both arms.

[`i9.sh`](i9.sh) fetches from origin, checks for tracked changes and requires HEAD on a remote-tracking branch of origin. Give `just bench-i9 PR [BASE]` a PR number. The usual after arm is HEAD and the default before arm its merge base with `origin/master`. Check the two SHAs first. You can’t compare an arm to itself. The `bench:i9` label is a coordination convention. The script does not check it.

This runs six jobs **in sequence**, using each arm’s checkout and lockfile and the PR selection with no labels and an empty body. It uses the head’s harness in the usual case. The variant with an explicitly named after commit uses the invoking checkout’s harness. It combines the jobs locally, without the workflow’s latency or lost-job lookup. There’s no setup clock supplied by the recipe. Arm worktrees, environments, data and the dump slice can be reused. Check the metadata for versions, CPU and exported settings.

Once the attempt directory exists, look under `target/bench-i9/<UTC stamp>` for `meta.txt`, `suite.json`, each job’s directory, console log, summary and `outcome.txt` as far as the run got. Look for `COMPLETE`, `PARITY FAILED` or `INCOMPLETE: <step>`. The bare recipe **makes a bundle**. It doesn’t submit it. [bundle.sh](bundle.sh) includes regular files matching GNU find’s `-size -50M`, at most 49 MiB after rounding up to whole MiB. Symbolic links are omitted.

**Submission has external effects.** `just submit bench-i9 PR [BASE]` checks GitHub authentication, runs the recipe and expects exactly one new bundle, even if the measurement failed. [submit.sh](submit.sh) requires the tarball to be **smaller** than 95 MiB. It archives the bundle and SHA-256 on `evidence`. Then it posts a notice to the number on the first `pr` line in `meta.txt` if that number is a positive integer without leading zeros. The fallback is [issue #97](https://github.com/lmmx/wikidata-pq/issues/97). Review the environment entries and logs before sharing them.

An error can mean the archive is already there and the notice failed. Retry with `just submit-bundle TARBALL` at **the same path**. The parent directory and filename identify the run. Rename the file and you can get a different run id and a notice on #97, even with identical bytes. Why? The script looks for a directory inside the tarball with the same stem. It also checks the existing archive path for a different file and looks for a marker on the selected issue or PR before posting. Those steps aren’t one transaction.

#### The mibz2 version ladder (`just bench-i9-ladder`)

The [step list](i9-ladder.tsv) starts with #227’s historical pilot (`cd305f33` to `a3047bfe`, 0.3.1 to 0.3.3). The other seven steps go from 0.1.4 through 0.2.1, 0.2.2, 0.2.5, 0.2.8, 0.2.9, 0.3.0 and 0.3.1. They compare each recorded bump with the preceding one. Read the file for the SHAs. The pilot head and any other named after arm have to be reachable through the fetched branch refs. Having the id written down isn’t sufficient.

The [ladder](i9-ladder.sh) checks lock versions and uses this checkout’s harness. Passing step names selects a subset in file order, for example `just bench-i9-ladder 0.2.5 0.2.8`. **The bare ladder submits** its individual bundles, continues after a failed step and submits its own outcome table and logs to #97. Don’t wrap it in `just submit`. A complete ladder requests 48 jobs, each with two arms, and can keep nine arm worktrees and their environments. The old three-to-six-hour allowance was a planning estimate.

#### The workstation queue (`just workstation-queue`)

This is for the dedicated workstation. **It changes the checkout, can submit bundles and notices and by default attempts to suspend the machine.** Keep other work and the other project’s queue off that machine while measuring. Use `--no-suspend` to leave it running. That flag does not suppress posts.

* [run-queue.sh](run-queue.sh) reads `bench/workstation-queue.txt` and the waiter from origin’s master. Each non-comment entry has a name, branch and optionally `args=A,B` as the third field, followed by a description. `bench-i9.pr230 fix-writer args=230` would name the recipe `bench-i9`, the tag suffix `bench-i9.pr230` and the argument `230`.
* [Run signal](../.github/workflows/run-signal.yml) handles ready, hold and clear. The signal is the tag on origin. Check the actual `ready/<entry>` target and the absence of `hold/<entry>`. Moving ready doesn’t clear hold. A request to clear both can report success even if the deletion failed. The workflow checks the ready target for `ready`. It doesn’t verify the absence of both tags for `clear`.
* [await-submit.sh](await-submit.sh) checks for a clean checkout and verifies that the ready commit belongs to the fetched branch. It checks it out **detached**, tests for hold again and creates a marker **before** invoking the recipe. A failed run can therefore consume the attempt in that state directory. Once the first lookup has selected a target, changing or removing `ready` doesn’t cancel it. If the last lookup fails the waiter can still proceed. A hold that arrives after that check won’t stop a running process. Start and failure notices to #97 are best effort. `AWAIT_SUBMIT_NOTICES=0` suppresses those two notices only.
* The waiter runs `just submit` except for recipes listed in `self_submitting`, currently `bench-i9-ladder`. A single `just submit-when-ready ENTRY BRANCH` waits up to eight hours by default. The queue’s `--hours N` defaults to zero per entry. After a pass in which a command succeeded or failed it checks for new work, with a limit of ten passes including the first. `--wait H` adds polling every five minutes by default, resetting the wait after a batch. If the remaining time is less than one interval, it won’t poll again.
* Logs and `ran/<entry>-<sha>` live in `wikidata-pq/workstation/` under an absolute `XDG_STATE_HOME`, else under `~/.local/state/`. Read the summary even on exit zero. Held, timed-out and refused entries needn’t fail the queue. At the end the queue tries to return to master and fast-forward it. Check where it finished.

### The native decoder’s threads (`bz2threads.py`)

This [sweep](bz2threads.py) changes the requested thread count of the native bz2 decoder. `auto` unsets `WIKIDATA_BZ2_THREADS`. In the current checkout the default request is the smaller of the detected physical core count and four. Read the decoder’s log line to see what it used. An explicit request is checked against that line.

* `just bench-bz2-threads` tries `auto,2,4,6,8,10`. Calling the script directly defaults to `auto,1,2,4`. The recipe checks the files against their checksum list. If `bench-data/` exists already, check its revision too. Use a new output directory because `runs.jsonl` is appended to. The split sweep checks the split’s result, the manifest digest, the parser and writer counts and that it started from scratch. Wall and CPU in this sweep are for the split command, including its initial routing here. Leave out the second call to route. Peak RSS takes the larger sample across both commands, in MiB. The decoder-only test can be disabled. A parser count of three and two writer threads can pass, for instance when `RAYON_NUM_THREADS=2` carries through. What matters here is that the two counts stay the same **across runs**.
* The [bz2 threads workflow](../.github/workflows/bz2-threads.yml) uses two jobs. Read each job’s comparisons separately. With the `full` input it first runs fetch, so use options understood by both fetch and run. `group_source_gb` applies to this mode only and takes GiB. A given setting can make different numbers of groups in the two sets.
* `just bench-bz2-threads-full RELEASE` uses [bench-full](full/README.md) on a cached dump, by default `auto,4` and 24 windows of 25 MB. It checks the reported decoder settings and requires successful runs with a matching digest. It records the parser and writer counts without enforcing equality across runs. Check `post.published` too. Even an empty list of files has a digest. The sampled memory figure here uses decimal MB. `just bench-bz2-teams` selects `auto,8` for eight rounds. A recipe name doesn’t establish a library’s internal thread plan.
* By default the sweep rotates and reverses the order over twice as many rounds as arms, balancing positions. Read the medians and each round’s ratio to `auto` separately. The fastest median can have a paired interval containing 1. In one round even a single slower run can print “higher” and `±0.0%`. There’s no second observation to tell us how much this varies. Extra CPU per wall second saved uses the two **mean differences**, when there’s a saving.
* [`just bench-bz2-cap`](bz2cap.sh) was designed for **mibz2 0.5.6**. It defaults to release `20261019` and `auto,6,8,9` over eight rounds. Its version check rejects the current lock, **0.5.35**, before fetching a dump or starting an attempt. Its derived plans, worker counts on the i9 and old duration estimates belong to that experiment. Overriding the version check would not update the derivation.

See [the harness history](CHANGELOG.md) for the designs these experiments tested.
