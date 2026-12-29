# The compute benchmark

Suppose you already have the dump on disk. How long will this machine take to turn it into the files of both sets? And if you start with an empty disk, how much of that work can you do while the dump is arriving?

`just bench-full` can try each on the same bytes. The local run starts with a cached bz2 file. The stream run includes fetching the dump. In both cases the pipeline uses a directory on this machine in place of the Hub. It can spend time sorting, committing and checking the files there, without sending those bytes over your link. It stops short of promotion.

For the comparison between two commits on CI, including its model of a release on different links, see the [other bench](../README.md). This tool has its own version (`run.py`, 1.0.0). A full run here means the whole dump. The full tier there still uses samples.

## Running it

Use Linux and the [project environment](../../docs/guide/setup.md). Leave `WIKIDATA_DUMP_FORMAT` at bz2. The pipeline itself also reads gz but this harness names, samples and counts a bz2 file. Have `lbzip2` available even if the split uses the native decoder. Fetching samples uses `lbzip2 -dc` to count their uncompressed bytes.

Run these commands from the checkout. Here `20261019` is the date in the [record below](#the-runs-of-27-october-2026). Substitute a date still available from Wikimedia. Check [disk](#disk-and-memory-for-a-full-run) first.

```sh
just bench-full fetch --release 20261019
just bench-full run --release 20261019
```

The first command can take the time and space of a download. The second runs from disk. Use `--cache` on both to change the cache directory (`WIKIDATA_BENCH_CACHE` or `~/.cache/wikidata-pq/bench-full`). `--work` on the run chooses a separate parent for the work. Prefer absolute paths.

To try a smaller amount first, give **the same sample options** to fetch and run. This pair takes ranges across the dump. The third command fetches those ranges again during processing.

```sh
just bench-full fetch --release 20261019 --windows 24 --window-mb 25
just bench-full run --release 20261019 --windows 24 --window-mb 25 --out local
just bench-full run --release 20261019 --windows 24 --window-mb 25 --source stream --out stream
just bench-full report local stream
```

Use fresh result directories. The harness appends samples and step spans and reads matching finalise records already there. A previous overlap can leave three extra finalise records in a serial report. `report` rebuilds `result.json` and `summary.md` in each directory from its raw records. Keep them if you want to do this. A failure can leave just some of the records, including `run.log` and `meta.json`. Check the exit status, `ok` and **both** entries in `finalised`.

The [Compute benchmark workflow](../../.github/workflows/bench-full.yml) exposes the same choices on manual dispatch. This is separate from the full workload and full suite in [Benchmark](../README.md#two-tiers). The `scale` input is empty for a whole dump. For a smaller one, `--windows 24 --window-mb 25` passes to both fetch and run in local mode. In stream mode only run is called. The job always requests artifact upload, including on failure. Check which files were actually produced. Its timeout setting doesn’t guarantee your chosen runner can finish.

For a local control you already have, for instance a bz2 slice made by [dumpslice.py](../dumpslice.py), use a new name for each distinct input.

```sh
just bench-full fetch --release 20261012 --custom quick --file dump-slice.json.bz2
just bench-full run --release 20261012 --custom quick --orchestration serial
```

Here the date chooses a working layout. It doesn’t authenticate the origin of a custom file. `--custom` takes local input only. For the complete options see `just bench-full run --help` and `just bench-full fetch --help`.

### Which bytes did we read?

- **Whole dump.** On a fresh fetch, `download-dump` checks the file against Wikimedia’s md5sums. The harness computes sha1 and compares it if the published SHA1 is available. Check `sha1_checked`. This cache record needn’t include a SHA256.
- **Sample.** A custom fetch copies the file. The prefix and window modes splice ranges together. Give their fetch `--from-file PATH` to cut them from a local file. The cache record has the SHA256 of the resulting input.
- **Cache hit.** If both the file and its `.meta.json` exist, `fetch` returns immediately. It doesn’t rehash the cached file, inspect a replacement `--file`, or check whether the source changed. A local run also trusts these paths. Check the digest yourself if that matters to a comparison. Use a fresh cache to test a new source.
- **Stream.** The harness hashes the completed input outside the timed run. Look for `post.stream_matches_cached`. It’s present only if there was a cached SHA256 to compare with. Check it explicitly. A missing field supplies no comparison and a mismatch alone doesn’t turn `ok` off.

Why check the input before reading a timing per GB? With a cache entry, `dump.bytes` comes from the old metadata. The report uses that size **before** it tries `stream.bytes`, the last size seen by the monitor. In a test with two different synthetic dumps under one date, the cached file was 367,196 bytes. The stream read 17,804,337 bytes. Both sets finished. Dividing by the smaller size made the CPU seconds per GB about **48.5 times too high**. Even with equal sizes, compare digests. In the archived stream below, both counts are 598,776,139 and the SHA256 matches.

`--keep-dump` can move a successfully streamed file to an empty cache path. Keep work and cache on the same file system for the rename. For a scaled input it also writes metadata. For a **whole** dump this version can leave the file there without `.meta.json`. Local reuse then fails. Run `fetch` for the same date and cache to check the existing file and supply the metadata. Its space check still applies.

### What makes a useful sample?

A prefix (`--prefix-gb N`) is easy to repeat but can include chiefly large early entities. A small one can leave the scholar set empty. Windows spread the ranges through the file. Neither method promises particular shards, keys or counts.

For `--windows K --window-mb W`, divide the file by compressed byte offset into K equal spans, centre a W million byte request in each and clip to the allowed ends. Use disjoint ranges with W large enough. The minimum tested by the planner is 1 MiB, so `--window-mb 1` is too small. Leave at least 2 MiB at the end of the file (strictly more for a prefix).

A bz2 block may start between two bytes, and an entity can run over a block boundary. [splice.py](splice.py) looks for the block marker at all eight alignments and takes blocks bounded by successive markers. Away from offset zero it decodes enough of the head to discard the first partial line. It holds back up to four blocks at the tail to cut at a newline. The join can then preserve whole interior blocks, re-encode the cut ends and write a stream with the combined CRC. On the expected one-entity-per-line dump, that gives whole lines. A range may be too short to contain the necessary newlines. The proportion re-encoded can be substantial on short ranges. Passing a CRC check on this new stream doesn’t establish the checksum of the original dump.

Here is a cut tested on a synthetic file with Q1 through Q50000 in order. Two windows of 6 MB produced 30,844 lines. Read the numbers as inclusive positions in the original file. The spliced dump puts Q29171 immediately after Q20612.

```text
1    4316               20612         29171              43717     50000
├─────┬───────────────────┬─────────────┬──────────────────┬──────────┤
      └───────────────────┘             └──────────────────┘
      4316            20612             29171          43717
```

Here 26 interior blocks were copied and 11 re-encoded. The latter accounted for 27.76% of the resulting compressed bytes. The longer windows in the historical sample [below](#the-runs-of-27-october-2026) needed under one percent.

The harness checks for a nonempty part manifest on **each** side after the split. That’s a start. With P31 → Q13442814 in scholar but no labels for either id anywhere in the sample, even a nonempty set can have an [entirely empty lookup](../../docs/reference/claims-labels.md#when-the-whole-lookup-is-empty). On a fresh run this can fail in sort cleanup. Pick a sample that includes labels for some referenced ids.

Groups still close by the source bytes recorded for **one set**, including files built at split time. The defaults are about 1.92 GiB main and 2.16 GiB scholar. The length of the bz2 file alone won’t tell you the number of groups. A single group that only closes at the end leaves much less scope to overlap the work. `WIKIDATA_GROUP_SOURCE_GB` changes the rule for both sets.

## What runs together?

**Serial** waits for the split, runs scholar, then main, then finalise. A stream still downloads alongside the split. Within finalise the three passes can overlap unless `WIKIDATA_FINALISE_CROSS_RUN=0`.

**Overlap** (default) starts both sets’ runs at nice 10 alongside the split. They can take parts as they are numbered. With early finalise and cross-run both enabled, after a successful split and main run the first main pass can start even if scholar is still running. Scholar’s pass waits for the scholar run to succeed as well as its handoff from main. If cross-run is disabled, early finalise is just one main pass here. `WIKIDATA_FINALISE_EARLY=0` skips the early start.

After a successful overlap the harness still runs scholar, main and finalise in sequence. These `tail_` stages normally find completed work and resume by state. Their elapsed time counts.

For a whole stream the download writes a growing `.part` and checks md5 before renaming. For a scaled stream the splicer writes the part and renames when the stream is complete. `--connections` on `run` selects one to three connections for the scaled stream. For the whole dump see [the downloader](../../docs/reference/dump.md).

At the current end of the part, `dump._feed` can wait for more data. It feeds the native decoder by default, or the subprocess with `WIKIDATA_BZ2_DECODER=lbzip2`. The downloader can keep writing to disk while decoding is behind. The split limits pending input by bytes, with room for an oversize first batch. That limit covers only part of the memory in use. An md5 failure marks the download and moves the bad part aside. The harness can kill the follower on download failure. The split itself has [recovery checks](../../docs/reference/dump.md) for a failed download.

<a name="disk-and-memory-for-a-full-run-16-gb-laptop"></a>

## Disk and memory for a full run

The estimate is based on 103,488,697,311 bytes for 20261019. A new dump can be larger. For input size B, the default disk factor 2.9 and decimal GB, allow these amounts **free**.

| Check | Required space | With that example |
|---|---|---:|
| Full fetch on a cache miss | reference size + 10 GB | 113.49 GB |
| Full run, cached | 2.9 × cached B + 10 GB on the work disk | 310.12 GB |
| Full run, streaming | 3.9 × reference size + 10 GB on the work disk | 413.61 GB |

The extra B in streaming is the arriving input. In local mode the work copy is a hard link if possible, otherwise a symlink. For samples the run keeps the factors but omits the 10 GB. For streamed samples the estimate uses the planned ranges. `--disk-factor` changes the work estimate. `--force` bypasses the space refusal. Neither reserves space.

The default factor allows for group files held on this machine through finalise and for new files alongside the old ones. The [disk and memory estimates](../../docs/journal/2026-10-25-release-critical-path.md) describe a particular layout and machine. More memory for a sort or more files waiting for a committer can change the peak. Below 15 billion bytes of physical memory the harness warns. It doesn’t enforce a memory limit. See [tuning](../../docs/guide/tuning.md) for the finalise and overlap settings.

## What it records

By default the result is in `CACHE/results/NAME/`. `--out` overrides that. `--keep` keeps the work directory too. Inspect paths, environment variables, host details and logs before sharing.

- `meta.json` has the input and any cached checksums, preflight, machine, code and selected package and command versions. `code.dirty` looks at `src`, `reshape`, `pyproject.toml` and `uv.lock`. `describe` can report changes outside that list. The recorded environment takes selected prefixes, omitting names containing `TOKEN`. It isn’t a general redaction pass.
- `config` asks a fresh interpreter about each set before the per-stage overrides. For example, the default of six workers there doesn’t tell you how many an overlapping run used (`WIKIDATA_OVERLAP_WORKERS`, default two per set). For the actual decoder look in `run.log`. `decoder` can contain the command for lbzip2 even when `bz2_decoder` is native.
- The clock for the run includes starting, waiting for and resuming stages. It excludes the preliminary machine and config probes, post-run digest and report. `stage_*.json` uses [wrap.py](wrap.py) to collect resource usage of the waited-for child, including work it reaped. Cores = CPU seconds / elapsed seconds. Read and write counters use 512 bytes per block. `maxrss_one_process_mb` is Linux max RSS in KiB divided by 1,024, hence MiB.
- `*finalise_run*.json` details work **within** those stages. The step spans, including group closes and claims_labels, come from `spans.jsonl`. A committer can charge CPU to the step running alongside it. Never add these breakdowns to the stage totals.
- Check that `/proc/PID/task/TID/children` is readable for the measured processes. The monitor starts at the stage wrapper. Without child lists its sampled RSS can cover the wrapper alone. On a Linux system missing those files a split showed **9 MB** sampled while the separate wait record saw one process reach **2,361 MiB**. Span CPU can also miss live workers. Use the stage records above for CPU, and check the process tree independently before sizing a machine.
- `timeline.jsonl` samples by default about once a second. Tree RSS in the report uses decimal MB, can include the same shared pages in several processes and can miss short peaks. Machine memory in use is total minus available. Disk taken is the greatest fall from the first free-space sample. The less frequent work-tree sample counts allocated blocks once per inode, including a hard-linked dump. Device and network counters, where available, can include unrelated processes.
- The first chunk time is the first **sample** seeing a complete line of the split manifest. First parts use the two numbered manifests. The monitor counts newlines as files grow. It starts again if a file shrinks below the last complete offset. A same-length replacement can leave an old count. Counts at download end use the last sample up to the reported end, falling back to the first sample. These don’t date the exact writes, let alone completion of processing by the next stage.
- The stream rates measure **file growth**, using endpoints ten samples apart. Change `--interval` to 0.2 and a “10s” rate can span about two seconds. The first flat interval and flat intervals at final size don’t enter the quantiles. Growth and subsequent stalls below final size can. `net.jsonl` is the splicer’s piece log when streaming a sample.
- The stage “bound” is a heuristic. Reaching 85% of the CPU count by mean cores gets the first label. Otherwise at least 15% machine iowait gets the disk label. The remaining test uses idle plus iowait below 10%. Overlapping stages share those counters. `other_cpu_s` subtracts the stage’s or run’s CPU from the machine’s estimated busy CPU over sampled endpoints. It can include monitoring, other stages and sampling error.
- `result.json` aggregates the records. `summary.md` prints a selection. For a sample, the model multiplies the whole run’s wall, CPU and fall in free space by 103,488,697,311 / compressed sample bytes. Its `per_gb.pipeline` groups just `run_main` and `run_scholar`. The total also counts their tails if present. The finalise row includes any early and tail finalise. A whole input doesn’t get that linear projection.

<a name="no-transfers-on-the-timed-path-the-stand-in-hub"></a>

### What happened in place of a transfer?

The hook in [sitecustomize.py](hook/sitecustomize.py) installs [standin.py](standin.py) for the pipeline’s Hub calls. The run sets offline mode for the Hub client, disables telemetry and uses a loopback endpoint. A build branch is represented by files in the work directory. No live Hub service or authentication is required.

For many operations the stand-in makes a hard link. On link failure it can copy the file. A single-file upload can write bytes directly. All this, plus walking directories, logging calls, checking files and hashing them, takes time on this machine. `standin_overhead` measures just the stand-in’s SHA256 work. Results can be reused under a key of device, inode, size and modification time.

`transfers_not_timed` totals files and bytes from `hub_uploads.jsonl` and `hub_downloads.jsonl`. These are the logical operations answered locally. A real transfer can send different bytes after deduplication, incur commit latency or wait for the link. Dividing the total by a chosen link rate gives a scenario.

The post-check takes the last placement per path from `hub_placed.jsonl`, skips vanished paths and compares inode, size and modification time. Zero changes means these attributes matched for the paths checked. A same-size rewrite with restored modification time can pass. Read `placed_checked` beside `placed_files`.

By default `post.published_digest` covers the relative path, a zero byte and the binary SHA256 of each Parquet file in the build branches in sorted path order. This checks much more than row equality, including the choice of filenames and encoding. It says nothing about a changed README. Check `post.published` too. With no Parquet files, the function still returns the SHA256 of empty input. `--no-digest` skips this comparison aid. The harness doesn’t require another run to match.

Cards are on by default for the whole input, off for samples, which may omit the example entities needed to make the figures. `--cards` and `--no-cards` override this. Figures are directed to per-set directories under `work/card-figures`. Keep the work directory to inspect them.

<a name="validated-on-the-campaigns-machine-scaled"></a>

## The runs of 27 October 2026

[results/](results/) contains seven pairs of JSON and Markdown files from a 4-vCPU Xeon VM with 16.9 GB RAM. These runs of release 20261019 are **samples**. The split then used lbzip2. The records predate today’s native default. They give `95fdbf7` for the first session and `f55a5f8` for the second. All seven have a dirty suffix on `describe` and `dirty: false` for the narrower check. Keep the session and input with each figure.

In the five windows runs, 24 ranges of 25 MB gave 598,776,139 compressed bytes and 11,187,355,157 bytes of JSON. 21,231 blocks were kept and 85 re-encoded (4,680,112 compressed bytes at the ends, 0.78% of the output). The split found 846,174 entities. The two controls used a particular 79,247,269-byte CI slice of 33,220 entities. For each input, its SHA256 and the digest of the Parquet output agree across the retained runs.

| Start in directory name | Session | Input and order | Elapsed s | CPU s | First chunk s | Tree RSS peak MB | Fall in free space GB |
|---|---:|---|---:|---:|---:|---:|---:|
| 074539 | 1 | windows, serial | 415.12 | 1194.6 | – | 12155 | 1.333 |
| 075756 | 1 | control, serial | 85.17 | 184.9 | – | 2783 | 0.187 |
| 080011 | 1 | windows, overlap | 444.77 | 1310.9 | – | 12071 | 1.333 |
| 094113 | 2 | windows, **stream**, overlap | 518.20 | 1503.9 | 12 | 12131 | 1.373 |
| 095029 | 2 | windows, overlap | 481.96 | 1426.5 | 9 | 12185 | 1.392 |
| 095900 | 2 | windows, serial | 467.69 | 1346.5 | 7 | 12191 | 1.334 |
| 100717 | 2 | control, serial | 97.32 | 210.5 | 21 | 2797 | 0.189 |

All except the stream ran from disk. The fall in free space during the stream includes the growing dump. The first session lacks the first-chunk measurement.

### Where did those 467.69 seconds go?

[095900](results/20261027-095900-windows24x25m-local-serial/result.json) ran the stages serially. Dividing split CPU by wall gives 3.83 cores. The main run averaged 1.38. We’d need more than these totals to distinguish a serial section from time waiting.

| Stage | Elapsed s | CPU s | Cores | Sampled tree peak MB | Written GB |
|---|---:|---:|---:|---:|---:|
| split and route | 188.716 | 723.203 | 3.83 | 2421 | 1.006 |
| scholar run | 10.830 | 19.027 | 1.76 | 1245 | 0.349 |
| main run | 26.752 | 37.030 | 1.38 | 1232 | 0.491 |
| finalise | 241.230 | 567.245 | 2.35 | 12191 | 1.093 |

Group closes took 5.48 s in scholar and 19.86 s in main. In finalise the passes took 136.049, 98.217 and 6.988 s. The last one started at 460.4 s while scholar was still going until about 461.5 s. The claims sorts accounted for 109.69 s main and 81.33 s scholar. Building claims_labels took another 4.63 and 2.99 s of wall (15.89 and 10.24 CPU seconds).

The sampled peak of memory in use on the machine was 12,837 MB. The stand-in counted 782,949,330 bytes in group uploads, 743,789,249 in commits, 57,689 in file calls and 782,949,330 in downloads. Its hashing took 5.44 CPU seconds, 0.40% of the stage CPU total. Of 7,569 placements it checked 2,995 paths after the run.

### What changes with the denominator?

Compare windows and control **within** each session, both local and serial.

| CPU seconds per GB of bz2 | Windows 1 | Control 1 | Windows 2 | Control 2 |
|---|---:|---:|---:|---:|
| split | 1065.7 | 847.2 | 1207.8 | 1042.1 |
| pipeline | 85.7 | 179.0 | 93.6 | 219.8 |
| finalise | 843.6 | 1307.0 | 947.3 | 1394.7 |
| total | 1995.1 | 2333.2 | 2248.8 | 2656.2 |

A compressed byte in the windows gave 18.68 bytes of JSON, against 13.69 in the control. The split used 1.26 and 1.16 times the control’s CPU per compressed byte. Divide those ratios by 18.68 / 13.69 and you get **0.92 and 0.85 per JSON byte for the split**. Use the total CPU instead and you get **0.63 and 0.62**. These ratios include fixed costs spread over very different numbers of bytes.

The [earlier investigation](../../docs/journal/2026-10-27-compute-frontier.md) used twelve other windows and isolated functions. Its 1.27× line cost and its model of how much the split might be understated answer different questions.

The comparison column in `report.py` uses fixed assumptions drawn from that investigation, 12,000, 5,700 and 7,980 seconds for the three stages on four cores. Multiplying by four and dividing by 103.489 GB gives about 464, 220 and 308 CPU seconds per GB. Treat these as an old bench 17.12 comparison. The [six saved jobs at 8f7720b](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/runs/quick/8f7720b543af7cbaf0b063114551abccc8b46619.json) span three EPYC models. Simple means of their after-arm estimates are 11,978, 5,607 and 7,890 seconds. See the [current model](../README.md) separately.

### What do we learn from streaming?

The two overlap runs in session 2 used the same compressed bytes. The raw timelines aren’t in the archive. To compare their saved results without rebuilding them, use **two** arguments to `report.py`, from the root of the checkout.

```sh
python bench/full/report.py \
  bench/full/results/20261027-095029-windows24x25m-local-overlap \
  bench/full/results/20261027-094113-windows24x25m-stream-overlap
```

On two connections the download stage took 86.74 s, averaging 6.90 MB/s of output. The nine positive intervals give p10, p50 and p90 of 4.33, 7.43 and 9.11 MB/s. The first chunk appeared at about 12 s. By the download’s end the monitor had seen 24 of the eventual 85 chunks, 24 main parts and 23 scholar parts.

The elapsed difference was 518.20 − 481.96 = 36.24 s, or 7.52% of local wall. The comparison calls `1 − 36.24 / 86.74`, about 58%, “hidden”. It’s arithmetic on two elapsed times. The download stage itself used 36.378 CPU seconds, including splicing. CPU seconds can accrue on several cores during a second of elapsed time. Neither their numerical similarity to the wall difference nor the average rate tells us whether the decoder ever waited. A faster stream run could even give more than 100% by this formula. Check input hashes, versions and settings yourself. The comparison doesn’t require them to match.

<a name="uncertainty"></a>

### How far can we project?

Apply the linear factor 172.83 to the two local serial window runs and you get 19.93 and 22.45 hours. For the four local window runs it gives about 230–241 GB of additional disk. These are scenarios. Fixed costs may matter less at release size, while larger sorts, more groups or competition for memory may cost more. Neither projection supplies an upper bound.

Each combination ran once per session in these records. On the same serial windows, session 2’s scholar run took 6.9% longer than session 1’s, the split 14.3% longer. On the control, scholar took 32.8% longer. Estimated extra work averaged about 0.03–0.08 cores across the retained runs. That doesn’t identify the cause of the changes. Compare the two schedules on your own workload before relying on a saving.

## Versions

The result and machine metadata record `tool_version`. This harness still says 1.0.0. Check the code revision and dirty state as well as that number. For instance, the release code can change its decoder while the compute harness keeps the same version.
