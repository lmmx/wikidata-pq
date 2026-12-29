# Reading the debugging runs

These files go with experiments on the older Parquet source. For measurements
of the dump pipeline see [bench](../bench/README.md). Some of the scripts here
still run real work. In particular `run_instrumented.py` calls `wikidata.main.run`
with the current configuration.

## How much memory did it need?

A useful first question is **whose memory?** The top panel in each
[pipeline plot](pipeline_mem/plots/) comes from the process that called
the pipeline. VMS includes virtual address space. RSS counts resident
pages. A child can use substantial memory of its own while this line stays
flat. At the bottom, used and available are system readings from psutil.
The upper edge adds those two readings. The dotted line shows psutil’s own
percentage on the right scale. Other jobs on the machine count here too.
The byte quantities labelled GB use 2³⁰ bytes to the unit (GiB).

| January 2026 plot | Time span | Samples | Largest recorded RSS, GiB |
|---|---:|---:|---:|
| [001](pipeline_mem/plots/001.png) and [002](pipeline_mem/plots/002.png), identical files | 121.3 min | 110 | 78.3 |
| [003](pipeline_mem/plots/003.png) | 583.7 min | 690 | 64.8 |
| [004](pipeline_mem/plots/004.png) | 753.8 min | 990 | 64.8 |

003 and 004 start at the same second. Their peaks agree with the first
690 and all 990 readings in `pipeline_logs/004.log`. The original time series
Parquet isn’t here. The plotter connects samples in file order. The first
plot averages about 67 seconds between samples. Sleeping for five seconds
between passes through a Python thread doesn’t fix the time of its next
reading. A higher peak could come and go in between.

The plotter’s summary arrow runs from minimum to maximum. It writes
`misc/pipeline_mem_plot.png` even with a separate `-o` filename.
The monitor writes periodically and on a normal stop. For example
`001.log` has 113 memory lines, three more than plot 001 has samples.

## What stopped the run?

| [Log](pipeline_logs/) | Memory readings | What you can see |
|---|---:|---|
| 001 | 113 | GDB reports SIGINT |
| 004 | 990 | Schema mismatch on `chunk_0-00522-of-00546.parquet`, exit code 01 |
| 005 | 20 | GDB reports SIGINT |
| 006 | 73 | Polars error deserialising JSON, exit code 01 |
| 007 | 1 | `language` missing from a frame containing `labels`, exit code 01 |

A stack at an interrupt says where the process was when interrupted.
None of these five logs records a segmentation fault.

## Reading the sweeps

The [small reproductions](leak_debugging/) repeatedly take the first
*n* rows from files of chunk 0 and normalise just the claims. The horizontal
axis in the [sweep plots](leak_sweeps/) counts files in a pass. `n` in the
legend is the row limit per file. RSS is read **after** processing that
file. A line can start higher than its predecessor ended because the
passes share a process. Changing *n* changes which claims are seen as well
as how many. The curves alone can’t establish a leak or its cause.

The figures show different sets of row limits. `leak_sweep_full.png` also
shows available system memory. The plotting script here reads
`misc/repro_results/combined_sweep.parquet` and draws RSS only.
The samples and full set of rendering steps for those images aren’t
tracked. Treat them as observations.

## What the other scripts test

All three `bench_*.py` scripts expect a prefix such as `chunk_0-00004`
to select exactly one file with a suffix like `-of-00546.parquet`. Check
the worker output. A worker can report FAILED and the parent still exit
zero. On Linux their RSS figures divide the worker’s high-water mark
in KiB by a million, including imports and incidental work.

* `bench_genson_versions.py` asks uv to run Python 3.12 with several
  polars-genson versions (0.7.4 to 0.7.6 by default). The timer covers
  schema inference on a frame already read. Polars itself is unpinned.
* `bench_claims_step.py` decodes a temporary column of JSON strings
  using Avro metadata and writes the nested claims. The current
  [processor](../src/wikidata/process.py) can take a file already built
  by the split. When it has to normalise JSON it takes a typed Arrow stream
  through further checks and writes statement rows.
* `bench_extract_invariants.py` compares normalisation with and without
  extracting label maps. The option exists in polars-genson 1.6.1.
  To see why the dtype check can fail, follow a property’s label down
  through `claims → Map → List → mainsnak → property-labels`.
  `strip` descends through structs and lists. It stops at the map.
  One check on the values is to restore the labels from the lookup,
  matching **both** field and key, and compare to the full rows.
  A matching dtype alone would still miss a changed label.

`extract_bad_rows.py` prints claims at row indices 400 through 908 of
`chunk_0-00057-of-00546.parquet`. `ddmin_schema.py` tries to find a small
input where a separate `genson-cli` process infers a record in place of
a map. Treat the saved rows as a candidate. Re-test the same failure
with the intended flags. The range test sets `--max-builders 100` and
the subset test uses 1,000. Invalid JSON output can count as a failure.
The script writes temporary JSONL files with automatic deletion disabled.

Even a repeatable failure can have several causes. Suppose row 0 suffices,
and rows 4 and 5 together suffice too. On rows 0 through 7 the search
can return 4 and 5. Removing either makes those two pass. That doesn’t
rule out the shorter example at row 0.
