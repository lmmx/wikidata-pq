# Proposed text for help and docstrings

This is a reading guide to the proposed patches. The exact text is in [fragments](fragments). The help changes keep the signatures and executable statements intact. Generated sentences and labels are separate. Paths without a directory start at `src/wikidata/`. [Signature inventory](evidence/api.tsv) lists the command entry points, re-exports, named module definitions and native extension. Merely being callable in Python doesn’t establish a stable external API.

## Entry points

The ten installed commands load callables which can all be called without Python arguments. Except for the gate parsed by `finalise-release-runs`, use the configuration and recipes. For instance a positional date to `split-dump` doesn’t set `WIKIDATA_RELEASE`. `just split-dump DATE` sets it. Don’t probe these commands with `--help` on a working tree containing data. A function that doesn’t parse arguments may simply start work.

| Command | Function | Context or effect |
|---|---|---|
| latest-dump | dump.run_latest | queries the dated listings for the selected format |
| download-dump | dump.run_download | retrieves and checks one dump |
| split-dump | dump.run_split | writes both sets’ inputs and ordinarily finishes routing |
| process-wikidata | main.run | processes and pushes one set, also calling finalise in the older mode if processing succeeds |
| finalise-wikidata | main.finalise | compacts, sorts, commits and can finish by pushing cards |
| finalise-release-runs | cross_run.run | starts main, scholar and main, with optional `--after FILE` |
| promote-release | hub.run_promote | updates release refs and main, set by set |
| download-wikidata | main.download | requests local snapshots of the target repos |
| card-stats | card_stats.update_stats | recomputes stale figures for configured sample tables |
| render-cards | main.render_cards | writes local Markdown from templates and figures |

### Recipe help

The two columns of [help as seen in the listing](evidence/just.tsv) are the replacement guide for `Justfile` and `.just/submit.just`. Just 1.60.0 uses the last contiguous comment line above a recipe. In the original `overlap-release` appeared with “run has ended with 0”. [Revised output](evidence/just.txt) and [full comments](fragments/help_commands.py) describe the default path and which commands have external effects. They also flag the historical cap experiment against this checkout’s lock. The guards and command bodies are unchanged.

## Release processing

**dump.py, module opening on split** (lines 8–20)

> For bz2 the default split uses the in-process mibz2 decoder. The worker request defaults to the available physical core count capped at four, with a logical-core fallback. Select lbzip2 separately. For gz the split looks for igzip, pigz or gzip.
>
> Each batch supplies up to two parts, one per set. The logical columns are id and JSON for labels, descriptions, aliases, sitelinks, claims and entity. A part can store only id. Look for built tables next to it and use the part’s manifest entry to tell which columns remain to decode. The four term and sitelink columns are built or left together.

**process.py, process**, replace the data_dir and output_dir entries

> data_dir: Directory containing release parts and companion tables, or the parent of the older build’s huggingface_hub mirror.
>
> output_dir: One subdirectory per selected table. A release has seven, including entities. The release’s per-chunk claims_labels is a placeholder until finalise. The older source has six and supplies label maps in claims. A built table with no rows can have an index alone. In this revision the older reference layout can fail in canonical_coordinates and write_refs. See [reproducer](checks/older.py).

**partitioning/transforms.py, prepare_map_record and prepare_for_partition**

> Expand a sitelink map. Unnest the value’s fields, including badges where present, and discard the map key.
>
> Prepare a lazy frame for the partition sink. The release entities branch retains rows with null fields. Other branches drop input rows with top-level nulls before the table-specific transformation. Nested nulls can remain. In particular this function can discard a flattened statement lacking qualifiers. The normal chunk loop calls place_unsplit on the already shaped claims and entities directly.

**push/core.py, push_group**, replace the first sentence

> Upload this group’s files from each populated table’s staging directory with upload_folder, selecting the group by pattern. A retry after a partial success can call upload_folder again for a table that already returned.

**push/groups.py, chunk_range_name**

> Return chunks-FIRST-LAST with both indices zero-padded to the larger of five and the number of digits in last_chunk. When following a split, last_chunk is the highest number known at that point. Crossing 99,999 during the run could change the width.

**main.py, download**

> Request a snapshot of each selected table repo, at HUB_REVISION, under hub_dir/table. Snapshot reuse is up to the installed client. This function neither compares a manifest with the downloaded files nor removes unrelated files.

## Sorting and refs

**sort_by_id.py, cell**

> Take the first SORT_CELL_CHARS characters, or the whole id if shorter. With seven characters, Q123456, Q1234567 and Q12345679 all give Q123456. In string order the rows of a cell form one interval, so a cut between cells can’t separate equal ids.

**sort_by_id.py, KeyPlan.part_rows and KeyPlan.pack**

> part_rows uses the ceiling of rows divided by parts, taking at most the remaining count at each offset. It assumes those offsets don’t pass the end of the key. Tiny targets can violate that assumption.
>
> pack groups consecutive buckets at the nearest cumulative row counts to the desired cuts. It drops duplicate cuts and cuts at the end. The result can have fewer groups than requested even when there are enough buckets.

**claims_refs.py, last paragraph of module description**

> A nonempty list of sidecars is used when the sum of the recorded statement counts equals the sorted claims row count. A mismatch sends us back to the sorted files. This assumes the sidecars belong to this set and release. A stray file can offset a missing one with the same number of statements.

**cards.py, push_card**

> Use the configured build branch when it exists, otherwise the default branch. Upload README.md only if the text differs. Return whether an upload was made. Branch absence alone doesn’t establish promotion.

## Earlier pull and operator scripts

**pull/core.py, pull_chunk** (also replace the module’s idempotence claim)

> Take INIT and interrupted PULL rows for one chunk. Compare sizes initially under root_data_dir, and after requesting files under root_data_dir/huggingface_hub/repo_id/data. Those are different directories. A loose file can suppress the request. Mark files PULL before the batch call.

**pull/download.py, comment above TRANSIENT_ERRORS**

> Retry the listed exception classes, including the client’s wrapper for an incomplete snapshot. The HTTP exception test doesn’t distinguish status codes, so this can also retry a persistent denial.

**scripts/release_eta.py, module introduction and steps**

> Check progress in a fixed display order. Stop checking at the first incomplete step and print the remaining steps with dots. Estimate a rate between distinct recent events. A gap between them counts, a gap after the last doesn’t. A run can be working on several other steps. Promotion is never checked.
>
> Refs and claims_labels have ledger stages. Per-file refs and language group files supply counts on some paths. Reusing sidecars and writing sorted parts directly can bypass those counts.

**scripts/hub_audit.py, routed**

> Sum the older route log only. Parts already routed while splitting are recorded in the split and per-set manifests and can be absent here. Don’t use these totals as the entity check on such a run.

**scripts/bench_workers.py, module caution**

> Historical trial for self-contained source chunks. setup_trial links only the numbered parts. The pipeline can require their built tables and indexes too. The trial still overrides the group close, but the threshold functions it assigns no longer choose a group. Its source MB count uses just the parts.

## Native boundary

**reshape/src/bz2_py.rs, Bz2Decoder** (class help)

> Pass a positive thread count. The only in-process backend is native. The slot request defaults to twice the thread request. The backend can adjust both. A feeder can write compressed bytes while a reader drains the decoder. Close ends input. The context manager closes input on exit. Drain before join, which cancels before waiting. A line already buffered can survive cancel. Use readinto with a writable contiguous byte buffer for raw output, or lines with a positive count for batches of dump entities. Only interpret zero from readinto as end of stream with a nonempty buffer. The line reader gives None after the last batch. A bad stream can be reported after earlier output.

**reshape/src/lines.rs, Lines**

> A batch retains the decoded blocks while the reshape reads from them. Indexing from Python with a nonnegative position makes a bytes object for that line. Negative indices and slicing aren’t supported. After release the count and nbytes remain available but reading the lines raises RuntimeError.

The extension’s other functions accept internal plans, arrays and job descriptions. Consult their callers in claims_build.py, partitioning/fused.py and push/core.py before treating the introspected parameter lists as a wire format. See [boundary cases](evidence/boundaries.txt), [operator cases](evidence/operations.txt) and [dispatch](evidence/contracts.txt).

## Dataset cards

**cards.py, module opening and render_card**

> Combine handwritten text and examples with local counts, sample rows and coverage. Check the figures’ input digest and a few literal subset patterns. The renderer doesn’t execute examples or verify that a tag exists. A table without metadata gets just the all config and, on a release, its date. The template’s other known placeholders become empty strings.
>
> Pick the configured default when that folder exists and all otherwise. Rank key examples by descending bytes, then name. Take up to three and one remaining key with a hyphen, if any.

**card_stats.py, introductory paragraphs**

> For labels, descriptions, aliases, links and claims_labels, take sample rows of selected ids from the selected keys. For the four language tables count Q and P ids separately, by numeric part after the prefix. The claims_labels counts use bare ids in ref, excluding unit URIs. Use flags up to the highest number of the prefix in the table.
>
> Check totals per key on recomputation. The input digest covers the metadata entry, sample specification, id column and prefixes. It doesn’t include the contents of the files or the generated statistics.

## Demo help

Replace the opening assertions in the indicated scripts. Keep the existing argument synopses. The current default claims plan keeps a subject together within each set. Warnings about file cuts apply when using other layouts. The [new demo page](drafts/demos/README.md) gives the worked counterexamples.

| Under demos/ | Proposed text |
|---|---|
| item.py | Read one subject’s display tables from DATA/table/key/*.parquet. Use the available label languages in the requested, mul, en order. Show selected main values and any matching names. Null datatypes and text outside the chosen languages can disappear from this display. |
| ancestors.py | Follow non-deprecated father and mother statements in batches of 50. Visit each id at its nearest generation. The CSV includes the starting person. It shows one parent of each kind and the earliest reported years. |
| divisions.py, current | Exclude a non-null end time. Keep the best rank per id and property. For one row take the first after sorting by descending point-in-time or start string. Dates aren’t checked against today. |
| timeline.py | Chart non-deprecated statements with a date we can extract, treating population separately. For units this demo looks up the trailing Q id. If claims_labels has the full URI the unit name can be missing. |
| classes.py / algorithms.py / concepts.py | Visit non-deprecated subclass links breadth first, choosing one parent on reaching a class. Then find direct instances of those classes in these files. A class with several parents can have more than one equally short path and only one recorded family. |
| wikiprojects.py | Count focus and maintenance statements and distinct linked ids. Exclude P1181 subjects before looking at the selected project’s relations and shared members. |
| properties.py | Sum per-file distinct subject counts. One id can straddle each boundary, including for the same property. The total can overcount by up to the number of boundaries on a single sorted set. Popularity uses local Wikipedia-like link folders. |
| news_ids.py | Use direct non-deprecated instance-of statements on P ids. --ids-only returns before the usage count. The classification describes this edition and may miss sites. |
| bearers.py | Count distinct bearers overall. For kinds and co-occurrences, consider only files with a matching statement for that id. The lift calculation uses those file-local counts. The random sample spans all bearers. |
| export_bearers.py | Write one row per retained id. A fact or exclusion in a file without the matching property for that id can be missed. n_outlets counts distinct requested properties. Each --not-a root triggers its own subclass search. |
| news_topics_core_view.sh | Items with at least five different selected property ids. They can refer to fewer than five different outlets. |

## Identifiers and the Space

These replacements qualify the opening help, including the relevant inline comments. See [the writer’s schema](drafts/sae/dataset_card.md) and [search limits](drafts/space/README.md).

| Location | Proposed text |
|---|---|
| sae/id_sets.py, first two passes | Count distinct non-deprecated external-id properties present for each subject within each claims file. Sum the property counts, then keep the most frequent properties by threshold. Count the resulting sets within each file and combine equal sets across files. A subject split across parts can count more than once, or its fragments can fall below the threshold. |
| sae/train.py, sampling and report | Draw sets with replacement, weighted by the count of each set raised to alpha. At zero, all distinct sets are equally likely. At one, their probabilities reflect subject counts. Give each set a 1% chance of being held out. Sample that pool with the same exponent for 25 batches and report the fraction of input properties recovered at set size, pooled over those draws. |
| sae/export.py, steps 1–3 | On the selected device encode every distinct set using the saved threshold. Assign an active feature outside group zero one parent from the earlier groups, by the largest count of subject occurrences on which both are active. An assignment can have zero overlap. For examples use top-three activation, then Wikipedia links. |
| sae/neighbours.py, seed_id | For an English label choose the code with the most features, breaking ties by string id. This measures the length of the code. A subject with more identifier properties needn’t have more features. |
| sae/publish.py, items and postings | A lookup reads the groups whose key ranges can include the id or feature. An item’s kinds use Q-valued P31, then P279 for Q subjects without a P31 kind. For Q postings, quantise the weight divided by the full norm. Summing products over selected features can understate the full dot product. Quantisation can move it either way. |
| space/data.js, opening and hubBuffer | The first request asks for the last MiB. The reader can reuse the returned URL and cached byte ranges. On a refused response it tries once more at the original URL. A whole-file reply can break the first suffix read. A failed open can stay cached. The current trimming calculation doesn’t bound cached postings at six million. A supplied expiry comes from the URL. Otherwise allow 30 minutes before the one-minute margin. Read all of features and classes and use statistics for lookups on the other tables. |
| space/data.js, members, search and items | A failed member read also returns an empty list. Name matches are ranked within the row groups visited. A later group can contain another exact match. On id lookup read overlapping groups and then filter on id. |
| space/data.js, neighbours | Find Q ids in the lists of the heaviest eligible features. Sum products of the seed’s weights and the stored normalised weights, then divide by the seed’s full norm. The helper defaults to twelve features and thirty results. The page supplies its own limits. The shared-feature bit mask has 32 bits. |

## Text generated for the benchmark

These are reading copies. The staged strings for the compute benchmark and the records introduction are in [help_full.py](fragments/help_full.py) and [report_copy.py](fragments/report_copy.py). The latter asks the reader to check the byte count for streamed inputs. It changes descriptions in new reports. See [the comparisons](evidence/reports.txt).

### bench/record.py, module and HEAD

Module opening, before “Usage”.

> Append a summary to records.jsonl and write the supplied results to `runs/<tier>/<after-sha>.json`. A repeat replaces that JSON file at this revision. Rebuild RECORDS.md from the summaries. Keep the historical store commit to recover the corresponding inputs. From bench 17.15.0 include job times when setup was reported.

Opening of the generated view, in place of the paragraph under Records.

> One row per recorded comparison. Look up its base, head, run and harness version together. Eligible pushes to master use the quick workload. Manual runs with the full workload and full checks can also appear. The table headings give configured chunks and group settings. The split can change both counts.
>
> Speed is the mean of the rounds’ speeds for `wall`, processing through the group close. The `±` gives their sample standard deviation. Since 17.1.0 each round’s speed is the geometric mean of before / after times measured within each job. Dividing the two columns of mean times needn’t reproduce it. The current workflow summary includes finalisation in its headline when available. [Worked comparison and earlier scoring rules](https://github.com/lmmx/wikidata-pq/blob/master/bench/RECORDS.md).

### .github/workflows/bench.yml, dispatch input descriptions

See [the dispatch text](fragments/workflow_copy.py) for all 18 inputs across five forms and the site workflow comments. These are separate review suggestions. The workflow files in this branch are unchanged.

For the reader choosing between them, [the benchmark guide](drafts/bench/README.md#two-tiers) gives both workload and suite. To run on a dump follow [the compute benchmark](drafts/bench/full/README.md). For a thread sweep read [the separate workflow section](drafts/bench/README.md#the-native-decoders-threads-bz2threadspy).

### bench/full/run.py, module description used by the parser

> Measure the work of the release pipeline on one machine with a local directory in place of the Hub. See bench/full/README.md for the samples and disk requirements.
>
> ```text
> run.py fetch  --release R [--prefix-gb N | --windows K --window-mb W | --custom NAME --file PATH]
> run.py run    --release R [--prefix-gb N | --windows K --window-mb W | --custom NAME]
>               [--source local|stream] [--orchestration overlap|serial] [...]
> run.py report OUT_DIR [OTHER_OUT_DIR]
> ```
>
> `fetch` prepares a bz2 file and metadata. An existing pair is reused without checking the bytes again. A fresh whole fetch checks md5 and compares sha1 when available. Prefixes and windows keep a digest of the sample. Use a new custom name for a new local file.
>
> `run` uses the cache by default. A stream includes the time to fetch the input and lets the split follow the growing file. Custom files are local only. Overlap starts both sets alongside the split and checks them again afterwards. Serial waits for the split and processes scholar then main. Finalise can overlap passes in either mode. No promotion.
>
> `report` regenerates reports from raw records in existing result directories. A comparison is descriptive. Check inputs and settings first. For two directories containing only result.json use `python bench/full/report.py A B` instead.

For `--keep-dump` use “Move a successful stream into a vacant cache path. Use one file system for work and cache. A whole dump then needs fetch to supply metadata.” For `--connections` use “Connections for a scaled stream (1 to 3). The whole download uses WIKIDATA_DUMP_CONNECTIONS.” For `--prefix-gb` use “Sample an initial range of the bz2 file in decimal GB. Leave room at the end and include both sets.”

### Justfile above bench-full

> Time a local or streaming bz2 input through finalise with an on-disk stand-in for Hub calls. A stream includes download time. For local runs fetch first using the same date and scale. An existing cache pair is trusted. See bench/full/README.md for checksums, defaults and disk requirements.

### bench/full/standin.py, opening description

> In place of each supported remote operation use files below `root/{owner}__{repo}/{revision}`. Prefer hard links for file paths. Copy on link failure. Byte uploads may be written directly. The placement log records the new destination’s inode, size and modification time. At the end compare those attributes for the last placement at each surviving path. The optional published digest covers Parquet paths and bytes separately.
>
> Log calls, files and logical bytes. No Hub transfers take place. The local work, including hashing, contributes to the run’s time. When a caller asks for a file’s SHA256, reuse a cached result keyed by device, inode, size and modification time where possible. The hash log records work done on misses. It doesn’t time the other costs of this substitute.

### bench/full/report.py, generated headings and sentences

Preserve all field names and numbers. The following copy is for new reports. Leave the archived summaries with the runs that produced them.

| Output or location | Replacement text around the existing values |
|---|---|
| `CI_MODEL.what` | “Fixed comparison from the October 2026 bench 17.12 investigation. The three assumed stage times are 12,000, 5,700 and 7,980 seconds for four cores and a 103,488,697,311-byte dump.” |
| Dump line | “Input, with checksums where recorded. A missing value means the record supplies no value.” |
| Time to first processed chunk | “First sample with a split-manifest entry. First sample of a numbered part in each set.” |
| Peak RSS, every process at once | “Peak sampled sum of RSS in the monitored trees (shared pages may count more than once).” |
| Other work on the machine | “Estimated busy CPU beyond the measured stages, including the monitor and sampling error.” |
| Stage headings | “Peak sampled tree RSS (MB)”, “bound heuristic”. For finalise runs, “largest process (MiB)”. |
| Transfers | “Logical bytes handled by the stand-in. No Hub link timed.” For the scenarios use “at an assumed 7 MB/s” and “at an assumed 60 MB/s”. |
| The stand-in’s own cost | “Time spent computing file hashes in the stand-in.” |
| Linked files changed | “Last placements with changed inode, size or modification time among destinations still present.” |
| Streaming | “Input file growth, MB/s over ten sampling intervals. First split-manifest entry observed. Latest manifest counts sampled by download end.” |
| `compare` final sentence | “Stream minus local elapsed {extra} s. With {download} s spent on the download stage, 1 − difference / download = {fraction}. This can fall outside 0–100%. It doesn’t isolate time waiting for bytes.” |

### bench/dumpslice.py, opening and orjson_path

> Turn stored rows back into JSON lines for the split benchmark. Supply rows in file order. The bz2 and gz variants use the dump’s framing, escapes and number conventions. The orjson variant shares the rebuilt objects. It uses orjson’s spelling for comparison. Since bench 18, both put a snak’s datavalue before its datatype. An old estimate labelled 10 describes how to scale this timing. For the original input bytes use the corresponding revision.
>
> Split parity checks the reconstructed sample. For byte fidelity against an original line see `bench/test_dumpslice.py`. The input is a benchmark corpus. The float formatter assumes a literal string consisting of NUL, F, a numeric token and NUL never occurs in the data.

> `orjson_path(dst)` returns the sibling bz2 path for the split in orjson’s spelling, timed separately. The object order follows the current builder.
