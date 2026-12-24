# The split decoded the same references over and over

2026-12-24. Follows [the split's account](2026-12-22-split-account.md), which left the two parse/write workers as the split's limit. Local only: nothing here has run on CI, which is the authority.

## Result

**The reshape now copies what it has already decoded.** Over the split before it, 8 fresh paired rounds each:

| corpus | wall | CPU | peak RssAnon |
|---|---|---|---|
| 598 MB of the 20261214 dump's blocks (11 GB of JSON) | **0.850** [0.819, 0.882], 50.1 → 43.0 s | 0.872 [0.841, 0.903] | 1.001 [0.977, 1.025] |
| 33,220 large entities, 4 chunks | **0.869** [0.830, 0.910], 6.6 → 5.7 s | 0.930 [0.892, 0.969] | 0.974 [0.955, 0.994] |

Every run of a corpus wrote the same files, byte for byte (1,963 and 104). The workers, threads, pending window, chunks and manifests are as they were.

## Where the workers' time went

On the 598 MB corpus, before: 99 worker-seconds, of which the reshape (scan the lines, build the claims) 50, writing the claims 35, the term tables 11, the entities 3. Both workers were busy 99% of the steady window.

**Most of what the reshape decoded, it had just decoded.** In 700 lines from each of 6 chunks across the corpus:

- **References are 46% of the JSON's bytes, and 83% of them repeat one the same entity gave already.** The repeats are 39% of all the bytes. An entity's statements cite the same few sources, and the dump writes each one out in full every time.
- **Descriptions are 23% of the bytes, and 17% of all the bytes are descriptions an earlier line of those gave** (a scholarly article's, a category's, in every language).

## What changed

All in `reshape/src/`:

- **References** (`claims_arrow.rs`, `Refs`): each reference decoded is kept by its place in the line and its row. One whose whole text is the same has that row copied, column by column. What a decode adds depends on the text alone, and the whole text is compared, not its hash, so the rows are the same.
- **Descriptions** (`lib.rs`, `Cells`): the same for a chunk's descriptions cells, copied from the column being written.
- **Each row's set is guessed before it is built**, from its P31. Rows were built in the last row's set and moved if wrong, 15% of what was left of the reshape. The scan still decides the set.
- **Cheaper columns:** the nulls owed are counted in one place whatever the column, a field's key is looked for where it is expected, and an ASCII line is checked in one pass, not two.

The reshape's worker CPU goes from 48.1 to 30.8 s. The workers are still busy 99% of the time, so they are still the limit. The largest part of their time is now writing the claims (37 of 85 s).

## Checks

- `scripts/test_repeats.py` is new. It makes chunks of repeated references and near copies (the same hash over another body, a body cut short), and of repeated descriptions, and compares them with the paths that decode every one. Two builds broken on purpose fail it: one comparing only a reference's first 50 bytes, one keeping cells of a line taken back out. A build with overflow checks and debug assertions passes.
- `test_claims_from_line.py` (14,000 real lines, 20,000 mutated) and `test_reshape.py` pass. The mutated lines built, and those left to the text path, are as many as before.
- `test_claims_build.py`, `test_split_bz2_decoder.py` (killed and rerun, corrupted dumps), `test_split_follow.py`, `test_split_errors.py` and `test_split_census.py` pass.
- `test_split_claims.py` passes, its interrupted runs included, with its crash hook repaired here: it took `write_built`'s path for its last argument, and stopped in its first interrupted run on the split before this change too.
- The rest of `scripts/test_*.py` and `bench/test_*.py` pass, each run without a network in a checkout built from scratch. `test_partitioning.py` finds no input file and checks nothing.

## Tried and not kept

- **Room for a batch the size of the last one** (so its buffers aren't regrown): 3% off the scan, no wall, and more memory. On the 598 MB corpus, peak RssAnon was 1.036 [1.001, 1.072] over the split before in 4 rounds, and 1.067 against 1.026 without it in 3 more. On large entities, 1.033 [1.020, 1.046] over the version without it, 9 rounds.
- **Copying short strings 32 bytes at a time** (unsafe): no gain (0.624 against 0.626 of the scan before).
- **The term tables**: copying repeated cells' rows and faster string bounds take 8% off building and writing them, under 1% of the workers' time. Pages identical to an earlier one hold 6% of their zstd time.

## Not shown

- **CI.** Its runners have 2 cores of 2 threads and its slice is 4 chunks of large entities. The saving is CPU, which #245's third worker was not, but that it carries over is an expectation.
- **The split following a download, or beside the pipeline.** Both were left out. While the dump downloads, the download can be the limit.
- **The rest of the dump.** The corpus is 24 windows across it.

## To repeat

The corpus is the account's (`2026-12-22-split-account/corpus.json`, sha256 `153c1627…`). The large entities are its first 33,220 lines over 22,000 bytes. Build `reshape/` at both commits into a directory each, as `wikidata_reshape.abi3.so`, then:

```
python scripts/split_account/driver.py --src src --dump win.json.bz2 --out runs --rounds 4 ctl,ext=BEFORE cand,ext=AFTER
python scripts/split_account/account.py runs/runs.jsonl --control ctl
```

A 4-core container, one thread a core (Xeon at 2.1 GHz, shared host). `confirm.jsonl` is two such sets of 4 rounds. `room*.jsonl` are the runs that chose against the room: in `room-first*` the candidate `cand` has it, elsewhere `room` or `v3` has it, and `final` or `noroom` doesn't.
