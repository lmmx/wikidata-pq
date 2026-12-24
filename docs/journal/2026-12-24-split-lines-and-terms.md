# The split made each line a Python object, and each term JSON text twice

2026-12-24. Follows [the split's repeats](2026-12-24-split-repeats.md) and the claims' shared levels (a change to the claims' encoder, not merged yet), and is measured on top of both. Local only: nothing here has run on CI, which is the authority.

## Result

Paired runs over the split with both of those, 95% intervals:

| corpus | CPUs | rounds | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB of the 20261214 dump's blocks (11 GB of JSON) | 4 | 5 | **0.853** [0.814, 0.895], 32.5 → 28.0 s | 0.881 [0.847, 0.916] | 0.988 [0.961, 1.017] |
| the same | 2 | 9 | **0.901** [0.869, 0.935], 51.0 → 46.3 s | 0.906 [0.874, 0.940] | 0.961 [0.942, 0.980] |
| 33,220 large entities, 4 chunks | 4 | 12 | **0.922** [0.858, 0.990], 4.1 → 3.7 s | 0.931 [0.896, 0.967] | 0.992 [0.987, 0.998] |
| the same | 2 | 10 | **0.925** [0.891, 0.960], 5.8 → 5.4 s | 0.933 [0.891, 0.977] | 0.892 [0.870, 0.914] |

Every run of a corpus wrote the same files, byte for byte (1,963 and 104). The workers, threads, pending window, chunks and manifests are as they were.

The aim was at least 10% off the wall at both CPU counts. The 598 MB corpus passes it on 4 CPUs and is at it on 2, with an interval from 7% to 13%. Large entities are short of it, at 8%: their time is in the claims, which this leaves alone.

The 2-CPU runs on the 598 MB corpus were 4 rounds, then 5 more because the first 4 were noisy (0.908 [0.812, 1.016]). All 9 are in the table.

### On its own

The runs above are on top of the claims' shared levels, which master does not have yet. On master (04ee65e) alone, against it, paired, 95% intervals:

| corpus | CPUs | rounds | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB | 4 | 5 | 0.966 [0.879, 1.061] | 0.976 [0.892, 1.069] | 1.011 [0.976, 1.046] |
| 598 MB | 2 | 4 | 1.003 [0.901, 1.116] | 1.005 [0.900, 1.122] | 0.967 [0.922, 1.014] |
| large entities | 4 | 6 | 1.044 [0.945, 1.153] | 1.006 [0.945, 1.071] | 1.011 [0.975, 1.049] |
| large entities | 2 | 6 | **0.953** [0.914, 0.994] | 0.948 [0.912, 0.986] | 0.891 [0.830, 0.956] |

Only the last row shows a gain. The host was noisy: by the last runs master itself took about a fifth more CPU for the same work than in the afternoon, so the other rows neither show a gain nor rule one out. The files were the same in every run. Without the shared levels more of a chunk's time goes on writing its claims than on anything else (43% on the 598 MB corpus at 4 CPUs), which this does not touch.

## Where the time went

Before, on the 598 MB corpus and 4 CPUs: 86 CPU-seconds, of which the workers 43, the encoders' pools 18, the decoder 17 and the main thread 7.

- **The main thread only cut lines.** Each was copied into a reader's buffer, out of it as a bytes object, and again without its comma. The reshape then read it cold to check that it was ASCII.
- **Terms were decoded twice.** Labels, descriptions, aliases and sitelinks were read from the line and written out as JSON text. The table builder parsed that text, gathered it by language or site, and laid it out.

## What changed

- **Lines are cut in the decoder's own blocks** (`reshape/src/lines.rs`, `Bz2Decoder.lines`). A chunk holds the blocks and the places of its lines in them, and only a line that runs over a block's end is copied. The pass that finds line ends also finds the lines that are plain ASCII. The blocks go back to the decoder once the chunk is reshaped, before it is written.
- **The scan builds the term tables** (`reshape/src/scan.rs`). A term goes from the line to the end of its language's or site's column, already as Parquet's PLAIN values, which the writer compresses. No JSON is written between.
- **Anything the scan does not expect gives the chunk up** to the text path, as an unexpected claim does. That path fills the same columns, so there is one writer. No chunk of either corpus is given up.

The main thread's CPU goes from 7.3 to 2.4 s, and the workers' from 45.6 to 39.5. Writing the terms takes 0.56 of the wall it did. The decoder's threads use 13% more on the 598 MB corpus and 33% more on large entities: a block they fill is now one a chunk held for a while, no longer warm in the cache.

## Checks

- `scripts/test_split_lines.py` is new: 3,000 texts cut against a readline loop, with blocks that end anywhere, and a stream corrupted partway.
- `scripts/test_terms_from_line.py` is new: every file of a chunk, the scan's way and the text's, on dump lines and on 1,500 chunks with a term, link or key changed (870 built in the scan, 630 given up).
- Four builds broken on purpose fail them: descriptions matched on their first 64 bytes, a line's earlier part not checked for ASCII, empty cells counted for the wrong set, a repeated sitelink key accepted.
- **The second test found a bug in this change that both corpora had missed.** An entity with no descriptions object threw away the descriptions kept for repeats. A later repeat then read others' rows, or stopped the split. The timed runs above are all of the fixed build.
- `test_schema_evolution.py`, `test_overlap_restart.py`, `test_split_bz2_decoder.py` (killed and rerun, corrupted dumps), `test_split_follow.py`, `test_split_errors.py`, `test_split_claims.py`, `test_split_census.py`, `test_repeats.py`, `test_reshape.py`, `test_fused_terms.py`, `test_fused_close.py` and the `test_claims_*.py` pass. `test_split_census.py` names an entity that the test slice lacks, so it ran in a copy naming one that it has.

`test_schema_evolution.py` installs its kill hooks before the script chooses its `src/`, so it hooks the installed checkout's modules. Run it from an environment whose `wikidata` is the checkout under test.

## Tried and not kept

- **Lines copied into a buffer of the chunk's own**, for the blocks to go back at once: 0.957 [0.860, 1.064] of the wall on large entities, against 0.926 [0.861, 0.996] without the copy, in 6 rounds of both.

## Not shown

- **CI**, whose slice is 4 chunks of large entities, where the saving is smallest.
- **The split beside the pipeline, or limited by its download**, was checked for its files, not timed.
- **`lbzip2`**: its lines are still cut in Python, so only the terms' part of the saving applies.

## To repeat

The corpora are [the split's repeats'](2026-12-24-split-repeats.md#to-repeat). Build `reshape/` at both commits into a directory each, as `wikidata_reshape.abi3.so`. `ctl` needs its own `src/`, as the two builds' calls differ:

```
python scripts/split_account/driver.py --src src --dump win.json.bz2 --out runs --rounds 5 ctl,ext=BEFORE,src=BEFORE_SRC cand,ext=AFTER
```

For 2 CPUs, run it under `taskset -c 0,1`. The runs are beside this page: arm `base` is before and `terms` is after. A 4-core container on a shared host.
