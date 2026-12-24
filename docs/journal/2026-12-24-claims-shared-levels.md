# The claims written with pq-glue's shared levels

2026-12-24. Local measurements: CI's bench is the authority. The raw records are in
[2026-12-24-claims-shared-levels/](2026-12-24-claims-shared-levels).

**The claims' row groups are written by pq-glue with the levels of each list and struct encoded once
for all the leaf columns under it, not once for each of the 93. The split takes 16 to 20% less time on
the local corpora at 4 CPUs.** Here it is one call: `claims_build.write_statements` writes each row group
with `pq_glue.write_parquet(..., shared_levels=True)`. The encoder is pq-glue's (0.4.0, its
docs/journal/2026-12-24-shared-levels.md).

## Paired runs on master

The order balanced, ratios with 95% intervals. Both arms are master at 1152c121 (#249 and #251 in) with
this change, and differ only in `shared_levels`. They import one pq-glue build on parquet 60.2.0 (the
encoder 0.4.0 released, built before the release) and polars-genson 1.6.0, so no change of arrow-rs is
in these figures:

| corpus, CPUs, rounds | wall | wall, s | CPU | peak RssAnon |
|---|---|---|---|---|
| 598 MB, 4, 6 | 0.798 [0.732, 0.871] | 43.5 to 34.7 | 0.822 [0.778, 0.868] | 0.940 [0.917, 0.963] |
| 598 MB, 2, 4 | 0.874 [0.762, 1.002] | 62.0 to 52.9 | 0.877 [0.765, 1.005] | 0.920 [0.893, 0.949] |
| large entities, 4, 8 | 0.842 [0.778, 0.911] | 4.6 to 3.8 | 0.853 [0.810, 0.899] | 0.950 [0.938, 0.961] |
| large entities, 2, 8 | 0.795 [0.756, 0.835] | 7.5 to 6.1 | 0.803 [0.767, 0.841] | 0.943 [0.870, 1.022] |

The 598 MB corpus at 2 CPUs had four rounds and shows no gain by itself: its interval includes 1.

## Paired runs with and without the copied repeats

The same day, before #251. A is this change alone and B the copied repeats (#249):

| corpus, CPUs, rounds | arm | wall | wall, s | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB, 4, 8 | A | 0.836 [0.802, 0.871] | 47.7 to 38.3 | 0.829 [0.800, 0.859] | 0.915 [0.892, 0.939] |
| 598 MB, 4, 8 | B | 0.844 [0.789, 0.901] | 47.7 to 40.1 | 0.865 [0.817, 0.917] | 0.974 [0.951, 0.997] |
| 598 MB, 4, 8 | A and B | 0.693 [0.651, 0.738] | 47.7 to 32.9 | 0.716 [0.675, 0.760] | 0.918 [0.897, 0.941] |
| 598 MB, 4, 8 | A and B, against B | 0.822 [0.775, 0.872] | 40.1 to 32.9 | 0.828 [0.786, 0.871] | 0.943 [0.931, 0.955] |
| large entities, 4, 8 | A | 0.860 [0.788, 0.939] | 7.1 to 6.0 | 0.857 [0.811, 0.905] | 0.933 [0.919, 0.946] |
| large entities, 4, 8 | B | 0.840 [0.772, 0.914] | 7.1 to 5.9 | 0.899 [0.856, 0.943] | 0.990 [0.967, 1.013] |
| large entities, 4, 8 | A and B | 0.685 [0.630, 0.744] | 7.1 to 4.9 | 0.726 [0.698, 0.755] | 0.925 [0.913, 0.938] |
| large entities, 4, 8 | A and B, against B | 0.816 [0.772, 0.862] | 5.9 to 4.9 | 0.808 [0.781, 0.835] | 0.935 [0.919, 0.951] |
| 598 MB, 2, 4 | A | 0.874 [0.827, 0.923] | 75.3 to 66.9 | 0.874 [0.831, 0.920] | 0.916 [0.896, 0.936] |
| 598 MB, 2, 4 | B | 0.888 [0.778, 1.013] | 75.3 to 67.6 | 0.886 [0.779, 1.008] | 0.998 [0.964, 1.032] |
| 598 MB, 2, 4 | A and B | 0.694 [0.633, 0.760] | 75.3 to 53.2 | 0.696 [0.636, 0.761] | 0.907 [0.895, 0.919] |
| 598 MB, 2, 4 | A and B, against B | 0.781 [0.744, 0.821] | 67.6 to 53.2 | 0.785 [0.748, 0.824] | 0.909 [0.885, 0.934] |
| large entities, 2, 8 | A | 0.853 [0.774, 0.941] | 7.5 to 6.4 | 0.850 [0.789, 0.916] | 0.930 [0.911, 0.949] |
| large entities, 2, 8 | B | 0.906 [0.856, 0.958] | 7.5 to 6.9 | 0.913 [0.857, 0.972] | 0.991 [0.970, 1.013] |
| large entities, 2, 8 | A and B | 0.713 [0.685, 0.742] | 7.5 to 5.4 | 0.718 [0.690, 0.746] | 0.930 [0.911, 0.949] |
| large entities, 2, 8 | A and B, against B | 0.787 [0.757, 0.819] | 6.9 to 5.4 | 0.786 [0.748, 0.826] | 0.938 [0.928, 0.949] |

- **Every file of every run is the same,** 1,963 of the 598 MB corpus and 104 of the large entities.
- The writer pools' CPU halves (base to A, 598 MB, 4 CPUs, medians: 40.5 to 19.1 s), and so does the parse
  workers' time in the claims' write (31.3 to 15.8 s, summed over the two).
- The corpora are pieces of a dump. No whole release has been timed.

An earlier set, every arm on parquet 60.0.0 and before B, gave this change 0.769 [0.710, 0.833] on 598 MB
at 4 CPUs, 0.829 [0.760, 0.903] on large entities at 4 and 0.802 [0.735, 0.875] at 2 (`60.0.0/`).

## What could go wrong

- **A new type of column among the claims** is written by arrow-rs as before, by itself: right, but slow.
  `scripts/test_claims_shared.py` fails if any of the claims' columns is one whose levels are not
  shared (`pq_glue.unshared_columns`).
- **Two arrow-rs versions.** polars-genson writes the other tables with the arrow-rs it was built with,
  and pq-glue the claims with its own. Both writers of the claims (shared and not) are pq-glue's, on one
  arrow-rs, and the test compares those.

## Checks

`test_claims_shared` (new: the edges' row groups and a chunk's, the same files with the option and
without), `test_claims_build`, `test_claims_from_line`, `test_claims_refs`,
`test_claims_schema`, `test_terms_from_line`, `test_reshape`, `test_repeats`, `test_split_lines`,
`test_split_census`, `test_split_claims` (interrupted, and run again), `test_split_errors`; and before #251
`test_claims_numeric` and `test_split_follow`. `test_claims_shared`, `test_claims_build`, `test_claims_refs`, `test_split_claims`,
`test_split_census` and `test_split_errors` were run with the 0.4.0 wheel from PyPI as well.

`test_split_follow` can wait for ever on a small slice (4 and 27 MB here), on master too. Its last download is
served four times faster and must fail its md5 check while the split reads it. If it has already failed
when the split first looks, there is no `.part` and the split waits for the next download, as it should.

## To reproduce

`pairs.sh` (and `with-b/`, `60.0.0/`) runs the arms with `scripts/split_account/driver.py`, each with its own `reshape` build, `src/`
and pq-glue (a wheel unpacked in a directory on `PYTHONPATH`); the paths are this container's. The base
arms' `src/` is this one with `shared_levels=False`. The 2-CPU sets ran under `taskset -c 0,1`.
