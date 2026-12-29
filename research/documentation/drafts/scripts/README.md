# Which script goes with which files?

For the current jobs and the tests under `test_*.py` see the
[scripts reference](../docs/reference/scripts.md).
Several older investigations start by opening a file called `claims`.
At different times a row in that file meant quite different things.

## A bar marked “en”

What did it count? In the 2025 [top 50](language_hist.png),
[plot_language_hist.py](plot_language_hist.py) counts **rows**
with a given `language` in a local `results/claims`. A statement
expanded into English and French can count in both bars.
The [writer then](https://github.com/lmmx/wikidata-pq/blob/b03f7286411723b1b045237759b3b1f891c112a8/src/wikidata/claims.py#L160-L202)
could filter label pairs before choosing a language.

[The other figure](language_hist_all.png) plots shares of all rows on a
log scale. The title records 460 categories in that input. The
[script](plot_language_hist_all.py) labels every tenth bar, counts a
null category if present, and formats percentages to two decimal places.
Several small positive ticks therefore all say `0.00%`. The input and
its coverage aren’t recorded with the figures. They can’t tell you
how many statements in a release have English labels.

By January 2026 the [matching experiment](blog/avoiding-cartesian-blog/README.md)
expected the labels *inside* a nested `claims` column.
`debug_claims*.py`, `check_transforms.py` and `test_partitioning.py`
assume inputs like `results/claims/chunk_0-00400-of-00546.parquet`.
`check_transforms.py` and `test_partitioning.py` skip files that aren't there. In `debug_claims4.py` even
a quantity with no unit labels can behave two ways. An empty list has
length zero, so it takes the branch for no labels. A null list's length
is null. Neither that test nor its negation selects the row.
The [later fix](https://github.com/lmmx/wikidata-pq/blob/6b990151957e9728e51f869314ca9bf5c23cd69d/src/wikidata/partitioning/claims.py#L92-L107)
filled a null length with zero.

In the dump layout, `claims/all` has one row per statement.
The property, value and unit can each have labels in different sets
of languages. Start with [the join you need](../docs/reference/claims-labels.md).
A count by language in `claims_labels` counts lookup rows. The same P31
label can serve many statements.

## Which classes were missing?

`p31_survey.py` investigated the coverage of the earlier source. It needs
`--data` with `chunk_*.parquet` containing `id` and a JSON `claims` string,
plus `--missing` with the ids absent from the other copy. A split that
already built the statements can omit that JSON. Use a different `--out`
for a different sample. An existing output bypasses both input reads.
Class names can involve Wikidata API requests. The label cache sits
beside the output.

The survey uses the largest Q number in the chunks that is absent
from the missing list as a proxy for where the old ids end. It compares the number after the
first letter with that cutoff. It doesn't look up a creation date.

The [regular expression](p31_survey.py) looks for a particular spelling
and key order of a P31 value in a mainsnak. A deprecated statement
can match. The class table counts each match, including repeats.
For example, suppose one missing item has 100 matches for a class
and one present item has one match. The reported fraction is 100/101,
even though just one of two items is missing. That clears both
default tests (at least 99% and at least 100 **missing** matches).
With 99 matches and one, the fraction is still high enough and the
count isn't. The coverage calculation then tests each old missing
row for **any** selected class. For current routing see
[Scholarly works](../docs/reference/dump.md#scholarly-works).

## What is being timed?

* `eta.py` uses [the 7,449-file listing](source_size/README.md).
  It estimates the time between the first chunk 0 audit file and
  the latest audit file for the highest chunk number. If the files
  are numbered 0 and 2 it includes the size of chunk 1 as work done.
  Sizes and rates marked GB use GiB. For a dump see
  [monitoring](../docs/guide/monitoring.md).
* `profile_chunk.py` copies a local `chunk_N.parquet` from the older
  source mirror, default 188. It supplies temporary input, output
  and state directories to `process`. Other paths such as quarantine
  can still come from the configuration. Use a separate working
  directory. The earlier [profile under debugging](debugging/profile_chunk.py)
  calls the downloader for chunk 3 and treats the result of a map write
  as a frame. That function now returns `None`. `debug_descs.py` expects
  a frame too and `debug_aliases.py` passes an obsolete `lor` argument.
  The two target fixed files under `/tmp`.
* `debugging/bisect_lookup.py` rebuilds a chunk 2 lookup in a specific
  way and writes `lookup_chunk_2.parquet`. It calls `normalise_json`
  on subsets without the processor’s `ndjson=True`. If two rows cause
  a problem only together, a split between them can leave the list
  of failing individual rows empty.
* `refs_bench.py` tries four readers in separate processes. The time
  includes the method’s distinct operation and excludes the final
  sort for comparison. The [October observation](../docs/journal/2026-10-05-sort-speed.md)
  used one 529 MB file. The four methods help explain why the fallback
  reader selects nine Parquet leaves when all three kinds of snak
  have property, value id and unit. The release can also collect
  refs from [sidecars](../docs/reference/claims-labels.md).
* The [older debugging archive](../misc/README.md) includes the RSS
  plots, the row reduction experiments and the genson comparisons.
