# Pages marked null that hold values: parquet-rs before 60.2.0

2026-12-24. Kept apart from the claims encoder and the split's speed. The pipeline ran locally. The published files were read from the Hub once, anonymously and read-only, with Louis's authorisation for this check alone.

## Result

- **The fault is real and can hide rows.** parquet-rs before 60.2.0 marks a data page null when its nulls are as many as its *rows*. Under a list a page has more entries than rows, so it can hold values and be marked null.
- **The published files do not have it.** All 5,577 Parquet files of the 14 datasets were checked: 9.9 million pages, none wrongly marked. pyarrow 25.0.1 wrote every one, and it counts correctly.
- **The next release would have been expected to have it** if built with pq-glue 0.3.0: roughly 2 to 20 places in its claims files (estimated below).
- **This repository now requires the fix:** pq-glue 0.3.1 and polars-genson 1.6.1, both on arrow-rs 60.2.0.
- **60.2.0 fixes it,** with the same values, and the same bytes in all but 1 of 19,362 column chunks. The two releases are lmmx/pq-glue#21 and lmmx/polars-genson#325.
- **Few readers are caught.** Of the six tried, only parquet-java's own record filter lost rows.

## The fault

`update_column_offset_index` in `parquet/src/column/writer/mod.rs`:

| version | a page is null if |
|---|---|
| 60.0.0, 60.1.0, and every earlier one looked at (55.0.0, 57.3.3, 58.4.2, 59.3.3) | `num_buffered_rows == num_page_nulls` |
| 60.2.0 | `num_buffered_values == num_page_nulls` |

`num_page_nulls` counts entries, not rows. Without a list above the column the two are equal, so flat columns are safe. So is a plain list with no null items, as a row then has at most one null, and none if it has a value. It takes null items or fields inside a list. Among the published tables only the claims have those, under `references` and `qualifiers`; the links' `badges` is a plain list.

The same line has a harmless opposite: a page of nulls alone with more nulls than rows is not seen as null, has no min and max, and so costs the whole chunk its column index. That only loses pruning.

The smallest case is a file of the rows `[null, 7]`. pq-glue 0.3.0 marks its one page null.

## Who loses rows

A file of 400,000 rows `[null, i]`, every page of its lists wrongly marked, asked for the row holding 250,000:

| reader | filter | rows found (1 is right) |
|---|---|---|
| **parquet-java 1.17.0** | `contains(eq(...))`, page index used (its default) | **0** |
| parquet-java 1.17.0 | the same, page index off | 1 |
| Spark 4.3.0 | `array_contains`, `exists` | 1 |
| DuckDB 2.0.1 | `list_contains`, `unnest` | 1 |
| DataFusion 56.0.0 | `array_has`, `unnest`, pushdown and page index on | 1 |
| Polars 2.2.0 | `list.contains` | 1 |
| pyarrow 27.0.0 | full read, and a filter on `id` | 1 |

Reading the lists whole, or filtering on a flat column such as `id`, is right everywhere: the values are in the file. Spark plans no list filter into the scan, so it never consults those pages. Trino, Impala and Hive were not tried.

## Which files

| files | written by | can have it |
|---|---|---|
| release 20260928, as published (finalised by 2026-10-06) | pyarrow (`compact._write_file` at the time) | no (checked below) |
| published claims from #45 (`5c7dc7c`, 2026-10-24) on | pq-glue | **yes** |
| claims parts and group files from #39 (`c4a090f`, 2026-10-24) on | polars-genson, glued by pq-glue | **yes** (read by the pipeline alone, which does not prune by page) |
| the other tables, any date | any | no: no lists, but for the links' `badges`, which has no null items |

`pq_glue.concat` copies the page indexes it is given, so gluing neither makes the fault nor mends it. A new pq-glue does not repair an old file.

## The published files, checked

`hub_pages.py` ran the check on each dataset's `main`, which is release 20260928, by range reads of footers and page indexes. No token was used, nothing was written, and no page of data was read, as there was no hit to confirm.

| | files | pages | under lists | marked null | wrong |
|---|--:|--:|--:|--:|--:|
| `wikidata-claims` | 86 | 3,852,089 | 2,517,968 | 770,529 | 0 |
| `wikidata-scholar-claims` | 102 | 5,104,476 | 3,413,845 | 1,848,330 | 0 |
| the other 12 tables | 5,389 | 988,911 | 6,123 | 7,211 | 0 |
| **all 14** | **5,577** | **9,945,476** | **5,937,936** | **2,626,070** | **0** |

No file failed to be read, and no page was left undecided. The claims at the older tag 20260507 are clean too (34 files, 2,949,764 pages). The autoencoder's features dataset has no page index on its list columns, so it cannot have the fault. At the older tag only the claims were read, as only they have null items in lists.

The figures of each dataset are in `published.txt`.

## The pipeline's own files

`bench/full` ran the whole pipeline offline on 598 MB of the 20261214 dump (`corpus.json`), and `check_page_index.py --levels` checked every file, decoding each marked page's levels to confirm its count.

| | parquet-rs 60.0.0 (today's) | 60.2.0 |
|---|---|---|
| final files: wrong pages | 0 of 1,298 marked, in 3,023 files | 0 of 4,281 marked, in 3,023 files |
| final files: list chunks with no column index | 2,066 of 6,483 | 0 of 6,483 |
| scholarly claims group file: wrong pages | **9** (row group 62, 17 rows) | 0 |

The earlier check of 1,209 chunks found none because it covered only the split's claims.

### How likely in a release

This sample's final files came out clean by luck. In one, a page is a single null away from the fault (44,429 nulls, 44,430 rows).

Two estimates, both scaled from the sample by bytes (174 times) and both rough:

- **By row group:** the starting rows at which a row group of the file's size has a list column with as many nulls as rows are 0.019% of all in the main set and 0.010% in the scholarly one, counted exactly from the data (`windows.py`). Over a release's 15,000 or so row groups that is about 2. It assumes one page to a column.
- **By page:** 23 distinct pages have nulls within 100 of their rows. Spread evenly that is 0.11 exact matches in the sample (`density.py`), about 20 in a release.

**Confirmed on real rows:** five of those row groups were written by `compact._write_file_parallel` with the published settings. Three came out wrong, with 3 to 6 columns each. In one, parquet-java asked for the statements with a qualifier of `Q42332` finds **0 of 1,405**. These row groups were chosen to hit; they show the fault survives the real settings, not how often it does.

## The 60.2.0 upgrade

| | result on 60.2.0 |
|---|---|
| the five row groups above | none wrong, and 15 to 25 column indexes each that 60.0.0 left out |
| parquet-java on them, and on the 400,000 rows | every row found |
| random nested tables (`test_page_index.py`) | none of 135 candidate pages wrong; 60.0.0 marks all 135 |
| pq-glue | 32 Rust and 75 Python tests pass, those for this fault included; they fail on 60.0.0 |
| polars-genson | genson-core's Rust tests and 627 Python tests pass; the Python test for this fault fails on 1.6.0 |
| the whole pipeline, final files | same rows, schemas, row groups and statistics; 19,361 of 19,362 column chunks the same bytes; 0.02% larger, for the page indexes it adds |

The one chunk that differs is the Italian descriptions' `value`: 60.2.0 ends its dictionary at a slightly different place, 30 bytes smaller, the same values. It repeats, so it is the version and not chance. A byte-for-byte comparison across the two versions, such as the claims encoder's, should allow for it.

The upgrade:

1. **pq-glue 0.3.1:** the arrow and parquet floors at 60.2.0. It writes the published files.
2. **polars-genson 1.6.1:** the same. It writes the claims parts.
3. **wikidata-pq:** both floors raised. `reshape` has no arrow-rs of its own.

A floor matters, not only a new lock file: 60.0.0 satisfied the requirement before.

The wheels as published were checked from PyPI. With 0.3.0 `test_page_index.py` finds all 135 candidate pages wrongly marked, with 0.3.1 none; polars-genson 1.6.0 marks a small list column wrongly, 1.6.1 does not.

## Checking files

    python scripts/check_page_index.py FILE_OR_DIR... [--levels] [--json]

It reads footers and page indexes, and says which pages are wrong (exit 1), or could not be told or read (exit 2). It counts a marked page's values from its definition level histogram, or by decoding its levels. It never uses a null count: pyarrow's leaves out null and empty lists, so entries less nulls would raise false alarms on its files.

`scripts/test_page_index.py` runs against whichever pq-glue is installed, and asks for no wrong pages once that is on 60.2.0.

## Not established

- Readers not in the table.
- Any change in speed. The pull request that raises the floors has CI's bench of it.

The scripts and raw output are beside this page, in `2026-12-24-page-index-null-pages/`. The two patches there are the first drafts of the upgrade, superseded by lmmx/pq-glue#21 and lmmx/polars-genson#325. The scripts name this session's scratch paths (`/tmp/w`), so change those to run them elsewhere.
