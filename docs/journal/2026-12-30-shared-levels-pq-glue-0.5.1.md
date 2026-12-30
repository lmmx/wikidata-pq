# The published files' levels encoded once, on pq-glue 0.5.1

2026-12-30. Merged as #270, master `d22466fc`, from the benched head `f344ea45`.

`compact._write_file_parallel` passes `shared_levels` to pq-glue: the levels of each list and
struct are encoded once for all the leaf columns under it, and the pages of all-null columns
once too. Before pq-glue 0.5.1 (lmmx/pq-glue#24) the option did nothing with content-defined
chunking, which the published files use, so the minimum version is raised with it. The
published bytes are the same.

## On CI

[Six jobs](https://github.com/lmmx/wikidata-pq/actions/runs/52624042253), 3 rounds in both
orders, PR tier. Parity passed.

| | before | after | change |
|---|---|---|---|
| CPU, end to end | 42.2 s | 39.9 s | −5.5% ±4.0% |
| wall, end to end | 17.42 s | 16.54 s | within noise |
| finalise's peak memory, all processes | 3.92 GB | 3.20 GB | −18.4% ±3.1% |
| a release's stages summed, no transfers, modelled | 3h18m | 3h04m | −7.2% ±5.7% |
| finalise's peak memory at a release, modelled | 20.5 GB | 22.5 GB | **+9.6% ±1.4%** |
| one bucket sort at a release, modelled | 3.37 GB | 3.70 GB | **+9.8% ±1.5%** |
| `_read_bucket` | | | **+0.9% ±0.7%** |

The release wall with uploads is a full-tier figure and was not measured on the PR. No
shorter release is claimed.

## What these figures are, and are not

- **pq-glue 0.4.0 to 0.5.1 with the option, together.** The PR crosses 0.5.0 as well, and CI
  does not separate the two.
- **The option and its encoder alone** were measured locally before, with both arms on 0.5.0's
  code: wall 0.938 [0.930, 0.946], 6 rounds, on the group merger candidate
  (`2026-12-27-group-merger-candidate.md`). 0.4.0 to 0.5.0 alone was 0.967 over 2 pairs, too
  few for an interval.
- **Nothing here is #269's** (the Swarm 5C candidate), which is measured apart. #270 was made
  directly on master and holds none of its code.

## The memory

The PR's rule was that no figure gets worse beyond noise unless Louis accepts it by name. He
accepted the projected extra 2 GB, to be recorded and checked against the release machine.
`_read_bucket`'s +0.9% is recorded with it: the change does not touch that function.

**It fits.** The release machine has 125 GB (`docs/guide/performance.md`): the projection is
18% of it, against 16% before.

**The rise comes from the projection.** The bench measures a bucket sort at two sizes and
draws a line through them to a release's 1.17M rows. The smaller now takes less memory
(1.83 to 1.50 GB on CI) and the larger is unchanged, so the line is steeper. One bucket sort
at each size, and at a release's, was then measured locally: `_sort_bucket` in a fresh
process, 4 CPUs, 3 runs an arm, median peak RSS.

| rows | 0.4.0 | 0.5.1 with the option |
|---|---|---|
| 587,707 | 1.56 GB | 1.22 GB |
| 882,834 | 2.16 GB | 2.00 GB |
| 1,171,406 | 2.76 GB | 2.77 GB |

At a release's size there is no rise. Each size's files were byte-identical between the arms.
The runs are in `2026-12-30-shared-levels-pq-glue-0.5.1/bucket-sort-memory.jsonl`.

**What that does not cover:** 4 CPUs where the release machine has 20, the bench's claims
rather than a release's, and every row read directly, with none from spilled fragments.

**On a 16 GB laptop** the budget (`_bucket_memory`) starts about three sorts at once,
estimating 3.48 GB each. If the projected 3.70 GB were right, three would pass their estimate
by about 0.7 GB. The estimate was left as it is, as the measurement is under it.
