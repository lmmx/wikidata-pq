# The split wrote every reference out in full, then read it back twice

2026-12-24. Follows [the split's repeats](2026-12-24-split-repeats.md) and [the claims' shared levels](2026-12-24-claims-shared-levels.md), and is measured on top of both. Local only: nothing here has run on CI, which is the authority.

## Result

**A batch now holds each reference once, and its statements hold the reference's number.** Fresh paired runs, over the split with both of those:

| corpus | CPUs | rounds | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB of the 20261214 dump's blocks (11 GB of JSON) | 2 | 6 | **0.917** [0.894, 0.940], 64.5 → 58.7 s | 0.918 [0.894, 0.942] | 0.775 [0.757, 0.792] |
| the same | 4 | 8 | **0.899** [0.866, 0.934], 38.6 → 35.0 s | 0.908 [0.878, 0.940] | 0.807 [0.799, 0.816] |
| 33,220 large entities, 4 chunks | 2 | 6 | **0.854** [0.808, 0.902], 7.6 → 6.6 s | 0.868 [0.819, 0.919] | 0.750 [0.743, 0.756] |
| the same | 4 | 8 | **0.797** [0.765, 0.830], 5.4 → 4.4 s | 0.850 [0.825, 0.876] | 0.755 [0.748, 0.762] |

Every run of a corpus wrote the same files, byte for byte (1,963 and 104). The workers, threads, pending window, chunks and manifests are as they were.

The aim was at least 10% off the wall at both CPU counts. Large entities reach it at both. The 598 MB corpus is at 10% on 4 CPUs, with an interval that runs from 7% to 13%, and short of it on 2, at 8%.

## What it costs to repeat a reference

The scan already found a reference its entity had given before, and copied its rows rather than decode it. The copy was still written out in full in some 40 columns. That was 8% of the split's CPU, besides the page faults for the memory. The refs sidecar then hashed every copy, and so did the claims' Parquet encoder.

Most references that an entity gives for the first time are not new to the batch either. In three chunks sampled across the corpus, 75%, 89% and 22% of them had been given by an earlier entity of the same batch: imports cite one database by one date.

## What changed

- **The scan** (`reshape/src/claims_arrow.rs`): `Refs` covers a batch, not an entity, with 16,384 slots for 512. The references' column is their numbers beside one copy of each (`Body::Keyed`). The whole text is still compared. The code that copied rows is gone.
- **A row whose set was guessed wrong** is taken back out, and built again in the other set. It was cut off and appended before, which would have to renumber its references.
- **Up to the writer** the claims carry an Arrow dictionary of structs (`claims_build._keyed`). The coordinates' canonical form is applied to each reference once (`claims_numeric`), and the sidecar reads each once (`claims_refs`).
- **pq-glue** writes a dictionary of structs as its values: it looks each distinct value up once, then makes the levels and indices of every row from its number. This needs a pq-glue that has it: 0.3.0 does not.

On the 598 MB corpus at 4 CPUs, the workers' scan goes from 35.5 to 26.5 CPU-s. Writing the claims stays as it was in wall (20.1 and 20.4 s): the encoder uses 7% less CPU by itself, which the whole split does not show.

## How it relates to the two before it

It is not independent of them. It takes the place of the copy that `split-repeats` makes, and extends its finder to the whole batch. It uses the encoder that shares levels, and does nothing to how levels are shared. The figures above are what it adds with both already in.

## Checks

- `test_repeats.py` now shares references between a chunk's entities, and puts an entity's P31 after references too, so that the set is guessed wrong. Three builds broken on purpose fail it: one comparing only a reference's first 60 bytes, one keeping a batch's references into the next, one keeping those of a row taken back out.
- These pass: `test_claims_from_line.py`, `test_reshape.py`, `test_claims_build.py`, `test_claims_numeric.py`, `test_claims_refs.py`, `test_claims_schema.py`, `test_claims_shared.py`, `test_split_claims.py` (its interrupted runs included), `test_split_errors.py`, `test_split_census.py` (its synthetic dump), `test_overlap_restart.py`, and `test_schema_evolution.py`'s `evolved` and `native` (new fields in references and statements).
- `test_split_follow.py` gives the same chunks in its first five cases. It then hangs in the last, a download failing its md5, and does so with the split before this change too.

## Not kept, and not tried

- **Numbering references within an entity only**, the first version: 0.91 of the wall on the 598 MB corpus at 4 CPUs in its one round, where the batch-wide one was 0.88 in one, with the same peak memory. One round each does not tell them apart; the batch-wide one was kept for the references it finds.
- **Strings by number**, each distinct string of the claims hashed once: sized at about 7% of CPU, and dropped before it was written for this.
- **Definition levels made eight entries at a time** in the encoder: no faster.
- **Sharing levels between columns with the same nulls** would take most of what is left of the encoder's levels (about 15% of its CPU). It belongs with the shared levels, so it was left.

## Not shown

- **CI.** Its slice is 4 chunks of large entities, on 2 cores of 2 threads.
- **A whole release.** The corpus is 24 windows across the dump. A dump's parts that cite less, or repeat less within a batch, gain less.
- **`test_split_bz2_decoder.py`**, which needs lbzip2, and `test_schema_evolution.py`'s other scenarios.
- **The machine's noise.** The host is shared, and slower in these runs than earlier in the day. The pairs are what to read, not the seconds.

## To repeat

The corpora are those of [the split's repeats](2026-12-24-split-repeats.md). Build `reshape/` and pq-glue at both commits, with one Arrow version for both, and run the pairs as it says, with `taskset -c 0,1` for 2 CPUs. `2026-12-24-split-references-by-number/` holds a line a run: `f2` and `f4` are the CPUs, `full` and `big` the corpora. A 4-core container, one thread a core (Xeon at 2.1 GHz, shared host).
