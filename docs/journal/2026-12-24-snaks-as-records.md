# The split built each snak through thirty columns to fill eight

2026-12-24. Follows [the repeated references](2026-12-24-split-repeats.md) and is measured over it and one change not yet merged: the claims encoder writing its columns' shared levels once. Local only: nothing here had run on CI, which is the authority, when this was written.

## Result

**The scan now keeps each snak as a small record, and writes the claims' columns from the records a column at a time.** Over the split with both changes above, paired rounds in fresh processes, the same Arrow and pq-glue in both arms:

| corpus | CPUs | rounds | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB of the 20261214 dump's blocks | 2 | 10 | **0.895** [0.869, 0.923] | 0.895 [0.869, 0.921] | 0.945 [0.933, 0.957] |
| | 4 | 4 | **0.864** [0.817, 0.913] | 0.882 [0.859, 0.905] | 0.987 [0.968, 1.006] |
| 33,220 large entities, 4 chunks | 2 | 8 | **0.887** [0.849, 0.928] | 0.898 [0.858, 0.940] | 0.912 [0.901, 0.923] |
| | 4 | 8 | **0.826** [0.791, 0.863] | 0.895 [0.874, 0.917] | 0.923 [0.915, 0.932] |

Every run of a corpus wrote the same files, byte for byte. Each estimate is a cut of 10% or more. The 95% intervals at 2 CPUs reach cuts of 7 to 8%, so 10% there is the estimate, not a floor. The 598 MB corpus at 2 CPUs was first run for 5 rounds (0.905 [0.844, 0.970]); 5 more were added because that was too wide to read (0.886 [0.860, 0.913] alone), and the row is all 10. The 2 CPUs are two of the machine's four, by `taskset`.

## Why the first CI bench showed nothing

Bench 17.23.0 on this change: every end-to-end figure within noise, the misfit chunk's CPU +5.4% ± 3.8% and the split with a new field built +5.1% ± 1.1%.

**Its slice put a snak's `datatype` before its `datavalue`, an order the dumps never use**, so no snak was in a layout and every one took the fallback. Scan CPU over master (1152c12), 7,500 entities, medians of 25 rounds, local:

| lines | master | this | ratio |
|---|---|---|---|
| in the bench's order | 470 ms | 514 ms | 1.090 |
| in the dump's order | 501 ms | 311 ms | **0.642** |

So the fallback costs 9% more than decoding directly. A release would pay that only if the dumps' layout changed. Bench 18.0.0 writes the dump's order, and its lines are the dump's own, byte for byte (7,500 of 7,500; 11 before).

## Where the time went

With both earlier changes the reshape was still the workers' largest cost: 34 of 67.6 s of a worker's wall on the 598 MB corpus. Decoding the snaks was 22% of it, new references 12%.

A snak has some 30 columns and its value fills about 8. Each snak was walked through the schema's plan: every column met, tested, and grown or owed a null, for every snak. Its text was read token by token, though the dump writes nearly all snaks in one of a few fixed layouts.

## What changed

All in `reshape/src/`:

- **Snaks as records** (`snaks.rs`, new). The scan matches a snak against five layouts (an item, a string, a time, a quantity without bounds, a text in a language) with whole-text comparisons, and keeps where its values are. A row is a 4-byte index of a record.
- **Columns written in bulk.** Once 2,048 rows are kept, and the entity is whole, each column is written in one loop at its exact size. A column no kept snak fills costs nothing a snak.
- **Anything else is decoded as before**, into columns of its own that the bulk write merges. A layout is only a faster reading of text the decoder reads the same way. The kept layouts are used only if the schema's plan has their fields with the expected types, so a release whose schema has grown still works.
- **Statements and references** (`claims_arrow.rs`) are read in the dump's field order, falling back to the loop by name.
- **A row guessed into the wrong set** is taken back and built again, not split off and appended.

Finding repeated references is as it was. A repeat's snaks are now indices, not copied cells. Fitting each chunk's saving to its counts of snaks attributes all of it to snaks decoded once and none to repeats. The fit is rough (11 chunks, R² 0.7), so this says only that repeats are not the main part.

## On its own

The runs above are over the claims' shared levels, which master does not have yet. On master (04ee65e) alone, against it, paired, 95% intervals:

| corpus | CPUs | rounds | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB | 4 | 5 | 0.934 [0.831, 1.049] | 0.951 [0.846, 1.070] | 1.006 [0.982, 1.031] |
| 598 MB | 2 | 4 | 0.960 [0.797, 1.157] | 0.959 [0.800, 1.150] | 0.992 [0.958, 1.027] |
| large entities | 4 | 6 | 0.919 [0.837, 1.008] | 0.921 [0.852, 0.995] | 0.950 [0.934, 0.967] |
| large entities | 2 | 6 | **0.910** [0.834, 0.993] | 0.910 [0.831, 0.996] | 0.908 [0.886, 0.931] |

Only the last wall interval excludes no change. The host was noisy, so the others do not rule a gain out. The files were the same in every run.

## With the other changes in progress

Measured since with three other changes to the split ([lines cut and term tables built in the scan](2026-12-24-split-lines-and-terms.md), and two not merged yet: the shared levels, and a batch's references held once), this one's part of the four is:

| corpus | CPUs | rounds | wall | peak RssAnon |
|---|---|---|---|---|
| 598 MB | 2 | 5 | 0.908 [0.826, 0.999] | 0.882 [0.822, 0.946] |
| | 4 | 5 | 0.903 [0.820, 0.993] | 0.943 [0.932, 0.954] |
| large entities | 2 | 10 | 0.894 [0.844, 0.947] | 0.928 [0.896, 0.961] |
| | 4 | 10 | 0.889 [0.841, 0.939] | 0.891 [0.866, 0.917] |

On the 598 MB corpus the intervals only just exclude no change.

## Checks

- `scripts/test_snaks.py` is new: snaks at the layouts' edges (fields reordered, missing or added, escapes, strings and numbers at and past what a record holds, more datatypes than are numbered) against the text path, alone and in mixed chunks. 300 chunks pass. Three builds broken on purpose fail it: one string a byte too long for its record, decoded snaks dropped from a column, and a taken-back row left behind. A build with overflow checks and debug assertions passes 100 chunks.
- The arrays of 10 chunks of the 598 MB corpus equal those of the split before.
- Pass, with the debug-assertions build: `test_repeats.py`, `test_claims_from_line.py` (3,000 real lines, 20,000 mutated), `test_reshape.py`, `test_claims_build.py`, `test_claims_shared.py`, `test_claims_numeric.py`, `test_claims_schema.py`.
- Pass, with the measured build: `test_split_claims.py`, `test_split_errors.py`, `test_split_follow.py`, `test_split_bz2_decoder.py`, `test_claims_refs.py`, and `test_schema_evolution.py` (new fields found partway through a release, taken up, halted on or refused, with runs killed at each step).
- `test_split_census.py`: its synthetic part passes. Its end-to-end part needs the bench's own chunk files, which come from the Hub, so it was not run; the kill-and-restart it covers is also in `test_split_bz2_decoder.py`.

## Tried and not kept

- **String columns given room in advance**, then written without checks: no gain (the scan at 0.629 of before, against 0.616 without).
- **512 or 1,024 rows a write**: no clear gain over 2,048.
- **A term's usual layout read in place** (labels, aliases): about 2% off the scan. Left out, as the term tables are being reworked separately.

## Not shown

- **CI**, whose slice is 4 chunks of large entities.
- **A whole release.** These are local figures for the split alone. The corpus is 24 windows across the dump.

## To repeat

The corpus is the account's (`2026-12-22-split-account/corpus.json`, sha256 `153c1627…`). The large entities are its first 33,220 lines over 22,000 bytes. Build `reshape/` at this branch's base and head into a directory each, as `wikidata_reshape.abi3.so`, then:

```
python scripts/split_account/driver.py --src src --dump win.json.bz2 --out runs --rounds 4 base,ext=BEFORE s9,ext=AFTER
python docs/journal/2026-12-24-snaks-as-records/pair.py base s9 runs/runs.jsonl
```

under `taskset -c 0,1` for 2 CPUs. The raw runs are beside this file.
