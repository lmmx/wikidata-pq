# Sort by id

The English labels of Q2 and Q10 arrived in one order in the dump. The next group’s ids can cover the same range. If we sorted each file separately, a lookup of Q2 might still have to open every file. So we order the whole folder, then write the parts.

## Order

Use string order of `id`, or `ref` for claims_labels. For three statements, with a and c belonging to Q2, the same permutation applies to every column.

```text
 Q2   a   ───╲   ╱───   Q10  b
              ╳
 Q10  b   ───╱   ╲───   Q2   a
 Q2   c   ───────────   Q2   c
```

Q10 precedes Q2 because “1” precedes “2”. Equal ids keep their input order. Reversing a and c would still leave the ids sorted. This is why we check stability as well. Parquet statistics and the row groups’ `sorting_columns` describe that string order. A reader can rule out ranges, but matching a range doesn’t prove the id occurs. Sorting by itself doesn’t say where the file cuts fall.

## Stages

After [compaction](compact.md), `state/sort.jsonl` records

| Stage | Evidence |
|---|---|
| sourced | check local keys and filenames against the compact manifest, sizes and SHA-256 for files to sort |
| written | checked outputs listed under `compact/sort/out/{table}` |
| committed | add parts and remove old recognised files, keeping a key’s changes in one commit |
| verified | recognised remote keys, files and hashes match |
| done | update card metadata and local copy |

`FILE_RE` recognises one folder and a chunks or part filename. A stray README isn’t part of this check. The committer checks each addition’s upload digest against the manifest before sending the batch. The 250-addition and 2,000-operation thresholds split **between** keys.

## Planning a key

The first question is whether we can hold the decoded rows at once. Compressed size can change without a single row changing. `footer_size` counts values in each leaf column chunk, including level entries for nulls and empty lists, at a nominal width (16 bytes for strings). With evolving claims it counts the stored schema’s leaves. Call the estimate D. It measures neither actual memory use nor bytes on disk.

* At D ≤ 8 GiB the key stays in memory. Above 1.5 GiB within that range, it joins the larger keys, up to two at once.
* Above 8 GiB request the ceiling of D divided by 1,792 MiB buckets. One byte past the threshold requests five. Actual cuts depend on the ids.
* Estimate published bytes as D times the table factor, e.g. 0.048 for main claims or 0.027 for scholar claims. Divide by the file target (500 MiB), round up and limit to at most the row count, with a minimum of one. These are sample-based estimates.

## Keys that fit in memory

`sort_in_memory` reads the files, checking listed counts where available. `_sorted` computes stable Arrow indices, takes one column at a time and releases the previous buffers. `write_parts` cuts by rows, using the ceiling of rows per planned part with the remainder last. Part numbers start at zero, padded to the width of the part count, e.g. `part-0-of-2.parquet`. The writer targets about 128 MiB of decoded rows per row group.

The equal-size cut assumes there are rows left for the last part. With deliberately tiny file targets, check the plan before using it. For instance five rows planned as four parts give `[2, 2, 1, -1]` in `KeyPlan.part_rows()`. This is a limitation of the current calculation. The example uses a 10-byte override, far from the default.

## Keys that do not: buckets

1. Count cells in string order. A cell is the first **seven characters**, so Q12345670 and Q12345679 both give Q123456. A shorter id gives itself. Cut after the cell reaching each target cumulative count. Repeated cuts collapse. A bucket can be larger than planned. Equal ids can’t be separated by this cut.
2. Decide which buckets should read each source row group directly. If 99 of 100 rows belong to one bucket, it can read the group and keep its 99. The other row goes to a fragment. With a 50/50 split both buckets can read the group. With 20 equal shares all spill. `_direct` considers the largest shares down to 1/16, charging one read per direct bucket and, if anything remains, one read plus twice the spilled fraction. It chooses the lowest cost, including spill-all, preferring more direct reads on a tie.
3. Store spill fragments as LZ4-compressed Arrow IPC streams. Within a bucket, visit sources and row groups in order, interleaving their direct selections and fragment slices. Sorting that sequence stably now preserves input order even where equal ids came from different files.
4. Plan consecutive buckets per part near equal cumulative row counts. Two targets can select the same boundary. Asking for four parts from buckets of 1, 1, 100 and 1 rows yields three parts. A single bucket can write the part itself. Otherwise each writes with the final settings and `_pack_file` glues the encoded row groups as soon as all the part’s buckets are ready. A short last row group from one bucket stays short.

## Checks

**Are all the statements of a subject in one file?** For claims in one set, with this writer’s defaults, yes. In memory even 8 GiB × 0.048 is only 393.216 MiB in the estimate (221.184 MiB with scholar’s 0.027). In either case `plan_rows` asks for one part at a 500 MiB target. Above 8 GiB, equal ids share a cell and the packer keeps whole buckets together. This doesn’t limit a subject to one row group. Nor does it apply to an arbitrary file target or table. For example the same 8 GiB estimate with the aliases factor 0.32 would ask for six parts, cut by rows.

`_check_sort` checks a permutation, the selected sort column, ascending order and increasing original positions within ties. It relies on using the same take indices for the other columns. `_check_written` reads the writer’s files with PyArrow and compares schemas, row groups against slices of the sorted table, and total length. Changing just the payload can pass an id-only check and fail readback.

For buckets, `bucket_key` compares per-bucket counts with the cell counts. `_read_bucket` checks fragment digests and planned row counts. `_sort_bucket` checks range and readback. Packing checks encoded column bytes and then the scratch file hashes. `_check_sorted` checks order within and between parts on this path. `_check_whole` compares the bucket counts and total with the sources. Counts alone would miss a substitution. Together the checks depend on the selection logic and source files remaining consistent.

## Restart

Look for `bounds.json`, `bucketed.jsonl`, `buckets.json`, `sorted.jsonl` and the output `files.jsonl`. A restart can reuse checked parts and scratch files, or spill again to recreate a damaged part. At written or committed, changed keys with local sources go back to sourced. Direct claims_labels parts need retained refs. An older run whose compaction uploaded its files can require separate recovery. After verified there is no further whole-table digest check before moving the files locally.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/compact.py` | `74bf50c122b73265bdcb3cb9cd28524751c58b1a1647c9b85e8bce39593e0b3e` |
    | `src/wikidata/parallel.py` | `6b913f7247d2f90e06eaec84f111e18e2d0ffa3cc979b5c04ce0225aaec7f240` |
    | `src/wikidata/schema_evolution.py` | `3d1fc76dfa1303028447e56bb89ce5ba32407ce85e70e2a8dea6a01c9ed4211e` |
    | `src/wikidata/claims_labels.py` | `6690eecdde6abe0a0155c67e40dde6b84c8795a99b13c0fa479b4cfb86aca760` |
    | `src/wikidata/handover.py` | `d55d3f82b3d4a3781752bf2f79432059d9b49cf7502e33c3f86819030c7b36bd` |
