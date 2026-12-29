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

Q10 precedes Q2 because “1” precedes “2”. Equal ids keep their input order. Reversing a and c would still leave the ids sorted. This is why we check stability as well. Parquet statistics and the row groups’ `sorting_columns` describe that string order. A reader can rule out ranges, but matching a range doesn’t prove the id occurs. An equal id can straddle an in-memory sort’s file cut.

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

`_check_sort` checks a permutation, the selected sort column, ascending order and increasing original positions within ties. It relies on using the same take indices for the other columns. `_check_written` reads the writer’s files with PyArrow and compares schemas, row groups against slices of the sorted table, and total length. Changing just the payload can pass an id-only check and fail readback.

For buckets, `bucket_key` compares per-bucket counts with the cell counts. `_read_bucket` checks fragment digests and planned row counts. `_sort_bucket` checks range and readback. Packing checks encoded column bytes and then the scratch file hashes. `_check_sorted` checks order within and between parts on this path. `_check_whole` compares the bucket counts and total with the sources. Counts alone would miss a substitution. Together the checks depend on the selection logic and source files remaining consistent.

## Restart

Look for `bounds.json`, `bucketed.jsonl`, `buckets.json`, `sorted.jsonl` and the output `files.jsonl`. A restart can reuse checked parts and scratch files, or spill again to recreate a damaged part. At written or committed, changed keys with local sources go back to sourced. Direct claims_labels parts need retained refs. An older run whose compaction uploaded its files can require separate recovery. After verified there is no further whole-table digest check before moving the files locally.
