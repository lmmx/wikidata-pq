# Push

## Why groups

If 300 chunks contain English labels we could upload 300 small files for English alone. Instead we make one English file for that group of chunks. The question is when to stop adding chunks. A run following a split doesn’t even know the final number of chunks yet.

## Group size

Take a target of 10 bytes and successive chunks of 6, 5 and 8 bytes. Six falls short. Eleven is enough. Even if all three are ready together we stop after the second, then take the remaining eight at the end. A single 12-byte chunk would also close on its own.

```text
  6     5     8
└────┬────┘ └─┬─┘
    11        8
```

`main.run.ready` and `pool.first_group` implement this prefix rule. `push.groups.group_end` expresses it as a count or None. For a release count the part’s own bytes plus built claims, entities and term file sizes in the manifest. Index files are hashed separately. The threshold is `GROUP_SOURCE_GB × 2³⁰`, about 1.92 GiB main and 2.16 GiB scholar. Thirty groups informed those defaults. The threshold is fixed throughout a run. Partition sizes are logged but don’t move it. Keep inputs and settings unchanged across restarts.

## The ledger

`state/groups.jsonl` records first and last chunk inclusive and stage. `unfinished_group` expects at most one unfinished range. `open_chunks` finds partitioned work outside it. The example’s first group is `chunks-00000-00001`. Numbers are padded to at least five digits, wider if required by the last known index. Check compatibility before resuming a run made with the older four-digit convention.

## Closing a group

1. **closed** records the range. Merge into `staging/{table}/{key}/{group}.parquet`. For claims and entities, concatenate encoded row groups with pq-glue, conforming claims versions where needed. These jobs can run beside the keyed tables.
2. For a keyed table, consider the indexes of **all** its chunks. When all are present and no deduplication is needed, `_copy_built` collects each key’s row-group runs in chunk order. Hundreds of tiny row groups would mean hundreds of footer entries and reads. The extension’s `merge_built_keys` can combine compatible runs by copying pages. Keys it returns unmerged are copied a row group at a time. A ValueError sends the table through the Python implementation, which can also refuse it.
3. Without that path, `_sink_group` partitions batches of whole chunks with Polars, targeting ten million rows, then combines the files per key. `claims_labels` has special duplicate handling. A single batch can deduplicate in the sink. With several batches, keys spanning batches use stable unique on combination. Don’t infer global uniqueness from the group check. Release claims_labels is [built during finalise](claims-labels.md).
4. Compare keys and row counts with the sidecars. For a deduplicated key the accepted count is positive and at most the sum. For other keys require equality. A staged keyed table has a marker under `staging/.merged/{group}/` before cleanup. A completed unsplit key with its inputs already gone can also be reused. When all tables finish, record **merged**.
5. **pushed** follows all the nonempty tables’ uploads. Each creates its repo if necessary, ensures the [branch](hub.md), supplies a missing card when a template exists, then calls `upload_folder` with this group’s pattern. Tables run concurrently by default. A failed table can leave others uploaded without the group reaching pushed.
6. **verified** follows comparison of each enumerated staged path against Hub metadata, in requests of up to 100 paths. Compare size and LFS SHA-256 or Git blob id. Record sizes and SHA-256 in `state/verified.jsonl`. This establishes agreement for the files checked. It doesn’t independently decode statements, or establish that there are no extra files on the branch.
7. With cleanup on, remove staging after optionally moving verified files into `compact/src/{table}`. Retention is off by default, enabled by `1`, or tested at 150 GiB free for `auto`. It excludes release claims_labels. Set the chunks complete and record **done**.

## Files changed on disk

`handover.py` records digests in `audit/sha256/chunk_N.json`. The merge checks inputs after reading. The digest of a staged file is recorded before input cleanup in `staging/.merged/{group}/{table}.sha256.json`. Verification checks it **after upload**. Older records may lack these digests. A changed file can already be on the build branch when the check stops the run.

Stop both sets and preserve the ledgers and affected files. Identify the unfinished range, its last stage, the input hashes and what was already uploaded. For a merged file, a retry from pushed only verifies it again. Recovery needs a clean rebuild and upload of the affected range from the same checked split. Isolate that rebuild and compare with the preserved records before replacing anything. Don’t drop a done range or promote a suspect branch.

### Reconstructing an unfinished range

Here’s the narrow case exercised in `scripts/test_handover.py`. Both runs are stopped. The last group alone is unfinished, no finalise has consumed its files, the dump is good, the two sets can be split again identically and a clean copy of the records is kept. Work on a copy first.

1. Identify that group by its first and last numbers. Set aside **all stages of just that range** in `state/groups.jsonl` and that set’s `state/chunk_N.jsonl` for its chunks. Keep the completed groups.
2. Isolate the set’s staging area including merge markers and those chunks’ files in `results/*/chunk_N.*` and `results/*/*/chunk_N.parquet`. Otherwise a partial merge may look reusable.
3. With **both** sets’ old data directories set aside, repeat the split, then compare the numbering, membership and inputs with the preserved records. A new split also regenerates data for already finished chunks. Allow space.
4. Resume processing the affected range so that it is merged, uploaded and verified again. Check the range, remote paths, sizes and digests before finalising. In the test the stand-in branch ends with the same bytes as an uninterrupted build. That comparison doesn’t cover an already promoted release or damage to completed history.

## On the Hub

A populated key has one file per contributing group until the [sort](sort.md) replaces group files with sorted parts. [Compaction](compact.md) works locally in between.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/push/__init__.py` | `cace5947d47ff3d0d918c12649eacadb26cede5f366165207e3ff748f6e5117f` |
    | `src/wikidata/push/core.py` | `ce2f161fa9872ddb866e27e65db158376d88a89894ee1646428fbd5719f29696` |
    | `src/wikidata/push/groups.py` | `9cfb56380e7fe947aec56c2159d0ff7340b4e8aa476e3c1c2fc4550d73633576` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/partitioning/core.py` | `d1da8ef909e5052066408a9bace77e7fc13ffb4e13cb4fb783c6dd7b5f1b40b7` |
    | `src/wikidata/partitioning/fused.py` | `d073b10d820ac648f91ea5eeb4a96017ca45df5f9534153972eeffc67313ebd9` |
    | `src/wikidata/partitioning/rowgroups.py` | `61156c89753ef987d8ac766ff7d6e62b46924d401b4aa16450f2f7961c642e90` |
    | `src/wikidata/push/turn.py` | `956d3092a9d9fc752175bfa2ded22ece22ecdfb641b1d94a696c50a56bf546fc` |
    | `src/wikidata/handover.py` | `d55d3f82b3d4a3781752bf2f79432059d9b49cf7502e33c3f86819030c7b36bd` |
    | `src/wikidata/hub.py` | `7cbbddbea5f8ac38245f8e7c36b7bbfd942adeac7e9378de47858817b82111ff` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `reshape/src/fuse.rs` | `3a2d4f3b3c57ebcd53f937086b04a4ce5db69e4ed559507cb5cc2e67540d3886` |
