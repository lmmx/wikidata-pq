# Compaction

There may be one group file for English from every group in the run. If the sort will read them all into memory together, joining them into one large file first would only give the reader another copy of the same rows to read. In this case compaction can link each file straight through.

## Stages

`state/compact.jsonl` records three stages in a current run.

1. **downloaded**. For an ordinary table `source_group_files` checks retained files against the verified records by size and SHA-256. Incomplete records or failed checks send it to the snapshot download path. A release’s [claims_labels](claims-labels.md) already has its inputs locally. The stage name alone doesn’t imply a download.
2. **written**. Plan and check each key under `compact/out/{table}`. Directly written claims_labels parts already belong to the sort manifest.
3. **done**. Write metadata and keep the compacted files in `hub/{table}` for the sort. Cleanup can now remove the source directory.

Compaction freezes the set’s claims schema when entering that table. The committed and verified stages in the code accommodate old runs that uploaded compacted files. In a current build it’s the [sort](sort.md) that replaces the uploaded groups on the branch.

## Writing a key

Order group files by chunk range. For ordinary keys that need bucketing, take consecutive whole files until the **next** would exceed 500 MiB or change schema version. With a toy limit of ten and sizes 6, 5, 5 the runs are [6] and [5, 5]. The [upload group](push.md#group-size) rule would have taken [6, 5] first because it stops on reaching its target. Either can take a single oversized input.

A single-file run uses a hard link. A longer one uses pq-glue to concatenate encoded row groups. Keys destined for an in-memory sort can pass as individual links. Where claims_labels comes through as group files, rewrite each key with distinct rows in order of first occurrence.

## Checks

`_check_glued` compares the schema and number of row groups, each group’s row and column counts and the encoded bytes of the corresponding column chunks in order. File footers can differ. For a deduplicated key the bytes must change, so `_check_deduplicated` compares with stable unique rows using row count and two position-sensitive hash sums. Those sums are fingerprints, with a possibility of collisions.

## Resuming

`manifest.jsonl` identifies finished keys by their lists of source names. `files.jsonl` lets a partial key reuse checked outputs with matching inputs, size and digest. A deduplicated key is handled as a unit. The subsequent sort checks the local copy against the compaction manifest. Don’t treat an unchanged filename as a content check.
