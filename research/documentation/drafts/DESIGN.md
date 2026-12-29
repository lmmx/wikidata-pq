# Wikidata Processing Pipeline Design

## Overview

A chunk is a convenient amount of work to give one process. It would be an inconvenient unit to give someone who wanted to download, say, just the German descriptions. Almost every chunk might have some. So we choose when to process a chunk, when to put its rows together with other chunks’ rows and where to cut the files a user reads separately.

There have been two sources.

| Source | What arrives | What we can publish |
|---|---|---|
| The [older copy](docs/guide/source-copy.md) | One Parquet file per chunk in the September 2026 listing, 7,449 files, 959.2 GB. Several columns are JSON. | Six tables historically. The property, item and unit translations in the claims supplied claims_labels. [Rebuilding can now fail](docs/reference/process.md#the-older-reference-layout). |
| A [release](docs/guide/release.md) | One dated compressed JSON dump. Each batch can supply a part to each of two sets. | Seven tables per set, including entities. Both sets supply labels for each set’s claims_labels. |

The numbers below are the chunk states. The original plan also called finalise “step 6”. A **complete chunk** can be waiting for a great many others before the set is ready to finalise.

## State Management

Every source file has its current step in `state/<stem>.jsonl`. A read of chunk 7’s state needn’t open 10,000 files. The whole inventory still matters at start-up. The run takes work below PARTITION, plus partitioned chunks still to group. `get_next_chunk()` by default finds the lowest number below COMPLETE, useful for the finalise guard. Those are different queries.

```text
INIT → PULL → PROCESS → PARTITION → PUSH → POST_CHECK → COMPLETE
 0      1        2          3         4         5           6
```

The diagram is for one file. The steps on the right are recorded for the members of a group, with a separate history of the group. The same number in the two release sets can come from different input batches.

## Pipeline Steps

### 0. Initialize State

For the older source `initial.setup_state` lists files when the state directory is absent. For a release, `main._init_new` registers numbered parts of this set’s manifest. The [split](docs/reference/dump.md) can still be appending to it. An empty batch for this set has no part to register.

### 1. Pull

For the older source, mark the download in progress and check the mirror. See [Pull](docs/reference/pull.md) for the distinction between its two local paths. For a release, `dump.check_chunk` checks the local part and what the split built beside it. A correctly processed chunk might already have had its source removed.

### 2. Process

`process.process` takes one chunk in the run. Each set of release tables can have been built when the split had the entity in memory. When it was, use those files. Otherwise decode the remaining columns. In particular the statements keep their nested values, qualifiers and references. Flattening those lists together could multiply one statement into many rows.

For labels and descriptions each language has a string, for aliases a list of strings. A value changing from a string to a record would need a change of interpretation. The release claims schema can instead gain a **new field**. Existing rows can have null for it.

`release_schema.py` logs versions under the release’s shared schema directory. In auto mode the first chunk to need a compatible field can add it under the lock. In strict mode review the proposal before `just accept-schema RELEASE`. A conflicting type can halt either mode. The stored fields keep their order. Additions to each struct are sorted relative to that fixed base. Thus two workers can discover fields in either order without choosing a different column order.

An untagged intermediate claims file counts as version zero. Merge can bring earlier chunks to the group’s latest schema. Finalise freezes a version for the set. The published parts have that schema without the tag. After a release `just promote-schema RELEASE` writes proposed stored schemas to the checkout for review. See [Processing](docs/reference/process.md) for the limits and the checks on each path.

### 3. Partition

We need to know how many English labels to expect in a group. We needn’t write out each chunk’s English labels as a separate file to count them. A built file has row groups for each key and an index. For a table decoded later the processor can count by key and keep the table for the group sink. Either way the audit record can describe a key for which there’s no separate partition file yet. Links are keyed by site. Claims and entities already have one key, `all`.

### 4. Push (grouped)

The run normally has six chunk workers, each reused for up to 32 chunks. Take the completed prefix below every unfinished chunk. Stop at the first crossing of a fixed [source byte target](docs/reference/push.md#group-size) and take any final short group when the input ends. That makes membership independent of how long the workers took, given the same numbered input and settings. One group can close while further chunks are processed.

* `closed` fixes the inclusive range. Write `staging/{table}/{key}/chunks-{first}-{last}.parquet`. The merger can use indexed row groups, partition in batches, or concatenate an unsplit key. Compare the counts with the audit records, allowing for deduplication where appropriate.
* `merged` means the tables are staged. Upload the populated ones to separate repos, usually concurrently. Record `pushed` once they’ve returned.
* After checking the files, record `verified`, do the group cleanup and mark the chunks complete and the group `done`.

### 5. Post-check

The merge can compare counts before deleting an input. The [handover checks](docs/reference/push.md#files-changed-on-disk) can detect changed bytes even where counts agree. For the enumerated staged files compare size and LFS SHA-256 or Git blob id with the remote metadata. There’s no second reading of every published row from the Hub.

### 6. Finalise

Think of `Q2` in one file and `Q10` in another. Even if each file is sorted, concatenating them in that order isn’t sorted by id. For a whole folder the desired order is Q10 then Q2. Row-group statistics are now useful for excluding ranges even if earlier groups overlapped.

1. [Compaction](docs/reference/compact.md) supplies local inputs. Keep separate files when a key fits in memory and needs no deduplication. Otherwise larger runs, still in source order, can cut the cost of reading many small files.
2. [Sort](docs/reference/sort.md) orders a whole key by id, or by ref for claims_labels. Large keys go through buckets split between id prefixes. Equal ids keep their source order. The output files take the place of the group files on the branch.
3. For a release, take the refs of this set’s statements and [look up the labels](docs/reference/claims-labels.md) from both sets. Some languages can be written as finished parts straight away.
4. Update the [figures and cards](docs/reference/cards.md). After completion, a release still needs [promotion](docs/reference/hub.md).

### Local disk and clean up

At group close there can be staging, previous inputs still being copied, later chunks in flight and a complete dump and split. Kept group files can save another download at the expense of space. Finalise can have local inputs, buckets and output parts together. A prefetch budget describes only the older input cache. See [Setup](docs/guide/setup.md) and [Tuning](docs/guide/tuning.md) before sizing a run.

## Orchestration

If processing reaches the end with the older source, `main.run` calls finalise. With a release, [the recipes](docs/guide/release.md) coordinate two processors and up to three passes through finalise. In the usual case main can do its ordinary tables, scholar can then use main’s labels and main can finish with scholar’s labels. An upload can still be in flight when the next pass starts.

## Key Design Decisions

The unit of recovery follows the work. Retry a chunk from its state, a group from its ledger and a finalise table from its last stage, after checking the inputs each step will reuse. A local completion marker cannot tell you what another repo’s main contains. [Monitor and resume](docs/guide/monitoring.md) describes how to distinguish these cases.
