# Monitor and resume

Say the last file in `audit/claims/` is for chunk 97. Has the group containing it gone up? Another chunk in the group may still be running. And the audit file was written before even 97 finished partitioning. Use that directory for a rate and the group ledger for the upload.

## Progress and time left

From the repository root, with a date and optionally a window in minutes, run e.g.

```sh
python scripts/release_eta.py 20260928
python scripts/release_eta.py 20260928 60
```

The default window is 30 minutes. The script reads files, with a possible Hub tree lookup for compaction. Its list is in a fixed order. It checks down to the **first** step it can’t mark done. Consider `overlap-release` with main already finished and scholar still processing.

```text
  ▶  process scholar     …
  ·  process main
  ·  finalise main: compact claims
```

A dot means **unchecked**. Main can even be in finalise. A tick means that the script found the evidence it expects for that step. It doesn’t check promotion, even when it gets all the way through the list.

| Estimate | What the script counts | What can escape it |
|---|---|---|
| Processing | unique claims audit filenames, weighted by the set manifest’s `bytes` | Companion tables can account for nearly all the [source bytes used for groups](../reference/push.md#group-size). On completion the script uses the last group end and latest stages instead. |
| Compaction | matching downloads and partial bytes under `compact/src`, then source bytes represented in the output logs | Total can be unknown. Kept group files and links can have old modification times. |
| Sort | files in `hub`, then keys in the sort manifest or counts of bucket inputs, sorted buckets and parts | “Downloading” can be local handover. Parts can be packed while other buckets sort. The count estimated from 500 MiB per file can differ from the [plan](../reference/sort.md). |
| Refs and claims_labels | per-file refs, then group files against the union of labels folders | Collected sidecars or a language written straight to parts can bypass the files being counted. |
| Uploads, verification and cards | ledger stages and the final marker | A transfer can take time without advancing the display. |

The rate uses events inside the window. If the first was at 10:00 and the next two represent 2 and 3 GB by 10:15, that’s 5 GB in a quarter of an hour, or 20 GB/h. The first event starts the clock. There’s no charge for time since the last event. Counts work the same way. A long gap between events, a changed mix of chunks or a restart can spoil the estimate. Even **one** finished file can give “nothing finished” because the calculation needs two distinct times.

## Files that record progress

Look separately under `releases/20260928/` and `releases/20260928-scholar/`, substituting your date.

```sh
cd releases/20260928-scholar
tail -n 3 state/groups.jsonl
tail -n 1 state/partition_sizes.jsonl
ls -t --full-time audit/claims | head -n 3
cat state/chunk_97.jsonl
```

| Where | What to look for |
|---|---|
| `data/manifest.jsonl` | one entry per numbered part. Processing can already have removed or moved files. |
| `state/chunk_N.jsonl` | current [step](../reference/run.md#steps-of-a-chunk) only. Compare with `state/partition_sizes.jsonl` for the parent’s latest record of source and partition sizes. |
| `audit/{table}/chunk_N.parquet`, `audit/sha256/` | summary by key and handover hashes. A path in a sidecar needn’t be a file on disk. |
| `quarantine/` | snaks set aside on paths that prune them. Inspect before assuming every value reached the table. |
| `state/groups.jsonl` | last stage per inclusive range, from `closed` through `merged`, `pushed`, `verified`, `done` |
| `state/compact.jsonl`, `state/sort.jsonl` | last stage **per table**. One table can be writing while another commits. |
| `state/claims_labels_build.jsonl` | `refs`, `written`, `staged`. Check compact and sort separately. |
| `state/finalise.done` | the set’s local promotion prerequisite. Check the other set too. |

## When a run stops

Read the first error and check which children or uploads are still live. Don’t start a competing run. Preserve the logs, markers, ledgers and affected files, and record code, date, format, routing and group settings. Keep the original checkout fixed. The parent and reused workers can outlive a code change.

* **Download failed its MD5 check.** Stop both sets. The split can drop parts from a failed download if neither set went beyond INIT. A follower can wait for the failed mark to clear. If a chunk was taken, `_drop_chunks` refuses. Quarantine both working trees and any affected build branches. Plan a clean build from a checked dump, including resetting those branch contents with their owner. Don’t just clear the mark or reuse the old states. An already completed file that fails the check needs separate investigation.
* **Split interrupted.** With inputs and ledgers intact, resume the download and split as appropriate. If `split.done` exists but routing is incomplete, use [route-release](release.md#2-split-and-route). For a missing or changed file see [release pull](../reference/dump.md#the-pull-step-for-a-release) or [group recovery](../reference/push.md#files-changed-on-disk).
* **Worker error.** Check the named chunk’s state, then both data and results. A failure in partitioning can come after source cleanup. For an unexpected field or type, compare with [schema checks](../reference/process.md#schema-checks) and the field inventory in the split manifest. Expanding an allowlist alone won’t store a new field. Investigate a count discrepancy before resuming.
* **Upload or finalise interrupted.** Establish what committed before retrying, especially if a remote call may have succeeded without a local record. Compare the last range and per-table stages. An interrupted main finalise may also be [waiting for scholar labels](../reference/finalise.md). Check for a partial JSONL line or unreadable state. The individual file updates don’t make a transaction across local files and remote commits.
* **Promotion interrupted.** Check the [tags and branches](../reference/hub.md) of each repo. A tag already in place changes what a retry will do.

Once the cause is fixed and the records and inputs agree, repeat the interrupted [command](release.md) from the repository root. The processing loop finishes an unfinished group first, then dispatches chunks below PARTITION. A repeat of `just release` goes on to **publish**. Use the individual stage if that’s where you want to stop.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `scripts/release_eta.py` | `d0ec6736889d74d2613f4c8569899a01f390562f4303fdd6088563100e22ea39` |
    | `src/wikidata/state.py` | `ce82baa0f38e3ed57c495a91ad9b231c1089ea45adb4dda35424cf030f0fb53a` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/push/groups.py` | `9cfb56380e7fe947aec56c2159d0ff7340b4e8aa476e3c1c2fc4550d73633576` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/parallel.py` | `6b913f7247d2f90e06eaec84f111e18e2d0ffa3cc979b5c04ce0225aaec7f240` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/handover.py` | `d55d3f82b3d4a3781752bf2f79432059d9b49cf7502e33c3f86819030c7b36bd` |
