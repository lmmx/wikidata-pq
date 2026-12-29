# Tuning

## How many workers

First identify the work that’s waiting. If there are no numbered chunks yet, more chunk workers will just be waiting for the split. If chunks are ready and processing is the slow part, `WIKIDATA_WORKERS` sets how many can run at once. The default is six. In `just overlap-release` use `WIKIDATA_OVERLAP_WORKERS` instead, two by default **for each set**.

The split has its own decoder, parser threads and writers. Raising the native decoder’s thread request leaves fewer cores for the others when they are all busy. Inspect the decoder log and compare whole splits with the same input before adopting a change. In processing, a spawned worker can take 32 chunks. A smaller `WIKIDATA_CHUNKS_PER_WORKER` trades more starts for earlier memory release.

The [20260928 trial](performance.md#workers) used a different layout. `scripts/bench_workers.py` copies or hard-links the top-level chunk into scratch, but omits built tables and indexes. It also sets two obsolete group callbacks. Avoid that recipe on a current built split. A trial that omits uploads cannot tell you how long publication will take.

Finalise has its own pools. `WIKIDATA_FINALISE_WORKERS` defaults to six. Light jobs can reuse a pool between calls. Heavy jobs can reuse a worker within a call if there’s more work and its measured resident memory is positive and at most 1 GiB. For jobs with estimates, the scheduler considers retained memory above a 300 MiB allowance and can start fewer workers or replace one. It always allows a job to run alone. `WIKIDATA_FINALISE_MEMORY_GB` therefore guides concurrency and cannot guarantee a peak.

For example, with a 500 MiB budget and a 400 MiB estimate, can a worker with 400 MiB resident take the next job on its own? The estimate already allows for the first 300 MiB of a fresh worker. Charge the remaining 100 MiB as well and the job just fits. One more byte above that would require a fresh worker. Even a fresh estimate over the whole budget can run on its own. This limits which jobs start together. It doesn’t limit what a running job can allocate.

## Group size

The [group rule](../reference/push.md#group-size) uses the split files’ source bytes. A larger target usually means fewer group files for a popular language. The cost is keeping more inputs until the group closes. A single chunk can exceed the target. Smaller `WIKIDATA_GROUP_SINK_ROWS` affects batches of the Polars sink, leaving groups and the indexed copy path alone.

## Disk

Count both work trees. Even with cleanup enabled, processed inputs can accumulate while an earlier group uploads. Keeping verified files saves a download at the cost of disk through finalise. `auto` checks current free space, with no reservation for future work. Claims normally sort first. Sorting them last lets other uploads overlap that sort but keeps other tables’ copies around longer.

With slow uploads, reduce the pending upload thresholds to limit how far writing runs ahead. A check before the next table can’t limit the size of the current one. Set `WIKIDATA_FINALISE_PENDING_UPLOAD_GB=0` to wait for each table.

## Compaction and sort sizes

The 500 MiB target describes files. The sort decides whether to use buckets from estimated **decoded** bytes. Recompressing a group to half its size needn’t make it sortable in memory. See [Configuration](../reference/config.md) for units and [Sort by id](../reference/sort.md) for the calculation.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `scripts/bench_workers.py` | `047a54fbe5dbcb0362af03da15dc709b5a2e9ab934d3734cc13eef56f0bd3f62` |
    | `Justfile` | `b043d721a59e7dd9ab8528d59dcb4a0cf169db047f2bfbdf06962f2d7f8163d3` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/parallel.py` | `6b913f7247d2f90e06eaec84f111e18e2d0ffa3cc979b5c04ce0225aaec7f240` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/push/groups.py` | `9cfb56380e7fe947aec56c2159d0ff7340b4e8aa476e3c1c2fc4550d73633576` |
