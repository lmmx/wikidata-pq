# Run loop and state

`process-wikidata` calls `main.run()` for one set. It needs to know which chunk it can start, and which consecutive chunks can be uploaded together. The answers can differ. Chunk 2 may be ready to upload while chunk 1 is still being processed.

## Steps of a chunk

`state.update_state` writes the current step in `state/chunk_N.jsonl`. That file is replaced on update. The group’s history is in a separate ledger.

| Step | Number | What just happened |
|---|---|---|
| INIT | 0 | `_init_new` saw a new manifest entry, or the older build’s `setup_state` registered a source file |
| PULL | 1 | local release inputs checked, or older source size matched or download about to start |
| PROCESS | 2 | [processing](process.md) completed, including placement of tables already built |
| PARTITION | 3 | [audit records](partitioning.md) and group inputs ready |
| PUSH | 4 | group uploads returned |
| POST_CHECK | 5 | staged files checked against remote metadata |
| COMPLETE | 6 | group cleanup step passed |

## The loop

A normal release checks the completed manifest, then registers any new entries. A follower waits out a failed download mark and polls for new entries while it runs. The [older source](pull.md) uses remote sizes and can prefetch. It can then fail on the [older claims schema](process.md#the-older-reference-layout). Before dispatching new work, the parent resumes the one unfinished group, if present.

| Callback | Contract in `pool.process_chunks` |
|---|---|
| start(c) | parent checks or pulls a chunk before sending it |
| work(c) | picklable function run in a worker, here `process_and_partition` |
| done(c) | parent records sizes on success |
| more() | optional new chunk numbers and a flag saying they are the last |
| ready(prefix) | monotone test of cumulative **source** bytes |
| close(prefix) | [merge, upload and verify](push.md), one group at a time |
| hold(on) | coordinate main’s turn while closing back-to-back groups after all input is known |

## Worker processes

The parent uses spawn and pipes. The normal command supplies six workers taking up to 32 chunks each. Calling the pool function directly without `chunks_per_worker` gives one chunk per worker. Reuse saves imports and can retain memory. Keep code fixed through a run. The parent, an old worker and a newly spawned worker could otherwise be using different versions.

## Groups with out-of-order chunks

With 0 and 2 partitioned but 1 still running, only 0 is closable. If it falls short, wait. Once 1 finishes, take the shortest qualifying prefix of 0, 1, 2. While its upload thread runs, workers can process later chunks. At the end the parent waits for the thread and drains the rest by the same rule, including a last short group. Without a release the run calls finalise itself.

## Failures and interruption

A reported worker exception or death stops dispatch once detected. Other workers already running can finish. The parent reports the failed chunk and cause. An upload can fail independently. On KeyboardInterrupt the daemon upload may be abandoned. Check the [ledgers](../guide/monitoring.md) and any partial files before resuming.

## Partitioning a chunk

`partition_chunk` accepts a built table with only an empty index. It places unsplit files, makes sidecars for keyed tables and records hashes of the group’s inputs before setting PARTITION. Processed files needed by the group survive this step.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/state.py` | `ce82baa0f38e3ed57c495a91ad9b231c1089ea45adb4dda35424cf030f0fb53a` |
    | `src/wikidata/initial.py` | `82eaa1d525ad4a2a02c6c0e35c4581d4b761cf98028c903c3e427ba46e67ad64` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/push/groups.py` | `9cfb56380e7fe947aec56c2159d0ff7340b4e8aa476e3c1c2fc4550d73633576` |
    | `src/wikidata/push/turn.py` | `956d3092a9d9fc752175bfa2ded22ece22ecdfb641b1d94a696c50a56bf546fc` |
    | `src/wikidata/push/core.py` | `ce2f161fa9872ddb866e27e65db158376d88a89894ee1646428fbd5719f29696` |
    | `src/wikidata/handover.py` | `d55d3f82b3d4a3781752bf2f79432059d9b49cf7502e33c3f86819030c7b36bd` |
