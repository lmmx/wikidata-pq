# Pull

For a release, [check the files the split left](dump.md#the-pull-step-for-a-release). The following applies only to the [older source](../guide/source-copy.md), with `WIKIDATA_RELEASE` unset. [Rebuilding the older claims](process.md#the-older-reference-layout) can fail after a successful pull. Its source files are named `chunk_N.parquet`.

## One chunk (`core.py`)

`main.run` initialises from a glob if the state directory doesn’t exist. Its foreground pull passes the directory `data/` to `pull_chunk`. The pull takes the chunk’s state rows at INIT or PULL, substitutes the Parquet suffix and joins filenames to sizes from a cached listing of the repo’s `data/`. A changed listing can get past the missing-size guard. The guard counts nulls in the first column of the join, which needn’t be the size.

Now suppose the file is `chunk_7.parquet`. There are two places to look.

```text
data/
├── chunk_7.parquet                                       ← initial size check
└── huggingface_hub/philippesaade/wikidata/data/
    └── chunk_7.parquet                                   ← download, recheck, process
```

A file of the expected size at the **first** path can skip the download even when the processor will find nothing at the second. Conversely a file at the second alone can still lead to a download call. The snapshot client may reuse a local file. Keep unrelated loose Parquet files out of this directory. Check the mirror itself before relying on it.

For an initial match, the pull moves INIT to PULL. Otherwise it records PULL before asking for the needed paths in one `snapshot_download` call with `allow_patterns`. It compares each requested mirror file with its expected size afterwards. PULL therefore also describes a download that never finished. A size check cannot detect a same-length change.

The wrapper retries `IncompleteSnapshotError`, `HfHubHTTPError` and HTTPX transport and timeout exceptions. This includes HTTP errors that waiting may never fix. There are up to 12 calls, with 11 delays totalling 11,010 seconds **besides** time spent in calls. Other exception types escape the first attempt as RuntimeError. These delays don’t describe the official dump downloader or uploads.

## Prefetch (`prefetch.py`)

The parent queues at most one background pass at a time, by default with one download worker. Below 100 GiB free a pass skips. It deducts the local mirror’s chunk files from a 60 GiB budget, considers the next 60 listed chunks, skips matching **counts** and takes the prefix of remaining whole chunk estimates that fits. The estimates use rounded GiB. A partial chunk can count against space on disk and be budgeted in full again. One truncated file can satisfy the count.

Prefetch reports an error and returns. The foreground pull still runs for a chunk in its turn.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/pull/__init__.py` | `dc128037adf9a49406dd164a41775e08c1ab31a1b634eb722cb1f7e3b5690310` |
    | `src/wikidata/pull/core.py` | `810b4100024331502da9baca1a57ff037ba588a014b5b4e2d5623c7f0e4e9c64` |
    | `src/wikidata/pull/download.py` | `e590c97c2bcadd74372257f71a97ff6aa02e986043e5c0a7a84a5c8a2e044481` |
    | `src/wikidata/pull/prefetch.py` | `a69cf089d01bd8dcd9c39935879e1819fcd96abf08b538cf4ea39aa3a9a334df` |
    | `src/wikidata/pull/size_verification.py` | `5af4e38f843577136f96dbce800c4a1173f85e89fd5baa5db0975b572e0feedf` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
