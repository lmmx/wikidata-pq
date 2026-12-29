# Pull

For a release, [check the files the split left](dump.md#the-pull-step-for-a-release). The following applies only to the [older source](../guide/source-copy.md), with `WIKIDATA_RELEASE` unset. [Rebuilding the older claims](process.md#the-older-reference-layout) can fail after a successful pull. Its source files are named `chunk_N.parquet`.

## One chunk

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

## Prefetch

The parent queues at most one background pass at a time, by default with one download worker. Below 100 GiB free a pass skips. It deducts the local mirror’s chunk files from a 60 GiB budget, considers the next 60 listed chunks, skips matching **counts** and takes the prefix of remaining whole chunk estimates that fits. The estimates use rounded GiB. A partial chunk can count against space on disk and be budgeted in full again. One truncated file can satisfy the count.

Prefetch reports an error and returns. The foreground pull still runs for a chunk in its turn.
