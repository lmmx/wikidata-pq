# Setup

## Software

Use a Linux checkout with space for the dump and work files on a filesystem that supports hard links and file locking. The release code uses `fcntl`. Install [uv](https://docs.astral.sh/uv/), [just](https://github.com/casey/just), Python 3.13 or later and a Rust toolchain with Cargo and a C compiler/linker. From the repository root, in a shell with no leftover `WIKIDATA_*` settings, run

```sh
uv sync --frozen --no-dev
source .venv/bin/activate
just --list
```

The recipes call the installed commands directly. Sync builds the workspace’s `wikidata_reshape` extension via maturin. It includes the default bz2 decoder (mibz2). Only the explicit `WIKIDATA_BZ2_DECODER=lbzip2` path requires the lbzip2 executable. For `WIKIDATA_DUMP_FORMAT=gz` install one of igzip, pigz or gzip, tried in that order. Both formats need the extension for the split.

Keep the checkout and environment fixed through a run. For example, the locked polars-genson and pq-glue participate in how a chunk is read and its Parquet files made. See [Processing](../reference/process.md#schema-checks) before changing versions to deal with a schema error.

## Hugging Face credentials

Review the destination before starting either set. By default `config.py` targets `permutans`, creates public dataset repos and writes to build branches for releases. `HF_USER` and `HF_REPO_PRIVATE` are Python constants. Logging in as another account does **not** retarget the build. Only use publication commands with authority to write those repos. The Hub client can use `HF_TOKEN` or a login saved with

```sh
hf auth login
```

## Disk

The dump is in `releases/{release}/dump/`. Allow room for the main and scholarly work trees alongside it and for card files under `docs/releases/`. In the October measurements the compressed download alone was about 103 GB for bz2 or 157 GB for gz. Check the chosen date’s file size first.

The split now writes much of the data in table files beside the chunk. Counting only `data/chunk_*.parquet` can miss almost everything. Keep the checked dump available for recovery. As processing advances, source files give way to processed files, staged groups and, optionally, retained copies. Finalise can have sources, buckets, sorted parts and uploads from several tables in flight together. See [Tuning](tuning.md) before budgeting disk from an older run.

## Memory and cores

The parser threads, decoder, writers and chunk processes share the machine during an overlapping run. Six chunk workers is the ordinary per-set default. Overlap starts two per set by default. Workers are reused and a large job can leave memory resident. Start with a sample and watch the combined footprint. [Earlier measurements](performance.md) describe the machine and workload of that run.
