# Source size listing

`chunk_totals.csv` records the 2026-09-27 listing of
[philippesaade/wikidata](https://huggingface.co/datasets/philippesaade/wikidata/tree/main/data)
used for the older build. One file per chunk, `data/chunk_N.parquet` for N from 0 to 7,448.

* 7,449 files, 959,151,959,534 bytes (959.2 GB, 893.3 GiB)
* Mean 0.129 GB, median 0.104 GB
* Smallest 20,170,667 bytes, largest 1,138,495,971 (56.4 times as large)

Use `size_bytes` for sums. The column called `size_gb` is rounded **GiB** (bytes divided by 2³⁰). A count of chunks alone makes a poor estimate of progress.

## `old/`

The [earlier layout](old/README.md) had many files to a chunk. Neither listing measures a split of an official dump.
