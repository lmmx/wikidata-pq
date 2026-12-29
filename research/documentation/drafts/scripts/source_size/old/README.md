# Before one file per chunk

In this listing the 113 chunks are divided into 9,687 files like `chunk_0-00000-of-00546.parquet`. The byte counts in `full_file_sizes.csv` add up to the totals in `chunk_totals.csv`, 1,656.29 GiB in all. These are the inputs for the archived plots here. Where the size axes say GB read GiB. The Lorenz curve gives shares of the total.

| Unit | Mean GiB | Smallest GiB | Largest GiB |
|---|---:|---:|---:|
| File | 0.171 | 0.00454 | 0.73321 |
| Chunk | 14.66 | 0.56 | 94.21 |

The largest file is **161.6 times** the smallest by bytes. Dividing the rounded 0.733 by 0.005 would give 146.6. The population standard deviation is 0.070 GiB.

| File percentile | 10 | 25 | 50 | 75 | 90 | 95 | 99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GiB | 0.093 | 0.131 | 0.165 | 0.204 | 0.251 | 0.290 | 0.404 |

In increasing size order it takes 8,604 files to reach 80% of the bytes (about 1,325.0 GiB). The file that crosses that line is 0.246 GiB. The Gini coefficient is 0.217.
