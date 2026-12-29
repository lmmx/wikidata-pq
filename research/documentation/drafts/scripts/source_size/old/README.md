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

## Reading the plots

Why do the two panels of [chunk_analysis](chunk_analysis.png) look so similar?
Chunk 0 is the largest by bytes **and** contains the most files (546).
The top eight by either measure are chunks 0, 14, 28, 42, 56, 70, 84 and 98,
in that order. [chunk_trends](chunk_trends.png) connects the same points
in numeric chunk order. This is variation across the listing, with no time
measurement involved.

The four views in [file_size_distribution](file_size_distribution.png) take different samples.

| | Left | Right |
|---|---|---|
| Top | All 9,687 files in 50 bins, overlaid with a smoothed curve | Box plot for each chunk number divisible by 10 |
| Bottom | All 546 files of chunk 0 in listing order | Smoothed distributions for chunks 0 to 19 |

A violin can extend below zero even though every file has a positive size.
The smallest files appear first only in the [Lorenz calculation](lorenz_curve.png).
At file 8,603 the running sum is 79.990% of all bytes. At file 8,604 it is
80.005%. The dot is labelled 88.8% because the horizontal coordinate counts
**files**. Both axes are fractions.

Each JPG is a smaller view of the corresponding PNG. To revisit the calculations
with the `plots` dependency group, give the two `plot_file_sizes*.py` scripts
a scratch directory containing `source_size/` with **both CSVs from here**.
They write PNGs relative to the working directory. They use sizes rounded to
three places. Summing the rounded file sizes gives 1,656.26 GiB. The dot still
lands on file 8,604 and the Gini still rounds to 0.217.
