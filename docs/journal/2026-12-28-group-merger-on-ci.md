# The group merger on CI, merged

2026-12-28, merged 2026-12-29. The narrow candidate of [2026-12-27](2026-12-27-group-merger-candidate.md): groups closed by a merger in Rust, heavy workers kept between jobs, and shorter waits. It was moved onto master `6fa08cab` (with #266's integrity checks) and merged as #267 (`4b0ce7d1`, the benched tree). Its code is that of `5c390217` with one late fix, reviewed on its own: a damaged footer holding a map is refused, where it could make the merger loop without end. The raw records are in [2026-12-28-group-merger-on-ci/](2026-12-28-group-merger-on-ci).

## Result

- **The pipeline is faster, and a release is not, as far as the bench models it.** The modelled pipeline ETA fell 20.4% ±6.7%. The modelled release wall, with the stages overlapped and the uploads, is unchanged at every link speed.
- **The published files are master's, byte for byte,** in all 12 local runs. CI's parity passes in all 6 jobs.
- **It missed the letter of its merge rule.** On CI one figure was worse, a worker's memory, and Louis accepted it as a specific exception (below). Locally the split measured slower, which is recorded.

## CI's bench, one campaign of 3 rounds

**Modelled for a release:**

| | before | after | change |
|---|---|---|---|
| pipeline ETA | 1h23m23s | 1h06m23s | -20.4% ±6.7% |
| split ETA | 52m34s | 52m07s | none shown |
| finalise ETA | 1h53m38s | 1h53m28s | none shown |
| the three summed ("ETA, a release") | 4h09m35s | 3h51m58s | -6.9% ±1.4% |
| dump on disk to output on disk, stages overlapped, no transfers | 3h27m43s | 3h22m10s | -2.7% ±2.1% |
| **release wall, stages overlapped, with finalise's transfers, link at 7 MB/s** | 10h07m58s | 10h07m57s | none shown |
| the same at 30 MB/s | 4h53m01s | 4h53m02s | none shown |
| the same at 60 MB/s | 4h29m13s | 4h29m11s | none shown |
| the same at 120 MB/s | 4h24m58s | 4h24m48s | none shown |

**The release's critical path is unchanged, and at 7 MB/s it is bound by the uploads.** In the model the pipeline's work fits, before and after, within the dump's download (1h58m57s, at a modelled 14.5 MB/s), which the split follows. So the 17 minutes saved in it do not move the end. What does depends on the link:

- **At 7 MB/s** the main set's last push holds finalise back, to 3h24m32s. The group uploads take 4h49m22s in all.
- **From 30 MB/s** finalise starts as the download and the split end.
- **At every speed** finalise with its transfers sets the rest.

The summed ETA counts the 17 minutes, but a release does not run its stages one after another. Only a run without transfers is modelled as shorter, by 5 and a half minutes.

The finalise ETA assumes a worker's start for every claims job, which is no longer so (see the [candidate's journal](2026-12-27-group-merger-candidate.md)). It may understate what finalise gains, but by how much has not been measured.

**Measured, on the bench's small sample:**

| | before | after | change |
|---|---|---|---|
| split and both sets' pipelines at once, wall | 8.26 s | 7.11 s | -14.3% ±12.5% |
| the same, pushes over a 7 MB/s link | 23.92 s | 22.71 s | -5.1% ±3.3% |
| split, pipeline and finalise end to end, wall | 39.58 s | 20.20 s | -49.1% ±3.4% |
| finalise's three runs over a 7 MB/s link | 51.63 s | 51.72 s | none shown |
| CPU of the group merges | 1.8 s | 1.4 s | -19.5% ±9.8% |
| peak memory of one pipeline worker | 174 MB | 175 MB | +0.3% ±0.0% |

The end-to-end halving is mostly worker start-ups on the sample's many small keys. It is not a release's ([the candidate's journal](2026-12-27-group-merger-candidate.md)).

## Local

598 MB of the dump, 4 CPUs, main claims sorted through buckets, 6 paired rounds, after over before with 95% intervals. The records name the candidate `4af0897e`, the same tree as the benched head. Both arms are marked dirty for one line, the setting that sends this corpus through buckets (`SORT_IN_MEMORY_BYTES`, 4 GiB for 8).

| | before | after | ratio |
|---|---|---|---|
| wall | 122.1 s | 115.8 s | 0.948 [0.921, 0.975] |
| CPU | 347.2 s | 336.9 s | 0.970 [0.934, 1.008] |
| main set's run, which closes the groups | 12.5 s | 7.5 s | 0.603 [0.549, 0.662] |
| finalise wall | 79.9 s | 78.1 s | 0.977 [0.946, 1.009] |
| **split wall** | 23.8 s | 24.6 s | **1.032 [1.002, 1.063]** |
| peak memory | 12.8 GB | 12.7 GB | 0.995 [0.980, 1.010] |

**The split measured 3.2% slower here, just clear of noise.** The change has no split code, and CI shows no change in the split's wall, CPU or ETA. No cause was looked for: it may be chance, one of eleven figures compared, but that is not shown.

The gain is smaller than the 0.929 [0.919, 0.938] measured on the master before #266. The two intervals overlap, so whether #266 took some of it is not settled.

17 test suites pass on that tree, `test_split_follow` among them. `test_partitioning`, which has no data here, was not run.

## The exception

The rule set before the run: parity and attribution pass, the modelled pipeline ETA improves clear of zero, and no other figure gets worse beyond noise. On CI one did: a pipeline worker's peak memory, by 0 or 1 MB in each of the 6 jobs, in whole megabytes. Louis accepted that increase as an exception for this change alone. Locally the split's wall did too (above): the exception names only the memory, and the split's figure was before Louis when he decided. The rule stands for the next change, and no repeat campaign is run.

## Left as it is

- **Known limits, reached only by deliberately crafted footers:** one of about 100 MB can abort the process on an allocation, and one with row counts near 2^62, or with its fields out of order, merges into a file other than the Python's. The review of the final code found them.
- **Shared pages (peer G)** stay out until pq-glue releases them.
