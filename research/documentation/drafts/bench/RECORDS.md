# Records

Take the row for [`4b0ce7d`](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/RECORDS.md) on 29 December 2026. Why does it say 1.17× when you can get 2.14× from the same six jobs?

| Which seconds count | Before, mean | After, mean | Speed, mean ± sample s.d. |
|---|---:|---:|---:|
| `wall`, processing through the group close, **the record** | 2.567 | 2.192 | 1.169 ± 0.020× |
| `total_wall`, add compact and sort, **the current summary headline** | 35.230 | 16.448 | 2.145 ± 0.026× |
| `measured_wall`, add the split as well | 39.317 | 20.603 | 1.910 ± 0.019× |

Each line starts with a time for each commit in each job. In bench 18 take the **after / before** ratio on the same runner, multiply the two ratios in a round and take the square root. Its reciprocal is the speed for that round. Average the three speeds. Even the first line’s ratio of mean seconds (1.171) is a slightly different calculation. Invert the unrounded mean speed to get the record’s change in wall time (−14.46%). The third line uses the same speed calculation for illustration. All three time the quick sample in stages, without waiting for a release to upload. See [the raw jobs](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/runs/quick/4b0ce7d173058587b3a41c2dd34551ae13ee011c.json) and [what each stage covers](README.md).

## Reading the store

[RECORDS.md](https://github.com/lmmx/wikidata-pq/blob/bench-results/RECORDS.md) is a view of [records.jsonl](https://github.com/lmmx/wikidata-pq/blob/bench-results/records.jsonl) on `bench-results`. An eligible master push uses the quick workload. A manual run can also contribute a row if the workload **and** suite are both `full`. Recording requires the round jobs to succeed. The scheduled run and pull requests don’t add rows.

* Take the pair of SHAs and the run URL from the row. The previous entry in the table needn’t be the comparison commit. A push can move several commits, a dispatch can specify the other arm, and the table follows the order in which entries were recorded.
* In [runs/](https://github.com/lmmx/wikidata-pq/tree/bench-results/runs) look under the workload then `<after-sha>.json`. The workflow appends a line to the ledger, rewrites the Markdown and **writes that path again** on a repeat. For an earlier run on the same head and tier, look in the store’s Git history. Use the individual jobs to identify the runner CPUs. The current record’s `cpus` lists the forward halves.
* Compare like workloads and harness majors. Check minor versions too. In bench 1 each round used one job. From 2 through 5.0, compare each arm’s mean seconds in a pair. From 5.1 through 17.0 use the arithmetic mean of the two after / before ratios in that pair. From 17.1 use the geometric mean for positive ratios. In every case the stored speed averages round speeds. The displayed `±`, when present, is their sample standard deviation.
* The headings use the workload settings. In bench 18 the quick setting of four source chunks gives five parts and one close. Read [the harness changes](CHANGELOG.md) before comparing older runs.

### Recreating an old table

Use the harness from the run. A store file supplies counters. A reader from another version may understand only some of them. For example, the [bench 14.0.0 result](https://github.com/lmmx/wikidata-pq/blob/f971eace9367b8917690d111225435b4c65ddea3/runs/quick/0a574cfeeabb8f272ee412632bda2f4eb4a25ece.json) has `pipeline_claims_cpu`. The bench 18 stage table tries to average `pipeline_claims_build_cpu` separately. That entry is missing, so the table fails even though the record and its opening preview can still be read. The [renderer for that commit](https://github.com/lmmx/wikidata-pq/blob/0a574cfeeabb8f272ee412632bda2f4eb4a25ece/bench/combine.py) reads its own data. A preview alone doesn’t tell you that a new summary will render or that its figures have the same definition.

## Before CI

This [23 October 2026 account](../docs/journal/2026-10-23-public-benchmark.md) reports **three interleaved rounds on the development VM**, each commit on its own lockfile. The eleven files were cycled six times, giving 66 chunks in that harness. The ratio of the reported medians is 337.7 / 148.0 ≈ **2.28×**. The change includes both #25 and #26.

| Commit | Wall, seconds | Peak summed RSS, GB | Device writes, MB |
|---|---:|---:|---:|
| `2d25be6` | 337.3–359.5 | 11.2–12.4 | 2,080–2,196 |
| `6090f4f` | 134.2–156.9 | 5.9–6.4 | 1,034–1,101 |

Keep this comparison separate from the CI series. Neither multiplying two separately measured CI speeds nor comparing against a development branch that already has #25 will reproduce this trial.
