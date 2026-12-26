# References by number on current master, with mibz2 0.5.38 beside it

2026-12-26. [References by number](2026-12-24-split-references-by-number.md) moved onto master c757354a, whose split has since gained the shared levels (#254), the lines and terms (#251) and the snaks' records (#252). Local only. CI is the authority and has not measured any of this.

## Result

**The split's part.** Ratios of paired runs with a 95% interval, below 1 being less. Six rounds on 598 MB of the 20261214 dump, ten on the large entities:

| corpus | CPUs | change | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 598 MB | 4 | references by number | **0.901** [0.887, 0.915] | 0.915 [0.903, 0.927] | 0.771 [0.758, 0.784] |
| | 2 | | **0.919** [0.907, 0.931] | 0.920 [0.909, 0.931] | 0.656 [0.623, 0.691] |
| large entities | 4 | | **0.858** [0.837, 0.879] | 0.886 [0.866, 0.906] | 0.719 [0.702, 0.736] |
| | 2 | | **0.887** [0.868, 0.907] | 0.896 [0.879, 0.913] | 0.700 [0.683, 0.718] |
| 598 MB | 4 | mibz2 0.5.38 over 0.5.35 | 0.984 [0.954, 1.015] | 0.980 [0.951, 1.010] | 1.004 [0.988, 1.020] |
| | 2 | | **0.817** [0.783, 0.853] | 0.806 [0.772, 0.841] | 1.199 [1.125, 1.278] |
| large entities | 4 | | 1.011 [0.984, 1.039] | 1.010 [0.988, 1.032] | 1.001 [0.981, 1.022] |
| | 2 | | **0.865** [0.845, 0.886] | 0.868 [0.848, 0.888] | 1.059 [1.029, 1.089] |

Each change is averaged over the other being on and off.

**Both, over what master installs today** (pq-glue 0.4.0 from PyPI, mibz2 0.5.35):

| corpus | CPUs | wall | CPU | peak RssAnon |
|---|---|---|---|---|
| 598 MB | 4 | 0.908 [0.854, 0.966], 20.5 → 18.8 s | 0.917 [0.872, 0.965] | 0.766 [0.738, 0.794] |
| | 2 | 0.763 [0.699, 0.834], 39.9 → 29.6 s | 0.753 [0.691, 0.820] | 0.808 [0.783, 0.834] |
| large entities | 4 | 0.873 [0.841, 0.907], 2.96 → 2.55 s | 0.908 [0.878, 0.939] | 0.726 [0.712, 0.740] |
| | 2 | 0.762 [0.730, 0.795], 4.23 → 3.14 s | 0.770 [0.742, 0.800] | 0.746 [0.719, 0.774] |

**The whole pipeline: no gain is established at 4 CPUs.** The 598 MB corpus, from the dump to its 3,023 published files, the stages one after another (split, the two sets' runs, finalise):

| CPUs | rounds | change, over master's stack | wall | CPU | peak RssAnon |
|---|---|---|---|---|---|
| 4 | 4 | references by number | 0.959 [0.910, 1.011] | 0.962 [0.913, 1.015] | 1.022 [0.922, 1.133] |
| | | both | 0.932 [0.810, 1.071], 127.5 → 118.2 s | 0.932 [0.834, 1.042] | 1.031 [0.901, 1.180] |
| 2 | 3 | references by number | 0.974 [0.924, 1.026] | 0.973 [0.935, 1.014] | 0.992 [0.896, 1.100] |
| | | both | 0.952 [0.908, 0.998], 181.7 → 172.9 s | 0.943 [0.895, 0.994] | 0.987 [0.810, 1.202] |

- The split is about a sixth of this pipeline at 4 CPUs (22 of 127 s), and finalise nearly two thirds. Finalise's own time moved by more between rounds than the split gives back.
- The pipeline's peak memory is finalise's (12 to 13 GB), so the split's saving does not lower it.
- **These are not release figures.** A release overlaps its stages, spends its time in other proportions and uploads its files.

**Output:** the same files, byte for byte, in every run of a corpus: 1,963 files in 78 runs of the 598 MB (18 of them the control's, below), 104 in 100 runs of the large entities, and the 3,023 published files in 21 whole pipelines.

## Throughput by stage

598 MB (11.07 GB of JSON), medians, JSON MB a second of the stage's CPU, and for the split a second of wall:

| | 4 CPUs: today | both | 2 CPUs: today | both |
|---|--:|--:|--:|--:|
| bz2 decoding | 639 | 648 | 353 | 651 |
| scan and build | 670 | 876 | 627 | 844 |
| encode and write | 435 | 455 | 417 | 453 |
| the split, wall | 540 | 589 | 278 | 374 |

- **References by number** take the scan's CPU from 16.8 to 12.9 s at 4 CPUs. The encoders' falls by about 6%.
- **mibz2 0.5.38** halves the decoder's CPU at 2 CPUs, 28.4 to 14.5 s, and leaves it as it was at 4. That fits 0.5.37's note that its streaming decoder is much faster at 2 and 3 threads. The gain is for a decoder given 2 (or, by that note, 3) threads. Whether CI's runners, 2 cores of 2 threads, are such a case is not known.
- **Its memory cost at 2 CPUs** is a decoder that no longer holds the workers back: with 0.5.35 they wait for it 35 s and the pending window stays empty; with 0.5.38 the window fills. With references by number the split still peaks lower than today's.

## The corpus

The 598 MB are the dump's own blocks (sha256 `153c1627…`), so its snaks have their `datavalue` before their `datatype`: none of the 768,752 in its first 300 MB of JSON has the order that bench 18.0.0 corrected. The large entities are its first 33,220 lines over 22,000 bytes (`7b8d2e1d…`).

## The arms

- **references by number, on and off:** this branch, and master, both on pq-glue c67fc99 (its #23, after 0.4.0) built here with its release profile.
- **mibz2:** each of those with 0.5.35 and 0.5.38 from crates.io.
- **today:** master with pq-glue 0.4.0's wheel from PyPI.
- **A control for the pq-glue build:** 0.4.0 built here against its wheel, and c67fc99 against 0.4.0 built here, 6 rounds each at 4 CPUs: wall 1.022 [0.956, 1.093] and 0.964 [0.900, 1.032]. Neither differs, so pq-glue #23 costs nothing shown to a caller that passes no references by number.

## Checks

On this branch with pq-glue c67fc99, each in an environment of its own:

- `test_repeats`, `test_claims_build`, `test_claims_refs`, `test_claims_from_line`, `test_claims_shared`, `test_claims_numeric`, `test_claims_schema`, `test_claims_explode`, `test_snaks`, `test_split_lines`, `test_terms_from_line`, `test_split_claims`, `test_split_errors`, `test_split_census`, `test_split_bz2_decoder`, `test_split_follow`, `test_fused_close`, `test_fused_terms`, `test_reshape`, `test_sidecar`, `test_sort` and `test_finalise`.
- **Restarts:** `test_group_restart`, `test_overlap_restart`, and `test_schema_evolution`'s killed runs, with its evolved, native, strict, incompatible and concurrent releases.
- With mibz2 0.5.38: `test_split_bz2_decoder`, `test_split_lines`, `test_split_errors` and `test_split_claims`.
- The bench's chunk files come from the Hub, so the tests' chunks were made from this corpus instead.

**An older `src/` on this branch's compiled reshape** takes the text path for every chunk, as its plan does not number the references. The claims are the same. Some refs sidecars then list the same refs in another order. The two always ship together, so this only matters to a test that mixes them.

## Missing

- **A pq-glue release with #23**, and `pyproject.toml` and `uv.lock` moved to it. 0.4.0 cannot write these claims.
- **CI's bench.** The merge rule needs an end-to-end figure improved beyond noise. The pipelines here do not promise one: #252 had a like gain in the split and none shown for a release.

## To repeat

`pipe.sh` and `pipe_ab.sh` run the pipelines, with this container's paths. The split's runs are `scripts/split_account/driver.py`'s, an arm being its `src/` and a directory with its `wikidata_reshape` and `pq_glue`. `ratios.py` and `stages.py` read the runs beside this file, a line a run: S35 is today's stack, M is master and D this branch on pq-glue c67fc99, 35 and 38 the mibz2.
