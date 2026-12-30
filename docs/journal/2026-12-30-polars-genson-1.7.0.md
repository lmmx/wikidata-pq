# polars-genson 1.7.0, a neutral upgrade

2026-12-30. Merged as #273, master `46950684`, from the benched head `5113084f`.

polars-genson moves from 1.6.1 to 1.7.0 in `pyproject.toml` and `uv.lock`, and nothing else
does. **No speedup is claimed.** Louis accepted it as a neutral dependency upgrade: the merge
rule asks for an end-to-end gain, and there is none.

## Where the new code runs

1.7.0's gain is in schema inference: a new schema DAG, and the Avro schema written directly
(lmmx/polars-genson#341). Its streamed decoding and in-place reading are off unless an
environment variable is set, and the pipeline sets neither.

| path | inference? |
|---|---|
| the split's claims, terms and entities | no: built in `reshape`, without genson |
| a chunk whose rows fit the stored `.avsc` files | no: decoded against them, in 44 of 44 calls on the bench's 11 chunk files |
| `partitioning.core.write_table` | no: genson's Parquet writer |
| **a chunk with a claims field the schema lacks** (`process.evolve_in_schema`) | **yes** |
| labels, descriptions or aliases that misfit their `.avsc`, on the pipeline's own path | yes |
| `lookup_to_long`'s label maps | yes, but empty at a release |

**The bench's `misfit` section no longer reaches inference.** The coordinate field it adds has
since joined `claims.avsc`, so no part is left as JSON and its process step takes 0.0 CPU-s.
`evolve` is the section that measures inference.

## On CI

[Six jobs](https://github.com/lmmx/wikidata-pq/actions/runs/52657571687), 3 rounds in both
orders. Parity passed, for the sample, the misfit chunk and the new claims field.

| | before | after | change |
|---|---|---|---|
| CPU, end to end | 48.3 s | 48.0 s | within noise |
| wall, end to end | 20.40 s | 20.23 s | within noise |
| a release's stages summed, no transfers, modelled | 3h44m07s | 3h42m21s | within noise |
| the process step finding a new claims field, CPU | 15.30 s | 14.97 s | within noise |
| finalise's peak memory, all processes | 3.116 GB | 3.103 GB | -0.4% ±0.4% |
| `compact._write_file_parallel` | 7.5 s | 7.6 s | **+1.2% ±1.0%** |
| a version 0 claims file written in version 1, CPU | 3.50 s | 3.52 s | **+0.6% ±0.6%** |

The last two are the figures marked worse. `_write_file_parallel` writes through pq-glue and
calls no genson code, so its rise is probably noise. That was not tested further. The release
wall with uploads was not measured.

## Checked locally

- **Outputs:** 143 from the 11 chunk files (60,000 entities), identical by sha256 between the
  two versions. The claims, label lookup, labels, descriptions and aliases were each made
  against the stored schema and again by inference.
- **The claims step with inference forced,** 8 alternating pairs on 4 cores: wall 0.907
  [0.849, 0.970] on r50 (about 20 ms), 1.022 [0.950, 1.099] on s90. A gain on one file and
  none on the other.
- **Suites:** the claims, fused terms, split claims and schema tests pass.
