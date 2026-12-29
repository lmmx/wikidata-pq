# Scripts

Use the [project environment](../guide/setup.md) in the repository root. A test taking `CHUNK.parquet` may need the **JSON columns**, even though the [ordinary split](dump.md#what-is-in-a-chunk) can leave just the id in that file. Keep experiments in a disposable checkout with their own inputs, state and card figures.

## Inspecting a release

* `python scripts/release_eta.py RELEASE [MINUTES]` reads up to the first unfinished step in a fixed order. It can ask the Hub for a total. See [what the marks mean](../guide/monitoring.md#progress-and-time-left).
* `python scripts/check_page_index.py FILE_OR_DIR... [--levels] [--json]` checks local Parquet pages marked all null. A list can give several values to a row, so a page with as many nulls as rows can still hold values. The script uses the histogram of definition levels or decodes the levels when needed. `--levels` asks it to decode even with a histogram. Exit 1 for a wrongly marked page, 2 for unread or unknown in the absence of a known wrong page. Files without page indexes don’t get that test. See [the investigation](https://github.com/lmmx/wikidata-pq/blob/d5caf13671d814c1be3dd74d2c0fdb9e8a0e8f72/docs/journal/2026-12-24-page-index-null-pages.md).
* `scripts/hub_audit.py [RELEASE]` reads Hub branches, tags and footers and compares part numbering and local metadata. The entity comparison sums the old `data/route.jsonl`. A current split can route everything into `manifest.split.jsonl`, leaving an empty route log. Compare the two sets’ **numbered manifests** before interpreting “ENTITIES SHORT”. The summary can print PROBLEM without a failure exit.

## Testing in scratch space

The following names are under `scripts/`. Module docstrings give inputs, injection points and sample sizes. A local stand-in can compare filenames, bytes and stages after a restart. It can’t reproduce a service’s availability or commit semantics.

| What to check | Tests and inputs |
|---|---|
| Reshape, fallback and snaks | `test_reshape.py`, `test_repeats.py`, `test_terms_from_line.py`, `test_snaks.py`, `test_claims_from_line.py`, `test_claims_build.py`, `test_claims_numeric.py`, `test_claims_schema.py`, `test_claims_shared.py` |
| Following a download, decoding and boundaries | `test_split_follow.py SLICE.json.bz2 [BYTES_PER_SECOND]` uses a local range server. See also `test_split_bz2_decoder.py`, `test_split_lines.py`, `test_split_census.py` and `test_split_errors.py`. |
| Built tables and schema changes | `test_fused_terms.py`, `test_split_claims.py`, `test_claims_explode.py`, `test_fused_close.py` (two or more chunks), `test_schema_algebra.py`, `test_schema_evolution.py MAIN.parquet SCHOLAR.parquet` |
| Audit records, grouping and upload | `test_page_index.py`, `test_sidecar.py`, `test_pool.py`, `test_merge.py`, `test_group_rule.py`, `test_group_restart.py`, `test_push_at_once.py`, `test_keep_groups.py` |
| Damage in transit between stages | `test_split_damage.py CHUNK.parquet ...` checks missing, short and changed files. `test_handover.py CHUNK.parquet ...` checks changes after pull, close or merge and reconstruction. |
| Order, restart and finalise | `test_sort.py [KEY_DIR] [ROWS]` and `test_finalise.py [KEY_DIR] [ROWS]` need a populated claims key. Include outliers and enough rows for direct reads, spills and multi-row-group files. Also `test_claims_refs.py` and `test_finalise_overlap.py`. |
| Work spanning the two sets | `test_overlap_restart.py`, `test_finalise_early.py`, `test_finalise_cross_run.py` take chunk paths, then optional stop points. |
| Benchmark records | `test_bench_history.py` exercises the generator. See [Benchmark history](../guide/bench-history.md). |

## Earlier investigations

* `p31_survey.py --data DIR --missing FILE` needs a Parquet list of missing ids and source chunks with claims JSON. It matches a particular key order, can reuse its output and can query Wikidata for class names. The release uses a [stored list](dump.md#scholarly-works).
* `bench_workers.py` assumes an earlier split and run loop. Don’t use it for a current trial. See [Tuning](../guide/tuning.md).
* `refs_bench.py FILE [METHOD ...]` compares ways of reading claim references. `eta.py` uses the older build’s audit times and archived sizes. `profile_chunk.py [N]` copies a downloaded source chunk into scratch and profiles processing. Check configured paths such as quarantine too.
* `scripts/source_size/` holds two different listings. The old plots, `calculate_chunk_sizes.py`, `plot_file_sizes*.py`, `plot_language_hist*.py`, `check_transforms.py`, `debug_claims*.py` and `test_partitioning.py` belong to particular layouts and local files. The last even looks for a multipart source name.

!!! warning "Two scripts that change published data"
    `rebuild_entities.py` was a repair for 20260928. It relies on the old route log and group manifests. Its build step rewrites local state, its Hub step can remove data and its promote step can move a tag. `reset_run.py` can delete **whole repositories** and local state, results, staging, audit and quarantine. It doesn’t clear every working directory. Neither is a way to retry an ordinary failure.

## Elsewhere in the repository

See `demos/` and the repository README for analyses, `sae/` for the external identifier model, `space/` for its browser and `bench/` for the measurement harness. Earlier logs and debugging tools are in `misc/`.
