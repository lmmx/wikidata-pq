# Scripts

Use the [project environment](../guide/setup.md) in the repository root. A test taking `CHUNK.parquet` may need the **JSON columns**, even though the [ordinary split](dump.md#what-is-in-a-chunk) can leave just the id in that file. Keep experiments in a disposable checkout with their own inputs, state and card figures.

## For a release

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

Two qualifications to those tests matter when you change the checkout or the inputs.

* With `just` installed, the two `test_finalise_*.py` tests of early and cross-run finalise copy the Justfile into a temporary directory for their recipe checks. The Justfile imports `.just/submit.just`. Without that file the recipe checks can stop at the import. Without `just` they’re skipped.
* `test_group_rule.py` varies group size and checks the final files. The bench also derives a file target from the mean size of a group’s claims. A different target can give different part counts with the same ordered rows. See [the compute benchmark](https://github.com/lmmx/wikidata-pq/blob/master/bench/full/README.md).

## Stored schemas

`scripts/avro_schemas.py` rewrites files under `src/wikidata/schemas/`. Use a disposable source checkout with the release code and environment you mean to test. With `WIKIDATA_RELEASE` set, the script takes chunk filenames. It reads `id` with each of `claims`, `labels`, `descriptions` and `aliases` as JSON columns in turn, concatenating that input across the files. A built part that’s already missing a column won’t do. Check every input first. Failure on descriptions can leave new claims and labels schemas in place.

`--complete` alone rewrites the stored `claims.avsc` against the target schema without reading chunks. It can add missing fields and give a type to a null-only entry. It deliberately skips a missing promoted integer variant alongside a float variant to preserve how the decoder assigns existing integers. Compare the files and run the claims schema tests. This is separate from [accepting a proposal in a live release](process.md#schema-checks).

## Earlier investigations

* `p31_survey.py --data DIR --missing FILE` needs a Parquet list of missing ids and source chunks with claims JSON. It matches a particular key order, counts repeated statements, can reuse its output and can query Wikidata for class names. The release uses a [stored list](dump.md#scholarly-works). See the [worked examples](https://github.com/lmmx/wikidata-pq/blob/master/scripts/README.md#which-classes-were-missing).
* `bench_workers.py` assumes an earlier split and run loop. Don’t use it for a current trial. See [Tuning](../guide/tuning.md).
* `refs_bench.py FILE [METHOD ...]` compares ways of reading claim references.

## For the philippesaade build

* `eta.py` uses the older build’s audit times and archived sizes. `profile_chunk.py [N]` copies a downloaded source chunk into scratch and profiles processing. Check configured paths such as quarantine too.
* [The old language examples](https://github.com/lmmx/wikidata-pq/blob/master/scripts/blog/avoiding-cartesian-blog/README.md) start with label lists inside claims. A dump release stores statements once and builds the [label lookup](claims-labels.md) separately.
* `scripts/source_size/` holds two different listings. The old plots, `calculate_chunk_sizes.py`, `plot_file_sizes*.py`, `plot_language_hist*.py`, `check_transforms.py`, `debug_claims*.py` and `test_partitioning.py` belong to particular layouts and local files. The last looks for `chunk_0-00400-of-00546.parquet` under each `results/{table}`. Missing files are skipped even when it prints “All tables processed successfully!”. With files it exercises the [standalone partition helpers](partitioning.md#writing-partitions) on every table. For a claims file with a null column in every row this can leave no output directory to inspect.

!!! warning "Two scripts that change published data"
    `rebuild_entities.py` was a repair for 20260928. It relies on the old route log and group manifests. Its build step rewrites local state, its Hub step can remove data and its promote step can move a tag. `reset_run.py` can delete **whole repositories** and local state, results, staging, audit and quarantine. It doesn’t clear every working directory. Neither is a way to retry an ordinary failure.

## Elsewhere in the repository

See `demos/` and the repository README for analyses, `sae/` for the external identifier model, `space/` for its browser and `bench/` for the measurement harness. For the memory traces, failure logs and old comparisons see [Reading the debugging runs](https://github.com/lmmx/wikidata-pq/blob/master/misc/README.md).

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `scripts/release_eta.py` | `d0ec6736889d74d2613f4c8569899a01f390562f4303fdd6088563100e22ea39` |
    | `scripts/bench_workers.py` | `047a54fbe5dbcb0362af03da15dc709b5a2e9ab934d3734cc13eef56f0bd3f62` |
    | `scripts/test_pool.py` | `0217095b24ecbce76f54f474db631a1d03e456b51f84766c8d59faacc8e6c7a1` |
    | `scripts/p31_survey.py` | `11d4dcabace715b57cd03e84b59b57565a8748dda28c153be3f52ded781c7997` |
    | `scripts/eta.py` | `9d588f9d79badfcefec26b6fac58fa50ea384ec65ed5009ff9980c2e8a72fe41` |
    | `scripts/profile_chunk.py` | `4cde89eb670958ce44e7accbe4f7b1e9a662eea52e3ac777ce17a936073d74c1` |
    | `scripts/reset_run.py` | `7f415f4e19a9b2be8278fb991a07ea5f41ce470cf7982c46c129346117300a28` |
    | `scripts/avro_schemas.py` | `30fd1ba91aa75fab6ad717e6caf7491a0bbd64f514e763478b166be6c078b838` |
    | `scripts/test_claims_schema.py` | `cc230407876598fbd50dc4d18e5f07a25689e24ed6846e4a85e9348ab4433b29` |
    | `scripts/test_schema_evolution.py` | `2fddf96c15ffd04b21b7db3a8970223f797b66a84f01cde64e0218c04a0ffff8` |
    | `scripts/debugging/profile_chunk.py` | `2a20dbbfa02c9dbb250dfe94f5eac8abe83d1067513716e73e0cd0d9a7217d7b` |
    | `scripts/check_page_index.py` | `3f1b71913a30dc19637496c07c875be0fe61eb916d2bc726012019928a26dc9f` |
    | `scripts/hub_audit.py` | `9e2a6f6354dc534f6ffc1a224f4c09efa402fe39d322e0db8a39cd69f5dd2c91` |
    | `scripts/rebuild_entities.py` | `c0193e068de3ed041fa2467c4717c4ed16536f6716d87be96cd99e94872333c8` |
    | `scripts/refs_bench.py` | `d0165bbeac9bdd8b1ba00d2baececef022fa7ddf701772d0e44fa423431fd60b` |
    | `scripts/test_group_rule.py` | `55b7d298f85451b01e3fec298a62f52ae91635b3bdb25d69db13c92834be11d4` |
    | `scripts/test_finalise_early.py` | `49f2d95adb87ecd0fc684c518f0b2905ed58be2f913827a9ade37dd60ba8ab2c` |
    | `scripts/test_finalise_cross_run.py` | `a9fd6dfc204ead79c443f03100622c731171cfd717ca1458dc73c24f0cc97d68` |
    | `scripts/test_overlap_restart.py` | `057880763e197fe4e81d3ae6f8cf3b7334a5b9f00335c1c4f01d2ba1e72a7c6a` |
    | `scripts/test_partitioning.py` | `728e09b7db01e3ab0c64f41fbfd398c7b1a8d42f8fcfb322bb4d7f827c1a51a8` |
    | `bench/pipeline.py` | `d639f27251a0ab4283eafdcfef6c92f6728d780714e9a8451f8ff00e2b62cca0` |
