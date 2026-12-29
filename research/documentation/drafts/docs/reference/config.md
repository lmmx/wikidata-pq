# Configuration

Start a fresh process for each set. `config.py` computes paths, table names and most defaults at import. Some choices live elsewhere. For instance the Justfile supplies the overlap worker count, `dump.download` reads the mirror at call time and the Rust decoder selects kernels when constructed.

## Environment variables

The suffixes below all take the prefix **WIKIDATA_**. For instance `WIKIDATA_DUMP_FORMAT=gz just latest-dump` looks for the gzip file. Keep the same format for download and split.

| Input | Default and effect |
|---|---|
| RELEASE | dump date, unset or empty selects the [older copy](../guide/source-copy.md) with a known claims processing failure |
| SCHOLAR | `1` selects scholar and requires a release |
| DUMP_FORMAT | `bz2` or `gz`, default bz2 |
| DUMPS_URL | mirror’s entities directory for the download, default Wikimedia. Listing and checksums still use Wikimedia |
| DUMP_CONNECTIONS | 3, use 1–3 |
| BZ2_DECODER | `native` (mibz2) or explicit `lbzip2` |
| BZ2_THREADS | native worker request, default available physical cores capped at 4, with logical fallback. Use a positive integer |
| BZ2_SIMD | `off` or `0` selects scalar kernels, otherwise detection |
| SPLIT_WRITER_THREADS | 0 uses existing RAYON_NUM_THREADS or the split worker count. Nonzero overrides it in the split |
| SPLIT_CLAIMS, SPLIT_ENTITIES, SPLIT_TERMS | individually `built` by default or `json`. TERMS includes links |
| SPLIT_CLAIMS_MEMORY_GB | 4 GiB, estimate for the claims builder’s budget, no process-wide limit |

| Processing and upload | Default and effect |
|---|---|
| FOLLOW_SPLIT | `1` follows the set manifest. Otherwise require a completed route |
| WORKERS | 6 chunk workers for a normal run |
| OVERLAP_WORKERS | 2 per set, supplied as WORKERS by overlap-release |
| CHUNKS_PER_WORKER | 32, set to 1 for a fresh process per chunk |
| SCHEMA_EVOLUTION | `auto` or `strict` for [new claims fields](process.md#schema-checks) |
| GROUP_SOURCE_GB | main 44.7 × 1.29 / 30, scholar 49.5 × 1.31 / 30, multiplied by 2³⁰ for the [group target](push.md#group-size) |
| GROUP_SINK_ROWS | 10,000,000 rows, batch target for the Polars group sink |
| PUSH_TABLES_AT_ONCE | number of tables by default, minimum 1, limited to those with files |
| KEEP_GROUP_FILES | unset or `0` discards, `1` retains eligible verified files, `auto` requires at least 150 GiB free with them |

| Finalise and publish | Default and effect |
|---|---|
| FINALISE_WORKERS | 6 jobs in a normal pool, subject to per-operation limits |
| FINALISE_MEMORY_GB | unset or 0 uses Linux MemAvailable when available. Decimal GB for heavy jobs with estimates |
| FINALISE_PENDING_UPLOAD_GB | 64 decimal GB of outstanding sorted data before waiting, 0 for synchronous commits |
| FINALISE_COMMITTERS | 2 concurrent tables per committer, minimum 1 |
| FINALISE_CLAIMS_LAST | `1` places claims after the other ordinary tables, still before claims_labels |
| FINALISE_EARLY | `0` disables main push priority and early finalise in overlap-release |
| FINALISE_CROSS_RUN | `0` makes release schedule the three runs serially. With pending uploads disabled there’s no early handoff in main.finalise |
| FINALISE_CROSS_RUN_GB | 32 decimal GB, wait above this backlog in the other active run |
| COMPACT_FILE_BYTES | 524288000 (500 MiB), target overridden in benchmarks |
| COMPACT_COMMIT_MAX_ADDS | 250 additions per batch target, also subject to 2,000 operations |
| CARD_FIGURES_DIR | override directory for metadata and statistics, not rendered cards |
| PREVIOUS_RELEASE | previous tag for [promotion](hub.md) |

## Working directories

Run from the checkout root. `WORK_DIR` is `releases/{release}`, `releases/{release}-scholar` or `.` without a release. The two release sets share the dump and `schema/` under main. Below each working directory look for

| Directory | Contents |
|---|---|
| data | numbered parts, built tables, indexes and manifests |
| state | current chunk steps and stage histories |
| results, audit, quarantine | processed inputs, checks, pruned snaks respectively |
| claims_refs | local reference sidecars |
| staging | files of the group being closed |
| compact/src, compact/out | local inputs and outputs of compaction |
| compact/sort | sort work and output |
| hub | local table copies, which can be removed as work completes |

Templates are relative to the installed source tree, under `docs/dataset_cards/`. Figures default to `docs/releases/{set directory}/` or `docs/` for the older build. See [Dataset cards](cards.md).

## Tables

The `Table` enum covers labels, descriptions, aliases, links, claims, claims_labels and, for releases only, entities. `PARTITION_COLS` uses language for names and claim labels, site for links, a synthetic partition key `all` for claims and entities. The synthetic column isn’t stored.

## Repos and the Hub

`HF_USER` (permutans), `HF_REPO_PRIVATE` (False for creation) and `CLEAN_UP_LOCAL` (True) are code constants. The repo is `{user}/wikidata-{table}` or `{user}/wikidata-scholar-{table}`. `HUB_REVISION` targets `build-{release}` during a release and defaults to main without one.

## Constants

The [sort](sort.md) estimates decoded sizes with nominal 16-byte strings. Its in-memory threshold is 8 GiB and its bucket target 1,792 MiB. Cells use seven characters. The spill buffer target is 4 MiB. The compact row-group target is 128 MiB and the download setting 32 workers. [Prefetch](pull.md) applies only to the older build.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/parallel.py` | `6b913f7247d2f90e06eaec84f111e18e2d0ffa3cc979b5c04ce0225aaec7f240` |
    | `src/wikidata/cross_run.py` | `ac8a997d0bf5b89794fc05f00fbe56c94c04bd07dd64e8bd9cec08e07e8827f2` |
    | `src/wikidata/push/groups.py` | `9cfb56380e7fe947aec56c2159d0ff7340b4e8aa476e3c1c2fc4550d73633576` |
    | `Justfile` | `b043d721a59e7dd9ab8528d59dcb4a0cf169db047f2bfbdf06962f2d7f8163d3` |
