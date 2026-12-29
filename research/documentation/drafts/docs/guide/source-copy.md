# The philippesaade build

Before we took the dumps apart ourselves we started from
[philippesaade/wikidata](https://huggingface.co/datasets/philippesaade/wikidata).
The 27 September 2026 listing in `scripts/source_size/chunk_totals.csv` comes to 7,449 files, 959.2 GB. That’s the Parquet **input** to this build.

This copy of the 7 May 2026 dump already had one row per entity. We could take the labels, descriptions, aliases, sitelinks and claims from its JSON columns. A property used in thousands of statements could bring along the same translations thousands of times. That’s why this build extracts the names into `claims_labels` while processing each chunk.

The copy lacked the scholarly coverage and some fields available from the dump, including the entity’s own page and revision fields, statement ids and sitelink badges. The six tables here have no `entities`. To compare dates, check the schemas as well as the counts. A previous tag such as `20260507` depends on what was on main when [promotion](../reference/hub.md) first preserved it.

## Reading the earlier tables

Choose a date tag that exists for the tables you need. The [claims schema](../reference/process.md#claims) differs in particular. A reference contained the list of property groups directly. A dump release wraps the groups in a record, under `snaks`. An older file won’t acquire that extra level by selecting a different language.

## What the older recipes still do

**Don’t use this revision for a fresh build from the older source.** The mode is still selectable. Processing the older claims schema can fail even on a statement with no coordinates and no references. The coordinate normaliser tries to read the reference list as a record. Writing refs separately makes the same assumption. See [Processing](../reference/process.md#the-older-reference-layout).

With `WIKIDATA_RELEASE` and `WIKIDATA_SCHOLAR` unset, the working directories (`state/`, `data/`, `results/`, `audit/`, `staging/`, `compact/`, `hub/`) are at the repository root. The source listing and download do **not** pin that historical snapshot. See [Pull](../reference/pull.md) before relying on prefetch or an existing local file.

| Recipe | Intended work |
|---|---|
| `just run` | Pull, process, partition, upload groups, then call finalise itself. |
| `just finalise` | Compact, sort, update figures and push cards. |
| `just download` | Request a local snapshot of each target repo under `hub/`. |
| `just card-stats` | Update local figures using the available files and metadata. |
| `just cards` | Render local cards. |

**Both run and finalise can write directly to main.** The default targets share names with a release’s main set. There’s no build branch or separate promotion step to catch a wrong destination.
