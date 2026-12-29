# Dataset cards

In the older labels table, 48,736,354 items have an English label. Another 10,020,338 have a default label in `mul` and none in `en`. Would reading the two folders give 58,756,692 rows? Some items have **both** kinds of label, and property rows don’t enter those counts at all. That’s the number of distinct Q ids you could name this way in that edition.

There are two questions here. How many rows would I download? How many different ids could I name? The first can be answered from the files’ metadata. For the second the build reads the ids.

## Inputs

| Input | Where it comes from |
|---|---|
| `docs/dataset_cards/dump/{table}.md` or `scholar/{table}.md` | Handwritten examples and text for one set. The [older edition](../guide/source-copy.md) has templates in `docs/dataset_cards/` itself. |
| `dataset_cards_metadata.json` | File count, bytes and rows by table and key, from compaction and sorting |
| `dataset_cards_stats.json` | Samples and coverage computed by `card_stats` from the local copy |

For a release the JSON files go in `docs/releases/{date}/` or `docs/releases/{date}-scholar/`. For the older edition they’re in `docs/`. `WIKIDATA_CARD_FIGURES_DIR` redirects the two files only. The rendered copies go to `rendered/` under the set’s release directory in docs, or under `docs/dataset_cards/` for the older edition.

## Figures

In `compute_stats` the files under `hub/{table}/{key}/` have to give the same **totals per key** as the metadata. Replacing a file by another with the same byte and row counts can pass this check.

- `SAMPLES` selects ids and keys for labels, descriptions, aliases, links and claims_labels. For instance, main labels looks for Q42 and Q5 in en, fr, de and mul. Each key must exist. Each id must occur somewhere among them. Each combination needn’t occur. The scholarly set has its own choices, including Q1895685 and Q30249683 for labels.
- For the four language tables, `STATS_COLUMN` chooses `id` or, for claims_labels, `ref`. Count ids beginning with Q and P separately. The rest of the string must parse as an unsigned 32-bit number. An array indexed by that number runs up to the largest number seen. A second occurrence sets the same flag. Presence here means a row, even a [null alias](partitioning.md#preparing-each-table). This gives counts for any folder, en, mul and mul without en.
- The cards use the Q counts. The denominator is distinct Q ids in this table across languages. For claims_labels, a unit string like `http://www.wikidata.org/entity/Q11573` doesn’t start with Q. An entity missing from the lookup in every language doesn’t contribute either. Reading a `mul` name where there’s no English name is a choice a reader can make.

`current` compares `inputs_sha256` with a digest of the table’s metadata entry, sample specification, chosen column and prefixes. `update_stats` skips current entries, so even the totals check needn’t run again. Editing a sample string in the output without changing the digest can leave it “current”.

## Rendering

| Token | When the figures are available |
|---|---|
| `{{configs}}` | Quoted names for the key folders and one `all` reading `*/*.parquet`. A physical `all/` doesn’t create a second config. |
| `{{default}}` | `enwiki` for links, `all` for claims, otherwise `en`, falling back to `all` when absent, including for entities |
| `{{key_examples}}` | Three largest keys by bytes, then the first remaining hyphenated key, if any |
| `{{sample}}` | Sample rows in a text block. Non-strings such as badges use JSON. |
| `{{sizes}}` | File, decimal size and row totals. For multiple keys show up to ten by size, then the full list. |
| `{{languages}}` | Q coverage. This section needs `en` and a positive denominator. Only some tables have copy for `mul`. |
| `{{release}}` | Configured dump date for a release |

`render_card` requires exactly one configs token. It checks the names it recognises as placeholders (double braces around a word). For a populated table it rejects missing values and, for sample tables, stale figures. With no metadata for the table, the first upload can have just an `all` config and the date for a release. Other placeholders disappear. The examples may already describe the finished release.

The subset check looks for literal `wikidata-…/key/*` paths and a particular spelling of `load_dataset("permutans/wikidata-…", "key")` against tables in the metadata. It won’t catch a misspelt repo, a path with `@revision` or a valid example for the wrong table. Test the rendered examples against the intended edition.

`just card-stats` updates local figures. `just cards` renders locally. At the end of [finalise](finalise.md), `push_card` compares each README and uploads changed text. It selects the configured build branch if present and the default branch otherwise. A missing branch alone doesn’t tell you whether [promotion](hub.md) finished.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/cards.py` | `418355aefd204427a7fc5c96a3a4b5d3c6f4feb4ea8aa1d7c2b5880ad5c0407a` |
    | `src/wikidata/card_stats.py` | `834d9dbf63af0f09e9ceb1d887d3b4e7893782cb0228a59d3ca4910dc6958596` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/claims_labels.py` | `6690eecdde6abe0a0155c67e40dde6b84c8795a99b13c0fa479b4cfb86aca760` |
    | `src/wikidata/hub.py` | `7cbbddbea5f8ac38245f8e7c36b7bbfd942adeac7e9378de47858817b82111ff` |
