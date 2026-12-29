---
license: cc0-1.0
language:
- multilingual
source_datasets:
- permutans/wikidata-claims
- permutans/wikidata-labels
- permutans/wikidata-descriptions
- permutans/wikidata-links
- permutans/wikidata-aliases
pretty_name: Wikidata External ID Matryoshka SAE Features
tags:
- wikidata
- knowledge-graph
- sparse-autoencoder
configs:
- config_name: items
  data_files: v0/items.parquet
  default: true
- config_name: features
  data_files: v0/features.parquet
- config_name: postings
  data_files: v0/postings.parquet
- config_name: names
  data_files: v0/names.parquet
- config_name: classes
  data_files: v0/classes.parquet
- config_name: members
  data_files: v0/members.parquet
---

# Wikidata External ID Matryoshka SAE Features

Which items have identifiers from the same kinds of catalogues? The model sees which external identifier properties are present. It doesn’t see the values, the item’s name or its “instance of” statements. A feature might give large weights to MathWorld, nLab and ProofWiki. It might also describe a single widely used identifier. Explore what items have in common, including gaps and biases in how Wikidata links to these sources.

The named configurations above read **v0**. Each run in `runs.json` has a separate folder. Use one folder throughout a query. Features with the same number in two runs can mean different things.

## Files

These counts come from the [v0](https://github.com/lmmx/wikidata-pq/blob/master/sae/output/v0/publish.stdout) and [v1](https://github.com/lmmx/wikidata-pq/blob/master/sae/output/v1/publish.stdout) publication logs and the [input log](https://github.com/lmmx/wikidata-pq/blob/master/sae/output/id_sets.stdout).

| File | v0 rows | v1 rows | What to look up |
|---|---:|---:|---|
| items.parquet | 31,682,565 | 31,887,664 | A subject’s code by string id |
| features.parquet | 4,096 | 4,096 | One decoder row’s description |
| postings.parquet | 98,172,844 | 121,604,674 | Coded Q ids by feature |
| names.parquet | 66,013,180 | 66,013,180 | 53,578,070 label rows plus 12,435,110 alias rows per run |
| classes.parquet | 117,919 | 119,385 | Kinds used by codes and classes above them |
| members.parquet | 36,176,463 | 36,462,510 | Direct instance and subclass links |
| id_properties.parquet | 7,752 | 7,752 | Input column numbers |

`model/` holds `ae.pt` and `config.json`. The publisher also copies `run.json` there if present. The six files it writes directly use Zstandard (level 9 by default) and version 2 data pages. It copies `id_properties.parquet` separately.

## Schema

The following describes the [writer](https://github.com/lmmx/wikidata-pq/blob/master/sae/publish.py). The files have different keys. Rows in items use string order (Q10 before Q2). Within each feature, postings use **numeric** Q order (2 before 10). A Parquet reader can skip row groups by statistics. A group can contain several ids or features, and a large feature can span several groups.

### items

| Column | Type | Meaning |
|---|---|---|
| `id` | string | Coded subject. Can include P ids. |
| `label` | string | First available label, possibly null. See names below. |
| `kinds` | list[uint32] | Direct Q-valued P31 classes as Q numbers. If absent, use available P279 parents for a Q subject. Can be null. |
| `is_class` | bool | True if that fallback was used. This isn’t a test of whether the subject is a class. |
| `features` | list[uint16] | Active feature indices, by decreasing weight |
| `activations` | list[float32] | Encoder activations in the same order |
| `weights` | list[float32] | Activation times idf |
| `norm` | float32 | Euclidean length of the weight vector |

### features

| Column | Type | Meaning |
|---|---|---|
| `feature` | uint16 | Index in this run |
| `group` | uint8 | 0 to 3 in these runs, adding 64, 192, 768 and 3,072 features respectively |
| `label` | string | Names of the three highest-weight decoder properties |
| `properties`, `weights` | list[string], list[float64] | Ten largest decoder entries by name and coefficient. These weights describe the feature, unlike the per-subject weights in items. |
| `items`, `sets` | int64 | Counts active on this feature, by subject occurrence and by distinct input set |
| `parent`, `parent_label`, `parent_share` | int64, string, float64 | An earlier-group feature most often active alongside this one and the fraction of this feature’s subjects also active there. Null for group 0 or an inactive feature. |
| `children` | uint32 | Number of active features choosing this one as parent |
| `examples` | list[string] | Up to five examples with the feature among their top three **activations**, selected by local Wikipedia links |
| `idf` | float64 | Natural log of code row count divided by `items`, null for an inactive feature |
| `strongest` | list[string] | Up to 40 Q ids with largest weights among the retained postings |

### postings

| Column | Type | Meaning |
|---|---|---|
| `feature` | uint16 | Feature index |
| `id` | uint32 | Numeric part of a Q id |
| `unit16` | uint16 | Weight divided by the subject’s norm, scaled by 65,535, rounded and clipped to 0–65,535 |
| `kinds` | list[uint32] | As in items |

By default the writer keeps all Q postings. A publisher can limit them per feature with `--postings`. It selects by weight before sorting by Q number. A limit applied **after** reading the first rows of a feature gives you small Q numbers.

### names

| Column | Type | Meaning |
|---|---|---|
| `key` | string | Lowercase alias if present, otherwise lowercase label. Sorted for prefix lookup. |
| `label` | string | Chosen label |
| `alias` | string | Null on label rows, otherwise an en or mul alias |
| `id` | string | Subject |
| `description` | string | English description if present |
| `wikipedias` | uint16 | Number of matching local Wikipedia site rows |
| `coded` | bool | An items row was found for this id |

For subjects with a non-deprecated external-id statement, the writer tries labels in en, mul, de, fr, es, it, pt, nl, sv, pl, ru, ja, zh, then other available languages in code order. Subjects without a label have no name row. Aliases are deduplicated per id in lowercase, omitting ones equal to the chosen label after lowercasing. A search can find a labelled subject with no code. An id lookup can find a coded subject with no label.

### classes

| File | Column | Type | Meaning |
|---|---|---|---|
| classes | `class` | uint32 | Numeric Q id |
| classes | `label` | string | en, then mul, possibly null |
| classes | `parents` | list[uint32] | Direct P279 parents if present |
| classes | `items` | uint32 | Count assigned this kind directly, including the parent fallback |

### members

| File | Column | Type | Meaning |
|---|---|---|---|
| members | `class` | uint32 | Direct class or superclass |
| members | `id` | uint32 | Coded member’s Q number. Discard nulls before constructing Q ids. |
| members | `subclass` | bool | True for P279, false for P31. A matching P31 pair takes precedence. |

Deprecated statements are excluded. Members includes direct P279 links even for subjects with P31. Classes starts from the **selected kinds** and follows parents upwards. These scopes can differ. A P subject with a Q-valued P31 can contribute a null numeric member. Count direct kinds and direct links separately.

### id_properties

`index` (uint16, zero based) identifies the input column for `property` (string). `name` (string) is its en or mul label when available. `items` (uint32) is the sum of per-file subject counts before the minimum set-size filter.

## Queries

Use DuckDB in a local checkout of the data, with `v0/` under the working directory. For a remote reader with Hugging Face support, the corresponding root is `hf://datasets/permutans/wikidata-id-matryoshka-sae-features/`. These examples use the tables directly. Change both the folder and seed as needed.

```sql
WITH code AS (
  SELECT id, label, unnest(features) AS feature, unnest(weights) AS weight
  FROM 'v0/items.parquet'
  WHERE id = 'Q846780'
)
SELECT c.id, c.label, f.feature, f."group", f.label AS feature_label, c.weight
FROM code c JOIN 'v0/features.parquet' f USING (feature)
ORDER BY c.weight DESC, f.feature;
```

To compare full codes you can read items alone. This scans the codes and expands their lists. Allow for the cost on a whole run. The result includes other Q ids sharing at least one feature, ranked by the cosine of the full weight vectors. The examples assume one code row per id. Check first if the subjects can straddle source files.

```sql
WITH vectors AS (
  SELECT id, unnest(features) AS feature,
         unnest(weights)::DOUBLE / norm AS u
  FROM 'v0/items.parquet'
  WHERE starts_with(id, 'Q') AND norm > 0
), seed AS (SELECT * FROM vectors WHERE id = 'Q846780')
SELECT v.id, sum(v.u * s.u) AS similarity
FROM vectors v JOIN seed s USING (feature)
WHERE v.id <> s.id
GROUP BY v.id
ORDER BY similarity DESC, v.id
LIMIT 20;
```

For a smaller join, try the postings for just the seed’s eight heaviest features. The writer uses `BYTE_STREAM_SPLIT` for the integer `unit16`. DuckDB 1.5.5 can reject that column in a native Parquet scan. Here PyArrow reads the postings and DuckDB does the join. Run this in Python from the same local directory.

```python
import duckdb
import pyarrow.dataset as ds

con = duckdb.connect()
con.register("postings", ds.dataset("v0/postings.parquet", format="parquet"))
rows = con.execute("""
    WITH code AS (
      SELECT unnest(features) AS feature, unnest(weights) AS weight, norm
      FROM 'v0/items.parquet'
      WHERE id = 'Q846780' AND norm > 0
    ), seed AS (
      SELECT * FROM code ORDER BY weight DESC, feature LIMIT 8
    )
    SELECT 'Q' || p.id AS id,
           sum((p.unit16 / 65535.0) * s.weight) / any_value(s.norm) AS similarity
    FROM postings p JOIN seed s USING (feature)
    WHERE p.id <> 846780
    GROUP BY p.id
    ORDER BY similarity DESC, p.id
    LIMIT 20
""").fetchall()
print(rows)
```

Use the same Q number for the seed and the exclusion. The postings score counts only shared features among those eight. Both norms still use the full vectors. Removing `LIMIT 8` includes all seed features but leaves rounding and any cap on the stored postings.

If two subjects have the same weights, say 4 and 3, their full cosine is 1. Keep only the first term and divide by the two full lengths of 5. Now you get 16/25, about 0.64. A score below 1 needn’t even mean the codes differ.

## Space

The [Space](https://huggingface.co/spaces/permutans/wikidata-id-features) uses hyparquet and a related calculation with up to 16 seed features on at most 250,000 subjects each. The Python demo instead scores full codes after selecting candidates.

## How it was made

[The scripts](https://github.com/lmmx/wikidata-pq/tree/master/sae) take the presence of non-deprecated `external-id` properties from [claims](https://huggingface.co/datasets/permutans/wikidata-claims). Presence alone doesn’t validate the identifier. The recorded runs retained properties counted on at least 50 subjects, then sets with at least two such properties. This gave 31,907,221 subject occurrences in 4,007,832 distinct sets. Counting and grouping are per claims file before adding the set counts. A subject split across files can yield partial sets and duplicate or missing codes. The current [claims plan](https://github.com/lmmx/wikidata-pq/blob/master/docs/reference/sort.md#checks) keeps a subject together at the default settings. Check file boundaries on other inputs. This is a condition of the counting method. The reports don’t measure how often it mattered in these runs.

Training reconstructs the input using nested prefixes of 64, 256, 1,024 and 4,096 features. A later feature can share only some of its subjects with its chosen parent. During training `k = 8` is a batch budget per row on average. Export applies a threshold. Even an eligible set can have no active features, as happened for 5,803 distinct sets in v0 and 2,422 in v1.

The runs sampled sets with replacement in proportion to their counts raised to 0.5 and 0.75 respectively, targeting 100 million and 200 million draws. On separately weighted draws of held-out sets, reported recall at set size was 0.958 and 0.976. For a set of size n, count how many of its properties appear in the top n reconstructed entries. Sum those hits over the draws and divide by the sum of their sizes. These results describe different sampling distributions. See the [run comparison](https://github.com/lmmx/wikidata-pq/tree/master/sae#reading-the-runs) for the training metrics and limitations.

## Limitations

Two subjects whose identifiers come from the same catalogues give the model the same input even if the values have nothing in common. Conversely, a missing catalogue can change a code. The input thresholds and export threshold can leave a subject out altogether. A close match describes the available records. Use the original statements to check a proposed connection.
