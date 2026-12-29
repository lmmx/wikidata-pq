---
license: cc0-1.0
language:
- multilingual
pretty_name: Wikidata Entities
tags:
- wikidata
- knowledge-graph
{{configs}}
---

# Wikidata Entities

One row per entity in the main set. To find the page revision for an item, start here. An item can have an entity row even when it has no English label.

## Files

The files are `all/part-{i}-of-{n}.parquet`, sorted across parts by `id` in string order. Q10 comes before Q2. A reader using Parquet statistics can skip row groups whose range excludes the id you want.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `id` | string | The item (`Q…`) or property (`P…`) |
| `type` | string | `item` or `property` |
| `datatype` | string | A property's value type (`wikibase-item`, `external-id`, `time`, ...), null for an item |
| `ns` | Int64 | Page namespace, e.g. 0 for items, 120 for properties |
| `title` | string | Wikidata page title, e.g. `Q42` or `Property:P31` |
| `pageid` | Int64 | Its page's id on wikidata.org |
| `lastrevid` | Int64 | The page revision the dump has |
| `modified` | string | When that revision was made (ISO 8601, UTC) |

A null `datatype` is expected on an item. Dropping any row with a null would lose those items. Use `lastrevid` to compare revisions. A later edit can leave a particular value unchanged.

## Loading

These examples use the date tag **{{release}}**. Use them once the release has been promoted. If you’re reading a build branch, its files and configurations may still be changing.

With the `datasets` package, request the sole configuration and stream the train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-entities", "all",
    revision="{{release}}",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q42`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-entities@{{release}}/all/*.parquet")
print(rows.filter(pl.col("id") == "Q42").collect())
```

{{sizes}}

## The wikidata-pq tables

A release has two sets. The scholarly set takes entities with a main “instance of” (P31) statement for a [listed class](https://github.com/lmmx/wikidata-pq/blob/master/src/wikidata/scholarly.py), such as a scholarly article or thesis. The main set takes the remaining entities. The choice applies to the whole entity, without walking a subclass tree.

These are the main tables. For the other set see [wikidata-scholar-claims](https://huggingface.co/datasets/permutans/wikidata-scholar-claims).

| Dataset | What a row gives you | Folder |
|---|---|---|
| [wikidata-entities](https://huggingface.co/datasets/permutans/wikidata-entities) | Type, page and revision | all |
| [wikidata-labels](https://huggingface.co/datasets/permutans/wikidata-labels) | Name in one language | language |
| [wikidata-descriptions](https://huggingface.co/datasets/permutans/wikidata-descriptions) | Short description | language |
| [wikidata-aliases](https://huggingface.co/datasets/permutans/wikidata-aliases) | One alternative name | language |
| [wikidata-links](https://huggingface.co/datasets/permutans/wikidata-links) | Sitelink title and badges | site |
| [wikidata-claims](https://huggingface.co/datasets/permutans/wikidata-claims) | Statement with its context | all |
| [wikidata-claims_labels](https://huggingface.co/datasets/permutans/wikidata-claims_labels) | Name for a reference in claims, by role | language |

## Releases

This build uses the [Wikidata dump of {{release}}](https://dumps.wikimedia.org/wikidatawiki/entities/{{release}}/). Publication updates repos one at a time. Choose the same available tag across tables. The default branch can move.

The earlier six-table build has no entities table.

## Source and license

Built by [wikidata-pq](https://github.com/lmmx/wikidata-pq) from the Wikidata JSON dump at
[dumps.wikimedia.org](https://dumps.wikimedia.org/wikidatawiki/entities/). Wikidata is released
under [CC0](https://creativecommons.org/publicdomain/zero/1.0/), and so are these tables.
