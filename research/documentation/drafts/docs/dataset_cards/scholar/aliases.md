---
license: cc0-1.0
language:
- multilingual
pretty_name: Wikidata Scholarly Aliases
tags:
- wikidata
- knowledge-graph
- multilingual
{{configs}}
---

# Wikidata Scholarly Aliases

Other names of entities in the scholarly set. An id can have several in the same language. For the main name use [wikidata-scholar-labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels).

## Files

There’s a folder for each language here. In `{language}/part-{i}-of-{n}.parquet` the rows are sorted by `id` across the parts, in string order (Q10 before Q2). Readers using Parquet statistics can skip row groups whose range excludes the id you want. Select a subset by language code. The `all` configuration reads across the folders.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `id` | string | Item (`Q…`) or property (`P…`) id |
| `language` | string | Language code, as in the folder name |
| `value` | string | One alias, possibly null |

An explicit empty list for a language can give a row with a null value. An entity with no aliases in any language can have no row here. To count names, check the value as well as the row count.

{{sample}}

## Loading

These examples use the date tag **{{release}}**. Use them once the release has been promoted. If you’re reading a build branch, its files and configurations may still be changing.

With the `datasets` package, request the `en` configuration and stream its train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-scholar-aliases", "en",
    revision="{{release}}",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q1895685`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-aliases@{{release}}/en/*.parquet")
print(rows.filter(pl.col("id") == "Q1895685").collect())
```

{{sizes}}

## Languages

{{languages}}

To keep every alias in a language, keep all its rows. Taking just the first per id would give at most one.

## The wikidata-pq tables

A release has two sets. The scholarly set takes entities with a main “instance of” (P31) statement for a [listed class](https://github.com/lmmx/wikidata-pq/blob/master/src/wikidata/scholarly.py), such as a scholarly article or thesis. The main set takes the remaining entities. The choice applies to the whole entity, without walking a subclass tree.

These are the scholarly tables. For the other set see [wikidata-claims](https://huggingface.co/datasets/permutans/wikidata-claims).

| Dataset | What a row gives you | Folder |
|---|---|---|
| [wikidata-scholar-entities](https://huggingface.co/datasets/permutans/wikidata-scholar-entities) | Type, page and revision | all |
| [wikidata-scholar-labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels) | Name in one language | language |
| [wikidata-scholar-descriptions](https://huggingface.co/datasets/permutans/wikidata-scholar-descriptions) | Short description | language |
| [wikidata-scholar-aliases](https://huggingface.co/datasets/permutans/wikidata-scholar-aliases) | One alternative name | language |
| [wikidata-scholar-links](https://huggingface.co/datasets/permutans/wikidata-scholar-links) | Sitelink title and badges | site |
| [wikidata-scholar-claims](https://huggingface.co/datasets/permutans/wikidata-scholar-claims) | Statement with its context | all |
| [wikidata-scholar-claims_labels](https://huggingface.co/datasets/permutans/wikidata-scholar-claims_labels) | Name for a reference in claims, by role | language |

## Releases

This build uses the [Wikidata dump of {{release}}](https://dumps.wikimedia.org/wikidatawiki/entities/{{release}}/). Publication updates repos one at a time. Choose the same available tag across tables. The default branch can move.

## Source and license

Built by [wikidata-pq](https://github.com/lmmx/wikidata-pq) from the Wikidata JSON dump at
[dumps.wikimedia.org](https://dumps.wikimedia.org/wikidatawiki/entities/). Wikidata is released
under [CC0](https://creativecommons.org/publicdomain/zero/1.0/), and so are these tables.
