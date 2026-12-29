---
license: cc0-1.0
language:
- multilingual
source_datasets:
- philippesaade/wikidata
pretty_name: Wikidata Descriptions
tags:
- wikidata
- knowledge-graph
- multilingual
{{configs}}
---

# Wikidata Descriptions

Short descriptions of entities from the earlier Parquet copy. A row gives the description entered for one id in one language. An entity with no description here has no row.

## Files

There’s a folder for each language here. In `{language}/part-{i}-of-{n}.parquet` the rows are sorted by `id` across the parts, in string order (Q10 before Q2). Readers using Parquet statistics can skip row groups whose range excludes the id you want. Select a subset by language code. The `all` configuration reads across the folders.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `id` | string | Item (`Q…`) or property (`P…`) id |
| `language` | string | Language code, as in the folder name |
| `value` | string | The description |

{{sample}}

## Loading

For this earlier schema, select the `20260507` tag where it was preserved. The current branch can have a different schema.

With the `datasets` package, request the `en` configuration and stream its train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-descriptions", "en",
    revision="20260507",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q42`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-descriptions@20260507/en/*.parquet")
print(rows.filter(pl.col("id") == "Q42").collect())
```

{{sizes}}

## Languages

{{languages}}

To supply a second choice yourself, try another available description language. A default label in `mul` doesn’t supply a description.

## The wikidata-pq tables

These six tables come from the same earlier source.

| Dataset | What a row gives you | Folder |
|---|---|---|
| [wikidata-labels](https://huggingface.co/datasets/permutans/wikidata-labels) | Name in one language | language |
| [wikidata-descriptions](https://huggingface.co/datasets/permutans/wikidata-descriptions) | Short description | language |
| [wikidata-aliases](https://huggingface.co/datasets/permutans/wikidata-aliases) | One alternative name | language |
| [wikidata-links](https://huggingface.co/datasets/permutans/wikidata-links) | Sitelink title | site |
| [wikidata-claims](https://huggingface.co/datasets/permutans/wikidata-claims) | Statement with its context | all |
| [wikidata-claims_labels](https://huggingface.co/datasets/permutans/wikidata-claims_labels) | Name for a reference in claims, by role | language |

## Source and license

Built by [wikidata-pq](https://github.com/lmmx/wikidata-pq) from [philippesaade/wikidata](https://huggingface.co/datasets/philippesaade/wikidata), a
Parquet copy of the Wikidata dump with one JSON-valued row per item or property, by Jonathan Fraine
and Philippe Saadé at Wikimedia Deutschland. Wikidata is released under
[CC0](https://creativecommons.org/publicdomain/zero/1.0/), and so are these tables.
