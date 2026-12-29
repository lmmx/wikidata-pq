---
license: cc0-1.0
language:
- multilingual
source_datasets:
- philippesaade/wikidata
pretty_name: Wikidata Claims Labels
tags:
- wikidata
- knowledge-graph
- multilingual
{{configs}}
---

# Wikidata Claims Labels

Names to join to [wikidata-claims](https://huggingface.co/datasets/permutans/wikidata-claims). If a statement mentions a metre, its quantity can tell you the unit’s URI. To show “metre” beside the amount, look for that URI here in the language you’re using.

These names came from label maps embedded repeatedly in the source claims. The lookup separates the names from the statements, so you can read just the languages you want.

## Files

There’s a folder for each language here. In `{language}/part-{i}-of-{n}.parquet` the rows are sorted by `ref` across the parts, in string order (Q10 before Q2). Readers using Parquet statistics can skip row groups whose range excludes the id you want. Select a subset by language code. The `all` configuration reads across the folders.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `field` | string | The role of the reference, as below |
| `ref` | string | An id or the unit string used in claims |
| `language` | string | The language code of the folder |
| `label` | string | A name in that language |

{{sample}}

## Joining to claims

| Name of | Select this `field` | Match `ref` to |
|---|---|---|
| Property | `property-labels` | `property` |
| Entity used as a value | `labels` | `datavalue.id` |
| Unit | `unit-labels` | `datavalue.unit` |

P31 can be a property in one statement and the value of another. A join on `ref` alone could take both roles. For a quantity, keep the unit string as written, e.g. `http://www.wikidata.org/entity/Q11573`. The bare id `Q11573` is a different key. The dimensionless unit `1` needs no entity label.

Choose a language and a role first. Keep the original property even if there’s no name for it. Distinct labels for the same role and reference can produce more than one match. Here we keep those alternatives.

```python
import polars as pl

claims = pl.scan_parquet("hf://datasets/permutans/wikidata-claims@20260507/all/*.parquet")
names = pl.scan_parquet("hf://datasets/permutans/wikidata-claims_labels@20260507/en/*.parquet")
props = names.filter(pl.col("field") == "property-labels").select(
    pl.col("ref").alias("property"), "label"
)
result = (claims.filter(pl.col("id") == "Q42")
          .select("id", "property", "rank")
          .join(props, on="property", how="left"))
print(result.collect())
```

The same keys apply inside qualifier and reference snaks. The statement’s subject has its own `id` in [wikidata-labels](https://huggingface.co/datasets/permutans/wikidata-labels).

## Loading

For this earlier schema, select the `20260507` tag where it was preserved. The current branch can have a different schema.

With the `datasets` package, request the `en` configuration and stream its train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-claims_labels", "en",
    revision="20260507",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `P31`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-claims_labels@20260507/en/*.parquet")
print(rows.filter(pl.col("ref") == "P31").collect())
```

{{sizes}}

## Languages

{{languages}}

To try a second language, follow the example in [wikidata-labels](https://huggingface.co/datasets/permutans/wikidata-labels), grouping by `field` and `ref` here. If conflicting labels matter, inspect the ties before picking one.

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
