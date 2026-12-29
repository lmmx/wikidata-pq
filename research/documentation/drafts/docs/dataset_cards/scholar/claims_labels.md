---
license: cc0-1.0
language:
- multilingual
pretty_name: Wikidata Scholarly Claims Labels
tags:
- wikidata
- knowledge-graph
- multilingual
{{configs}}
---

# Wikidata Scholarly Claims Labels

Names to join to [wikidata-scholar-claims](https://huggingface.co/datasets/permutans/wikidata-scholar-claims). If a statement mentions a metre, its quantity can tell you the unit’s URI. To show “metre” beside the amount, look for that URI here in the language you’re using.

This lookup starts with the properties, entity values and entity units mentioned in [wikidata-scholar-claims](https://huggingface.co/datasets/permutans/wikidata-scholar-claims), including qualifiers and reference snaks. Their names can come from **either** set’s labels. A reference with no matching label in a language has no row for that language.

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

claims = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-claims@{{release}}/all/*.parquet")
names = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-claims_labels@{{release}}/en/*.parquet")
props = names.filter(pl.col("field") == "property-labels").select(
    pl.col("ref").alias("property"), "label"
)
result = (claims.filter(pl.col("id") == "Q1895685")
          .select("id", "property", "rank")
          .join(props, on="property", how="left"))
print(result.collect())
```

The same keys apply inside qualifier and reference snaks. The statement’s subject has its own `id` in [wikidata-scholar-labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels).

## Loading

These examples use the date tag **{{release}}**. Use them once the release has been promoted. If you’re reading a build branch, its files and configurations may still be changing.

With the `datasets` package, request the `en` configuration and stream its train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-scholar-claims_labels", "en",
    revision="{{release}}",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `P31`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-claims_labels@{{release}}/en/*.parquet")
print(rows.filter(pl.col("ref") == "P31").collect())
```

{{sizes}}

## Languages

{{languages}}

To try a second language, follow the example in [wikidata-scholar-labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels), grouping by `field` and `ref` here. If conflicting labels matter, inspect the ties before picking one.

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
