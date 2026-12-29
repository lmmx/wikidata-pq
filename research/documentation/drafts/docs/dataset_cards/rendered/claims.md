---
license: cc0-1.0
language:
- multilingual
source_datasets:
- philippesaade/wikidata
pretty_name: Wikidata Claims
tags:
- wikidata
- knowledge-graph
configs:
- config_name: "all"
  data_files: "*/*.parquet"
  default: true
---

# Wikidata Claims

Statements about entities from the earlier Parquet copy. One statement occupies one row, with any qualifiers and references still nested in it. Two statements with the same subject and property needn’t agree. Keep the rank and context when choosing among them.

## Files

The files are `all/part-{i}-of-{n}.parquet`, sorted across parts by `id` in string order. Q10 comes before Q2. A reader using Parquet statistics can skip row groups whose range excludes the id you want. Statements for one id keep their input order. They can span row groups. Check the id ranges before assuming an id stays in one part of an earlier build.

## Schema

The main snak gives the property and its value, if there is one. Those fields sit beside the subject and the rest of the statement. A qualifier or a source can also use more than one snak for a property.

| Column | Type | Meaning |
|---|---|---|
| `id` | string | The subject of the statement |
| `property` | string | The main property, e.g. `P31` (instance of) |
| `datavalue` | struct | The value, when present |
| `datatype` | string | The property’s datatype, such as `wikibase-item` or `external-id`. Can be null. |
| `rank` | string | `preferred`, `normal` or `deprecated` |
| `qualifiers` | list of structs | Property groups. Each `key` is a property and `value` is a list of snaks. |
| `references` | list of lists | One list of property groups per reference |

Nested snaks have `property`, `datavalue` and `datatype`. The older copy has no statement id or snak type here. A null value alone cannot distinguish unknown value from no value.

### datavalue

The fields share a struct. Read the ones that apply to the value. For example, a string external id goes in `datavalue__string`. A monolingual text has `text` and `language`. The language of that text doesn’t decide which folder the statement goes into.

| Value | Fields |
|---|---|
| Entity | `id` |
| String | `datavalue__string` |
| Monolingual text | `text`, `language` |
| Quantity | `amount`, `upperBound` and `lowerBound` as decimal strings, and `unit` |
| Time | `time`, `timezone`, `before`, `after`, `precision`, `calendarmodel` |
| Coordinate | `latitude`, `longitude`, `precision`, `altitude`, `globe` |

`precision`, `latitude` and `longitude` have fields ending in `__integer` and `__number`. The stored schema has a null type for `altitude`.

### Counting qualifiers

Two dates for the same qualifying property make **one group and two snaks**. For the number of snaks, sum the lengths of the groups’ value lists.

```python
import polars as pl

claims = pl.scan_parquet("hf://datasets/permutans/wikidata-claims@20260507/all/*.parquet")
counts = (
    claims.filter(pl.col("id") == "Q42")
    .select(
        "id", "property",
        pl.col("qualifiers").list.len().fill_null(0).alias("groups"),
        pl.col("qualifiers")
        .list.eval(pl.element().struct.field("value").list.len())
        .list.sum().fill_null(0).alias("snaks"),
    )
)
print(counts.collect())
```

## Names

Look up the subject’s `id` in [wikidata-labels](https://huggingface.co/datasets/permutans/wikidata-labels). The [wikidata-claims_labels](https://huggingface.co/datasets/permutans/wikidata-claims_labels) card shows how to join the property, a referenced entity or a unit. A language can lack a name for any of them.

## Snaks on deleted properties

The copy sometimes has only an error value or a property id in place of a complete snak. The converter sets recognised cases aside locally. A pruned main snak takes its statement with it. Pruned qualifier and reference snaks are absent here too.

## Loading

For this earlier schema, select the `20260507` tag where it was preserved. The current branch can have a different schema.

With the `datasets` package, request the sole configuration and stream the train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-claims", "all",
    revision="20260507",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q42`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-claims@20260507/all/*.parquet")
print(rows.filter(pl.col("id") == "Q42").collect())
```

In total: 34 files, 17.7 GB of Parquet, 774,255,243 rows.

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
