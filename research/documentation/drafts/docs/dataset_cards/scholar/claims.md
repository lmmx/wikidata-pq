---
license: cc0-1.0
language:
- multilingual
pretty_name: Wikidata Scholarly Claims
tags:
- wikidata
- knowledge-graph
{{configs}}
---

# Wikidata Scholarly Claims

Statements about entities in the scholarly set. One statement occupies one row, with any qualifiers and references still nested in it. Two statements with the same subject and property needn’t agree. Keep the rank and context when choosing among them.

## Files

The files are `all/part-{i}-of-{n}.parquet`, sorted across parts by `id` in string order. Q10 comes before Q2. A reader using Parquet statistics can skip row groups whose range excludes the id you want. Statements for one id keep their input order. They can span row groups. With the current builder’s default file target the statements for one id stay in a single part of this set.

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
| `snaktype` | string | `value`, `somevalue` (unknown value) or `novalue` (no value) |
| `hash` | string | Main snak hash if supplied, often null |
| `datavalue_type` | string | Value representation, e.g. `wikibase-entityid` or `string` |
| `statement_type` | string | Statement’s `type` in the dump |
| `statement_id` | string | Statement’s `id`, distinct from the subject id |
| `qualifiers-order` | list of strings | Qualifying properties in display order |
| `references` | list of structs | A reference has `hash`, `snaks` (property groups) and `snaks-order` (list of properties) |

A nested snak has `snaktype`, `property`, `hash`, `datavalue`, `datavalue_type` and `datatype`. Check `snaktype` before interpreting a missing value. The schema can gain fields between releases. The pipeline doesn’t check that a statement id persists between dumps.

### datavalue

The fields share a struct. Read the ones that apply to the value. For example, a string external id goes in `datavalue__string`. A monolingual text has `text` and `language`. The language of that text doesn’t decide which folder the statement goes into.

| Value | Fields |
|---|---|
| Entity | `id`, `entity-type` and `numeric-id` where applicable |
| String | `datavalue__string` |
| Monolingual text | `text`, `language` |
| Quantity | `amount`, `upperBound` and `lowerBound` as decimal strings, and `unit` |
| Time | `time`, `timezone`, `before`, `after`, `precision`, `calendarmodel` |
| Coordinate | `latitude`, `longitude`, `precision`, `altitude`, `globe` |

`precision`, `latitude` and `longitude` have fields ending in `__integer` and `__number`. The stored schema has a null type for `altitude`.

In the current writer a `globecoordinate` value uses `latitude.latitude__number`, `longitude.longitude__number` and `precision.precision__number` for the numbers supplied, even for integer input. Time precision can use `precision.precision__integer`. When reading earlier files check both children.

### Counting qualifiers

Two dates for the same qualifying property make **one group and two snaks**. For the number of snaks, sum the lengths of the groups’ value lists.

```python
import polars as pl

claims = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-claims@{{release}}/all/*.parquet")
counts = (
    claims.filter(pl.col("id") == "Q1895685")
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

Look up the subject’s `id` in [wikidata-scholar-labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels). The [wikidata-scholar-claims_labels](https://huggingface.co/datasets/permutans/wikidata-scholar-claims_labels) card shows how to join the property, a referenced entity or a unit. A language can lack a name for any of them.

## Snaks on deleted properties

A snak may survive with no `datatype`. The converter also has a quarantine path for malformed input such as certain error records. It can remove the snak, or the statement for a main snak. A filter like `datatype != "external-id"` can lose the nulls as well. In Polars use `(pl.col("datatype") != "external-id").fill_null(True)` to keep them.

## Loading

These examples use the date tag **{{release}}**. Use them once the release has been promoted. If you’re reading a build branch, its files and configurations may still be changing.

With the `datasets` package, request the sole configuration and stream the train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-scholar-claims", "all",
    revision="{{release}}",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q1895685`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-scholar-claims@{{release}}/all/*.parquet")
print(rows.filter(pl.col("id") == "Q1895685").collect())
```

{{sizes}}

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
