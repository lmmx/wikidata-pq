---
license: cc0-1.0
language:
- multilingual
pretty_name: Wikidata Labels
tags:
- wikidata
- knowledge-graph
- multilingual
{{configs}}
---

# Wikidata Labels

The names of entities in the main set. A row gives the label entered for one id in one language. A missing language has no row for that id.

## Files

There’s a folder for each language here. In `{language}/part-{i}-of-{n}.parquet` the rows are sorted by `id` across the parts, in string order (Q10 before Q2). Readers using Parquet statistics can skip row groups whose range excludes the id you want. Select a subset by language code. The `all` configuration reads across the folders.

## Schema

| Column | Type | Meaning |
|---|---|---|
| `id` | string | Item (`Q…`) or property (`P…`) id |
| `language` | string | Language code, as in the folder name |
| `value` | string | The label |

{{sample}}

## Loading

These examples use the date tag **{{release}}**. Use them once the release has been promoted. If you’re reading a build branch, its files and configurations may still be changing.

With the `datasets` package, request the `en` configuration and stream its train split.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-labels", "en",
    revision="{{release}}",
    split="train", streaming=True,
)
print(next(iter(rows), None))
```

With Polars, look for `Q42`. The result can be empty.

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/permutans/wikidata-labels@{{release}}/en/*.parquet")
print(rows.filter(pl.col("id") == "Q42").collect())
```

{{sizes}}

## Languages

{{languages}}

Suppose you want an English label and will take the default when the English one is missing. Choose `en` first and then `mul`, keeping the language so you know which supplied the name. This is a choice for this query. The files don’t implement the Wikidata interface’s fallback or script conversion. Include only folders present at the revision you read.

```python
import polars as pl
from huggingface_hub import HfApi

repo = "permutans/wikidata-labels"
revision = "{{release}}"
paths = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
available = {p.split("/")[0] for p in paths if p.endswith(".parquet")}
langs = [k for k in ("en", "mul") if k in available]
if not langs:
    raise ValueError("Neither language has a folder here")
wanted = ["Q42"]
labels = pl.concat([
    pl.scan_parquet(f"hf://datasets/{repo}@{revision}/{k}/*.parquet")
    .filter(pl.col("id").is_in(wanted))
    for k in langs
])
order = pl.col("language").replace_strict(langs, list(range(len(langs))))
print(labels.sort(order, maintain_order=True)
      .unique("id", keep="first", maintain_order=True).collect())
```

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

The earlier six-table build used [philippesaade/wikidata](https://huggingface.co/datasets/philippesaade/wikidata). Where preserved as `20260507`, its fields differ from a dump release’s.

## Source and license

Built by [wikidata-pq](https://github.com/lmmx/wikidata-pq) from the Wikidata JSON dump at
[dumps.wikimedia.org](https://dumps.wikimedia.org/wikidatawiki/entities/). Wikidata is released
under [CC0](https://creativecommons.org/publicdomain/zero/1.0/), and so are these tables.
