# wikidata-pq

If you only want the labels explicitly marked French, you can read the Wikidata JSON dump and pick them out, one item at a time. You’ll have read all the other languages and all the statements too. In these Parquet tables you can take just `labels/fr`.

Sometimes you do want the statements. Here’s the difference between finding the name Douglas Adams and finding out that he was a writer. You can read his name in one language from one row. An item can have several occupation statements. Each occupation can be an item with names of its own. We keep the statements together and let you choose which names to read alongside them.

## Datasets

A release takes a [dated Wikidata dump](https://dumps.wikimedia.org/wikidatawiki/entities/) and makes two sets of seven tables. Pick the **scholarly** set for works identified by an “instance of” (P31) statement for a [listed class](src/wikidata/scholarly.py), such as a scholarly article or thesis. The **main** set takes everything else. The choice applies to the whole entity. It doesn’t follow a chain of subclasses. A paper and its author can be in different sets.

| What you want | Main | Scholarly | Folder |
|---|---|---|---|
| Page, type and revision fields | [entities](https://huggingface.co/datasets/permutans/wikidata-entities) | [entities](https://huggingface.co/datasets/permutans/wikidata-scholar-entities) | `all` |
| An entity’s name | [labels](https://huggingface.co/datasets/permutans/wikidata-labels) | [labels](https://huggingface.co/datasets/permutans/wikidata-scholar-labels) | language |
| A short description | [descriptions](https://huggingface.co/datasets/permutans/wikidata-descriptions) | [descriptions](https://huggingface.co/datasets/permutans/wikidata-scholar-descriptions) | language |
| Other names in each language | [aliases](https://huggingface.co/datasets/permutans/wikidata-aliases) | [aliases](https://huggingface.co/datasets/permutans/wikidata-scholar-aliases) | language |
| A sitelink’s page title and badges | [links](https://huggingface.co/datasets/permutans/wikidata-links) | [links](https://huggingface.co/datasets/permutans/wikidata-scholar-links) | site |
| One statement with its rank, qualifiers and references | [claims](https://huggingface.co/datasets/permutans/wikidata-claims) | [claims](https://huggingface.co/datasets/permutans/wikidata-scholar-claims) | `all` |
| Names of the properties, entities and units used in those statements | [claims_labels](https://huggingface.co/datasets/permutans/wikidata-claims_labels) | [claims_labels](https://huggingface.co/datasets/permutans/wikidata-scholar-claims_labels) | language |

Choose a date tag available on all the repos you need. The examples use `20260928` as a dump date. Check the tags and available folders for your edition. Each repo’s default branch can move separately. For the [earlier six tables](#the-earlier-six-tables), take care over the schema too.

## Reading one folder

Here’s a lookup with Polars. Q42 is the id of the item for Douglas Adams. The result can be empty. A name recorded only under `mul` won’t turn up in `en`.

```python
import polars as pl

labels = pl.scan_parquet("hf://datasets/permutans/wikidata-labels@20260928/en/*.parquet")
print(labels.filter(pl.col("id") == "Q42").collect())
```

The files in one folder are sorted across parts in string order of `id`, or `ref` for claims_labels. Q10 comes before Q2. A reader using Parquet statistics can skip a row group if the id lies outside its range. Several groups can contain the same id. The current builder’s defaults keep each subject’s claims in one part per set. That takes [more than sorting](docs/reference/sort.md#checks). Check the [boundaries](demos/README.md#start-with-a-property) before relying on it for a different edition or layout.

If you want the French labels as a stream instead, the dataset card declares a configuration called `fr`. This example uses the optional `datasets` package.

```python
from datasets import load_dataset

rows = load_dataset("permutans/wikidata-labels", "fr",
    revision="20260928", split="train", streaming=True,
)
print(next(iter(rows), None))
```

For a table split by language or site, `all` as a configuration reads across the folders. In claims and entities there’s a single folder called `all`. See the [cards](docs/dataset_cards/) for schemas and the [card reference](docs/reference/cards.md) for how the figures are made.

<a name="example-one-item-in-english"></a>

## One item in English

Look at P31, “instance of”. In the statement that Q42 is human, P31 is the property and Q5 is its value. Here are the three lookups behind the English text, when the names are available in English or as defaults.

```text
           Q42                 P31                      Q5
            │                   │                        │
         labels        claims_labels              claims_labels
            │          property-labels                labels
            │                   │                        │
      Douglas Adams        instance of                 human
```

P31 can itself be the **value** of a statement. Joining on the id alone could give you two matches for one name. So, in claims_labels, ask for the right `field` too. For a quantity match the unit string as it stands in claims, e.g. `http://www.wikidata.org/entity/Q11573` for the metre. The unit `1` is dimensionless.

Here’s the whole query with Polars and `huggingface_hub`. For a name we’ll take English, or a default name in `mul` where there’s no English one. That’s a choice for this display. For aliases we’ll take both lists. Keep the statements even when there is no name, or their text is in another language.

```python
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi

revision = "20260928"
local = None  # after downloading below, use Path("wikidata") / revision
item = "Q42"
langs = ["en", "mul"]


def scan(table, keys):
    if local is None:
        repo = f"permutans/wikidata-{table}"
        paths = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        available = {p.split("/")[0] for p in paths if p.endswith(".parquet")}
        base = f"hf://datasets/{repo}@{revision}"
    else:
        base = local / table
        available = {p.parent.name for p in base.glob("*/*.parquet")}
    files = [f"{base}/{k}/*.parquet" for k in keys if k in available]
    if not files:
        raise ValueError(f"No folder for {keys} in {table}")
    return pl.concat([pl.scan_parquet(path) for path in files])


def first(frame, by):
    order = pl.col("language").replace_strict(langs, list(range(len(langs))))
    return (frame.sort(order, maintain_order=True)
            .unique(by, keep="first", maintain_order=True))


here = pl.col("id") == item
entity = scan("entities", ["all"]).filter(here).collect()
label = first(scan("labels", langs).filter(here), ["id"]).collect()
description = scan("descriptions", ["en"]).filter(here).collect()
aliases = scan("aliases", langs).filter(here).collect()
wikipedia = scan("links", ["enwiki"]).filter(here).collect()

dv = pl.col("datavalue").struct
claims = (scan("claims", ["all"]).filter(here)
          .with_columns(target=dv.field("id"), unit=dv.field("unit")).collect())
refs = pl.concat([claims[k] for k in ("property", "target", "unit")]).drop_nulls().unique()
matches = scan("claims_labels", langs).filter(pl.col("ref").is_in(refs.implode()))
names = first(matches, ["field", "ref"]).collect()


def name(role, key):
    return names.filter(pl.col("field") == role).select(
        pl.col("ref").alias(key), pl.col("label").alias(key + "_name"),
        pl.col("language").alias(key + "_lang"),
    )


statements = (
    claims.join(name("property-labels", "property"), on="property", how="left")
    .join(name("labels", "target"), on="target", how="left")
    .join(name("unit-labels", "unit"), on="unit", how="left")
)
for table in (entity, label, description, aliases, wikipedia):
    print(table)
print(statements.select("property", "property_name", "snaktype", "target",
                        "target_name", dv.field("amount"), "unit", "unit_name", "rank"))
```

The last few columns you print depend on what you’re looking for. The display above picks out entity values and quantities. The full `statements` frame still has the text, time and coordinate fields in `datavalue` and the context in `qualifiers` and `references`. If there are several names at the same priority, `first` takes the first encountered. Inspect `matches` before that choice if you want to keep alternatives.

Some statements don’t give a value. Check `snaktype` for `somevalue` (unknown) or `novalue`. A missing `datatype` can occur even with a property id. In Polars a filter like `pl.col("datatype") != "external-id"` will also lose nulls. Use `(pl.col("datatype") != "external-id").fill_null(True)` to keep them.

Why bother with `mul` even for an English writer? In [the first 10,000 items used for the benchmark](https://github.com/lmmx/wikidata-pq/tree/e8c97e1d2b5f66c296e1b880deb66d31b4aeb006) (`c0.parquet`, 12 October 2026), Q42 has an English description but no English label. “Douglas Adams” and three aliases are under `mul`. Searching only `en` misses them. That item has aliases under 25 language keys and 354 statements, eight of them occupations. Those are counts in that input. The September edition in the query can give different answers.

Try the name joins on just the four benchmark files, after processing them. The P31 statement still points to Q5 but neither P31 nor Q5 is in those files as a subject to look up. In the query above you’d see their ids with nulls in the name columns. Change the left joins to inner joins and you can lose the very statement you set out to read.

## Downloading only what you need

For repeated queries you can keep a local copy. The following fetches entire folders, including **all the main claims**. For labels alone, keep just the labels entry. Start with an empty directory for the chosen edition so that old parts don’t appear in your scans.

```python
from pathlib import Path
from huggingface_hub import snapshot_download

revision = "20260928"
root = Path("wikidata") / revision
folders = {
    "labels": ["en", "mul"],
    "descriptions": ["en"],
    "aliases": ["en", "mul"],
    "links": ["enwiki"],
    "entities": ["all"],
    "claims": ["all"],
    "claims_labels": ["en", "mul"],
}
for table, keys in folders.items():
    snapshot_download(
        f"permutans/wikidata-{table}", repo_type="dataset", revision=revision,
        allow_patterns=[f"{k}/*.parquet" for k in keys], local_dir=root / table,
    )
```

Set `local = Path("wikidata") / revision` in the query. The [demos](demos/README.md) also expect short table names, e.g. `wikidata/20260928/labels/en/`. Some read every Wikipedia folder or use more languages. They make different selections from the full statements.

```sh
python demos/item.py Q42 --data wikidata/20260928
```

For another use of the tables, see the [experiment with external identifiers](sae/README.md). It asks what you can tell about an item from which catalogues give it an identifier, without using the identifier values.

<a name="why"></a>

## The earlier six tables

The first input was [philippesaade/wikidata](https://huggingface.co/datasets/philippesaade/wikidata), a Parquet copy of the May 2026 dump. A single row could have an enormous claims JSON string. Why? In a [measurement on chunk 1237](docs/journal/2026-09-26-claims-label-maps-and-language-rule.md), 154,783 multilingual name maps belonged to just 14,257 different ids. They took 610.9 MB of the 625.3 MB of claims JSON. That was one category-heavy chunk. It suggested an alternative to reading all those names again every time a property recurs.

| Earlier table | Rows | Parquet, decimal GB |
|---|---:|---:|
| labels | 642,354,157 | 6.5 |
| descriptions | 1,550,918,676 | 5.5 |
| aliases | 171,954,210 | 1.4 |
| links | 98,773,816 | 1.3 |
| claims | 774,255,243 | 17.7 |
| claims_labels | 328,137,397 | 3.2 |

The [six outputs](docs/dataset_cards_metadata.json) total 35,549,533,756 bytes (35.5 GB, 33.1 GiB). The [7,449 input files](scripts/source_size/chunk_totals.csv) came to 959.15 GB, about 27 times as much. Both the representation and the coverage matter. These figures don’t size a fresh dump release.

Where a repo preserved `20260507`, the older schema lacks statement ids and snak types, the sitelinks lack badges, and there’s no entities table. In [that build](docs/guide/source-copy.md) names came from the claims themselves. In a dump release they come from the two sets’ labels.

## Notes on coverage

If an item has no aliases, there needn’t be a row. If the input explicitly gives a language with an empty list, the [text path](docs/reference/partitioning.md#preparing-each-table) can instead produce one row with a null value. Count nonempty names for a count of aliases. Count distinct ids for a count of entities with rows.

A missing datatype can mean the statement is there and we have no datatype for its property. A statement missing from a table is a different case. The older source included some failed renderings. The [processor](docs/reference/process.md#claims) can remove a statement with an error in its main snak. Neither a null nor an absent row by itself tells you why a name or statement is missing today.

<a name="pipeline"></a>
<a name="running"></a>
<a name="releases-from-the-official-dumps"></a>

## Building a release

Reading the tables above doesn’t require running the publisher. If you’re building them, start with [Setup](docs/guide/setup.md) and [Build a release](docs/guide/release.md). Check the configured repos and previous tags first. Publication commands write to the Hub.

1. Download the dated dump and check its MD5. The split can start while the file is arriving. By default it decodes bz2 with [mibz2](https://github.com/lmmx/mibz2) and builds much of each table as it reads. It normally completes the routing into the two sets.
2. For each set, process the remaining columns, prepare the partitions and merge consecutive chunks for upload to `build-{date}` branches. The upload group threshold counts source bytes. It doesn’t bound peak disk space.
3. Compact and sort across each folder. Each set can supply names for the other’s statements. Once the labels are available, build claims_labels, update the figures and push changed cards. Writes and uploads can overlap across tables and finalise runs.
4. The release recipe checks for completion and promotes the repos one by one. A tag in one repo doesn’t tell you that another has finished.

See [Design](DESIGN.md) for the files, [Monitoring](docs/guide/monitoring.md) for recovery and [Performance](docs/guide/performance.md) for what’s been measured. Keep the checked dump until you’re sure you can recover. With no release selected, `just run` selects the older source, can fail on its claims layout and targets main directly.

## Terminology

- An **item** has an id like Q42. A **property**, like P31, is itself an entity with statements.
- A **statement** (claim) has a main **snak**, a rank, and possibly qualifiers and references. A qualifier can say when a population was counted. A reference can say where the number came from.
- A **snak** identifies a property and says what is known of its value. Its **datavalue**, when present, represents the value. For a property with datatype `wikibase-item`, for instance, look for the other item’s id in that struct.
- A **sitelink** gives a page title on a site such as `enwiki`.

See the [Wikibase JSON format](https://doc.wikimedia.org/Wikibase/master/php/docs_topics_json.html#json_snaks) and a [full example](https://doc.wikimedia.org/Wikibase/master/php/docs_topics_json.html#json_example).

## Background

I originally wanted only a very small part of Wikidata, to produce synthetic data for OCR
training from realistic nested data (I had used DBpedia for this before), but one thing led to
another and I decided to extract this Wikidata dataset, which had recently been uploaded with
multi-language labels to Hugging Face.
