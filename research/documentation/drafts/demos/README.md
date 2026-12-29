# Trying the queries

Start with the [local copy example](../README.md#downloading-only-what-you-need). Run the commands below from the repository root, with Polars and tqdm available. The scripts use `hub` by default. `--data` names the directory with `claims/all/`, `labels/en/` and so on directly under it. Point it at a single set and edition. Keep another set in a separate directory.

For one English item the folders in that example suffice. For another language, add it under labels, descriptions, aliases and claims_labels where present, and the corresponding site under links. For counts across Wikipedias, fetch **all** the sites. They’re counted from the local folders matching `[a-z_]+wiki`, less the exclusions in [classes.py](classes.py). A count made with enwiki alone can look perfectly plausible.

## Start with a subject

```sh
python demos/item.py Q42 --data wikidata/20260928
python demos/ancestors.py Q517 --lang fr --generations 5 --data wikidata/20260928
python demos/divisions.py Q183 --lang de --data wikidata/20260928
python demos/timeline.py Q84 --data wikidata/20260928
```

- [item](item.py) prefers the requested language, then mul, then en among the label folders present. It gathers aliases across the chosen languages and looks for one Wikipedia site. Missing names and values can show as null. The monolingual text filter can also lose statements with a null datatype. Use the [full query](../README.md#one-item-in-english) if you need those.
- [ancestors](ancestors.py) follows father and mother (P22 and P25) in batches of up to 50 ids. It leaves out deprecated statements. An ancestor reached both as a parent and as a grandparent appears once, at the nearer generation. All matching parents can enter the search. The CSV displays only the first father and mother, the earliest stated birth and death years, and includes the starting person at generation zero.
- [divisions](divisions.py) follows P150, then looks up each division’s capital, population, area and head of government, then each head’s party. “Current” here excludes a value with a non-null first end time and favours preferred over normal rank. When choosing just one it then sorts by the point in time or, failing that, start time. A preferred population for 2020 can beat a normal one for 2026. It doesn’t compare dates to today. Four area units have conversions. Population totals can combine years.
- [timeline](timeline.py) takes an event’s own time, point in time or start time and can look up an undated significant event’s item. It charts population separately and uses the best rank on a date for that series. Its date display uses the integer precision child and assumes ordinary signed four-digit years. Its sort key can even reverse very early dates. A unit URI can lose its name because this demo looks up only its final Q id. The claims_labels lookup in the README uses the full string.

The claim rows are sorted by subject. If you know that id, a reader can often rule out much of the file from the Parquet statistics. If you want to know which **other** items name it, the id is in the value column and that reasoning no longer works.

## Start with a value

[classes.py](classes.py) first collects subclass edges (P279) across the claims. From a root class it visits the classes below it, recording one parent for each new id. A second pass finds statements whose property is P31 and whose value is one of those ids. Both passes omit deprecated statements. This is membership as recorded in these files. A missing edge, class or set can change the answer.

- [algorithms](algorithms.py) starts at Q8366. It reports recorded complexity statements, dates and names. Each class inherits one family by the path on which it was found. Equally short paths can lead to different families, and an item can be in several classes.
- [concepts](concepts.py) starts at Q24034552 and excludes members with a numeric value statement (P1181). It looks for eponyms, discovery and inception dates, fields of study and formulas.
- [wikiprojects](wikiprojects.py) uses focus list and maintenance statements (P5008, P6104). It counts projects first. For the chosen project, Mathematics by default, it removes ids with P1181 before looking for shared and related members.
- [news_ids](news_ids.py) starts with the properties themselves, ids between P inclusive and Q exclusive. It selects **direct** P31 values of Q105946994 by default. `--ids-only` stops there. Otherwise it looks up outlets and counts distinct subjects using each property. The classification can be incomplete.

## Start with a property

[properties](properties.py) compares property use among entities with non-deprecated statements and a group of Q ids with many local Wikipedia links. [bearers](bearers.py) starts with subjects using one or more requested properties. “Lift” divides the share with a property in the selected group by its share overall. Its sample is drawn from all the bearers. The median site count uses only those with a matching site. An identifier statement alone doesn’t say that a topic still has a live page.

Both demos count some things a file at a time. When is that safe? With the current default settings the [claims writer](../docs/reference/sort.md#checks) keeps a subject in one file per set. The in-memory case makes just one file. The bucketed case keeps equal ids together when it packs the buckets.

Earlier files, a smaller target or a local rewrite deserve a check. Suppose we ask for two equal parts from the in-memory sort of just these four rows.

```text
          0                    1
    ┌─────────────┐      ┌─────────────┐
    │ Q80  P31    │      │ Q81  P31    │
    │ Q81  P3106  │      │ Q82  P31    │
    └─────────────┘      └─────────────┘
```

Both files are in order. Adding their distinct id counts gives four, although there are three subjects. The first file tells you Q81 has P3106. Looking only there for its kind (P31) misses the answer in the second. [export_bearers](export_bearers.py) can even keep Q81 with `--without P31`. If these were two **row groups in one file** instead, both would still be needed to read Q81. The per-file calculation would now see all its statements.

For complete parts already known to be in order, it’s enough to compare the last id of each file with the first of the next. An id on both sides must occur at the ends too. Here we use the filenames’ numeric order and the writer’s string statistics. Stop if those are missing or indicate a decrease. This doesn’t verify the premise that the files are complete and sorted.

```python
from pathlib import Path
import pyarrow.parquet as pq

folder = Path("wikidata/20260928/claims/all")
parts = sorted(folder.glob("part-*-of-*.parquet"), key=lambda p: int(p.name.split("-")[1]))
if not parts:
    raise ValueError("No parts found")
previous = None
for part in parts:
    meta = pq.read_metadata(part)
    if not meta.num_rows:
        continue
    if meta.schema.column(0).path != "id":
        raise ValueError(f"Check the id column in {part}")

    def edge(group):
        stat = meta.row_group(group).column(0).statistics
        if stat is None or not stat.has_min_max:
            raise ValueError(f"No id range for {part}")
        return stat

    first = edge(0).min
    if previous is not None:
        if first < previous:
            raise ValueError(f"Parts out of order at {part}")
        if first == previous:
            print(first, "continues into", part.name)
    previous = edge(meta.num_row_groups - 1).max
```

For an exact check on the exclusion even if ids span files, select and exclude ids across the whole set.

```python
from pathlib import Path
import polars as pl

root = Path("wikidata/20260928")
claims = (pl.scan_parquet(root / "claims/all/*.parquet")
          .filter(pl.col("rank") != "deprecated").select("id", "property"))
with_topic = claims.filter(pl.col("property") == "P3106").select("id").unique()
with_kind = claims.filter(pl.col("property") == "P31").select("id").unique()
kept = with_topic.join(with_kind, on="id", how="anti")
print(kept.select(pl.len()).collect(engine="streaming"))
```

This tests presence of a statement, including one without a concrete value. A whole-set join can cost substantially more memory than the demos.

## Drivers and exports

The query and export drivers change to the repository root and read `DATA` and `PYTHON`. Many overwrite files under [output](output/) even when a query fails. The checked-in stdout files are examples of past runs. Save your own results separately. The drivers for algorithms, concepts, divisions, properties, timeline and wikiprojects have fixed queries. Run the Python files directly to change their arguments.

The BBC, Knowledge Graph and WordNet drivers exercise bearers. The news topics drivers feed it, or the exporter, the properties found by news_ids. The exporter writes one row per selected id. `n_outlets` counts **distinct requested property ids** held by the item. Two different properties can refer to the same outlet. A list of five in this count needn’t mean five news sites.

`formulas_export.sh` selects P2534, requests P2579 and excludes P1181 and instances of two classes or their subclasses. Each `--not-a` root adds a subclass search. The `--column` output is named from the property’s local label and uses entity-valued statements. The formulas viewer expects the heading `studied by`.

The three `*_view.sh` files use the optional `emb` dependency group (Embedding Atlas 0.24.0 in this lock). These commands start from the repository root **after** the corresponding export.

```sh
uv run --frozen --group emb bash demos/formulas_view.sh
uv run --frozen --group emb bash demos/news_topics_view.sh
uv run --frozen --group emb bash demos/news_topics_core_view.sh
```

Atlas loads the file before applying the query. Check the size, the column names and what you want to open. Its text projection can fetch a model on first use and its default server listens on localhost. The core view selects `n_outlets >= 5`. To count outlets instead, you’d have to decide how to identify an outlet even when two properties have the same display name.
