# Reference

Pick a release, a set and an id. Where can you find that id? The answer changes several times on the way from one dump to the published files.

## Data flow of a release

Follow two main-set chunks through one possible group. One entity has no English label. Vertical bars in this example separate the two inputs, then a pair of output files. There’s no correspondence between those boundaries.

```text
                       0          1
                     Q2 Q10   │ Q4 Q5
labels, en           Q2       │ Q4 Q5
                            ↓
chunks-00000-00001    Q2 Q4 Q5
                          +      Q11 Q12
                            ↓
parts, en            Q11 Q12  │ Q2 Q4 Q5
```

The second group contributed two more names. Making fewer files didn’t put Q11 before Q2. That took a sort of the **whole key**, here English. Claims have one key, `all`, and can have many rows for the same id. The sort preserves their relative order, even across input files.

## Code map

| Where to look | What changes |
|---|---|
| [Configuration](config.md) · config.py | Select the source, set and working directories. |
| [Dump and routing](dump.md) · dump.py, scholarly.py, claims_build.py, entities_build.py, reshape/ | Read a dated dump. Number nonempty parts per set. Many tables can be written already. |
| [Run loop and state](run.md) · main.py, pool.py, state.py | Follow the split or take a finished one, dispatch chunks, collect a contiguous prefix. |
| [Processing](process.md) · process.py, release_schema.py, schema_evolution.py | Place built files, decode remaining columns and check schemas. |
| [Partitioning](partitioning.md) · partitioning/ | Place unsplit files. For languages and sites, count by key or read indexes. |
| [Push](push.md) · push/, handover.py | Merge the group into one file per populated key. Upload and check against the build branch. |
| [Finalise](finalise.md) · main.py, cross_run.py | Schedule tables and commits across the sets. |
| [Compaction](compact.md) · compact.py | Prepare local inputs for each key. |
| [Sort by id](sort.md) · sort_by_id.py | Write parts in string order, then replace groups on the branch. |
| [claims_labels](claims-labels.md) · claims_refs.py, claims_labels.py | Use the set’s references and both sets’ labels. Some keys can go straight to parts. |
| [Dataset cards](cards.md) · cards.py, card_stats.py | Render descriptions and figures for the repos. |
| [Hub branches and promotion](hub.md) · hub.py | Publish to main and tag, one repo at a time. |
| [Pull](pull.md) · initial.py, pull/ | Download chunks for the earlier Parquet build. |
| [Scripts](scripts.md) | Inspect progress and files, test or investigate a run. |

## Reading the checks

A step number tells the next process what to try. A row count can show that a write was short, though swapping a missing row for a duplicate could keep that count. A file digest can establish that the file uploaded agrees with the one on disk, even if the rows were wrong before it was written. Follow the check at the point the rows change. See [Monitor and resume](../guide/monitoring.md) for the records to keep and [About](../about.md) for the source revision.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `pyproject.toml` | `67a8635922b1d82e8d2fd8eb6c22ed4a336ffbe0e6de18b6632ffa894be6c9ff` |
    | `Justfile` | `b043d721a59e7dd9ab8528d59dcb4a0cf169db047f2bfbdf06962f2d7f8163d3` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/process.py` | `212c0c50889ba7ec85bf71a19f15b3f4029e8bebc593faa0f1873061e198da92` |
    | `src/wikidata/pool.py` | `360d128703d0e4a3462832d2c854d548175e28740a15dd622a20315872df8341` |
    | `src/wikidata/push/core.py` | `ce2f161fa9872ddb866e27e65db158376d88a89894ee1646428fbd5719f29696` |
    | `src/wikidata/claims_labels.py` | `6690eecdde6abe0a0155c67e40dde6b84c8795a99b13c0fa479b4cfb86aca760` |
    | `src/wikidata/compact.py` | `74bf50c122b73265bdcb3cb9cd28524751c58b1a1647c9b85e8bce39593e0b3e` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/hub.py` | `7cbbddbea5f8ac38245f8e7c36b7bbfd942adeac7e9378de47858817b82111ff` |
