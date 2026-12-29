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
