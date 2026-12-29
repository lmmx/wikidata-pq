# Partitioning

Q2 has English and German labels. Q10 has none. At the end we want Q2 in each language folder. Do we need two little files for this chunk? We already know which rows belong together, and the next chunk may have more of each. We can wait until [the group closes](push.md#closing-a-group) to make the separate files.

## Preparing each table

| Table | Row in the published file | Key |
|---|---|---|
| labels, descriptions | id, language, value | language |
| aliases | id, language, one value per alias | language |
| links | id, site, title, plus badges for a release | site |
| claims_labels | field, ref, language, label | language |
| claims | one statement with its entity id | all |
| entities | id and own fields, even with null datatype | all |

For processed maps, `prepare_for_partition` explodes entries, unnests the key and value and, for aliases, explodes values too. Links use the site from the record. Built term files already have the rows for each key together. An index beside the file tells the merger which row groups to read. A table with no rows can have just the index.

## Claims

`partitioning.claims.statements` normally flattens two levels of lists with Arrow, gathering the entity id for the statements and unnesting the main snak. It checks the output column types. Where flattening would lose a row that the reference transform preserves, it uses `claims_base`. The statement’s own id and type become `statement_id` and `statement_type`. The `id` column still identifies the entity. Qualifiers and references stay nested.

## Writing partitions

`main.partition_chunk` puts nonempty claims and entities files under `all/` by hard link. There’s no synthetic partition column in the files. It records the keyed tables for later merging. A standalone `partition_parquet` can sink per-key files, but don’t infer that layout from PARTITION in the run ledger.

## Reading the audit sidecars

In `audit/{table}/chunk_N.parquet` look for the key, num_rows, min_id, max_id, path and file_size. The range uses ref for claims_labels. Interpret path and size together.

* For a built keyed table, English and German can have the **same** path. Each size counts that key’s row groups, with file overhead assigned to the first key.
* For a deferred Polars partition, the path is where a partition would have gone. It may never exist. The processed file’s bytes are shared by row count.
* For an unsplit partition, the sidecar describes an actual file at that stage. Later cleanup may remove it.

The merger checks key counts against these records. They are useful after the files have gone. They don’t set the group boundary.
