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

Suppose the [text path](process.md) receives this aliases column, after reshaping. The difference between the second and third rows survives sorting.

```text
 Q1   {"en":["one"]}     →   Q1   en   "one"
 Q2   {"en":[]}          →   Q2   en   null
 Q3   {}                 →         ·
 Q4   {"en":[""]}        →   Q4   en   ""
```

`drop_nulls` runs before exploding the map. The empty map can disappear at that step. Q2 still has a language key. Exploding the empty list for that key can leave a row whose value is null. The compiled path declines that list and the text path can take it. The [card’s coverage](cards.md) counts three ids with rows here. Only one has a nonempty alias.

## Claims

`partitioning.claims.statements` normally flattens two levels of lists with Arrow, gathering the entity id for the statements and unnesting the main snak. It checks the output column types. Where flattening would lose a row that the reference transform preserves, it uses `claims_base`. The statement’s own id and type become `statement_id` and `statement_type`. The `id` column still identifies the entity. Qualifiers and references stay nested.

## Writing partitions

`main.partition_chunk` puts nonempty claims and entities files under `all/` by hard link. There’s no synthetic partition column in the files. It records the keyed tables for later merging. A standalone `partition_parquet` can sink per-key files, but don’t infer that layout from PARTITION in the run ledger.

This distinction also matters to a caller. Suppose a statement has no qualifiers. Its `qualifiers` column can be null. `prepare_for_partition` on a file of **already flattened** statements calls `drop_nulls`, so it can drop that entire statement. The run loop calls `place_unsplit` for claims. With a hard link, the input and the partition are the same file. There’s no second selection of rows.

## Reading the audit sidecars

In `audit/{table}/chunk_N.parquet` look for the key, num_rows, min_id, max_id, path and file_size. The range uses ref for claims_labels. Interpret path and size together.

* For a built keyed table, English and German can have the **same** path. Each size counts that key’s row groups, with file overhead assigned to the first key.
* For a deferred Polars partition, the path is where a partition would have gone. It may never exist. The processed file’s bytes are shared by row count.
* For an unsplit partition, the sidecar describes an actual file at that stage. Later cleanup may remove it.

The merger checks key counts against these records. They are useful after the files have gone. They don’t set the group boundary.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/partitioning/__init__.py` | `7a489ba4bb8a00d67b76750750715093a4f64cbf3f052111e2515d3cefafb31e` |
    | `src/wikidata/partitioning/core.py` | `d1da8ef909e5052066408a9bace77e7fc13ffb4e13cb4fb783c6dd7b5f1b40b7` |
    | `src/wikidata/partitioning/transforms.py` | `fc9508ac62623ad000131583538e7282f68c52279e7ebfb0205ba14eb799317e` |
    | `src/wikidata/partitioning/claims.py` | `9383cbc6cc728a052773e3b457e1328f429fcae69c2ecffb67b47372d1cd237b` |
    | `src/wikidata/partitioning/fused.py` | `d073b10d820ac648f91ea5eeb4a96017ca45df5f9534153972eeffc67313ebd9` |
    | `src/wikidata/partitioning/rowgroups.py` | `61156c89753ef987d8ac766ff7d6e62b46924d401b4aa16450f2f7961c642e90` |
    | `src/wikidata/schema_evolution.py` | `3d1fc76dfa1303028447e56bb89ce5ba32407ce85e70e2a8dea6a01c9ed4211e` |
    | `src/wikidata/claims_refs.py` | `b686d14de789428a1c5a52bd480f92a208804a22451786e9b3c054854c9ec312` |
    | `reshape/src/fuse.rs` | `3a2d4f3b3c57ebcd53f937086b04a4ce5db69e4ed559507cb5cc2e67540d3886` |
    | `reshape/src/partition.rs` | `180dc100cf7f51031f32da701a9099a43d4655731873afaeb5a16aaff97a2634` |
    | `reshape/src/rowgroups.rs` | `73e2f19aeced06c29afba336f6753890b29de809083c4e79ac477bbdf0a6a29d` |
    | `reshape/src/terms.rs` | `2128fc7e63e217056f40b9ea3784db46d85ff1671be21ebba4fc9f257c96f2c0` |
    | `src/wikidata/process.py` | `212c0c50889ba7ec85bf71a19f15b3f4029e8bebc593faa0f1873061e198da92` |
    | `src/wikidata/push/core.py` | `ce2f161fa9872ddb866e27e65db158376d88a89894ee1646428fbd5719f29696` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/card_stats.py` | `834d9dbf63af0f09e9ceb1d887d3b4e7893782cb0228a59d3ca4910dc6958596` |
