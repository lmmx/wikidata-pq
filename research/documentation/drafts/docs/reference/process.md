# Processing

Imagine opening a chunk and finding just `id`. Where did the claims go? Look for `data/claims/chunk_N.parquet` and the entry in the [manifest](dump.md#what-is-in-a-chunk). If the split could already write the statements, reading those nested values back just to write them again would do the same work twice.

## Order and resumption

`process()` places built term tables or normalises the three language maps. It handles entities for releases, any outstanding links, then claims and their lookup. Files end up under `results/{table}/`. Placement can move files. Some writers produce a temporary file then rename it. A retry can reuse existing files, so inspect partial work before replacing inputs. The source chunk can be unlinked after PROCESS, **before** partitioning. A failure during partitioning doesn’t imply the source is still there.

The checks count distinct ids. For example, two aliases of Q2 still contribute just one id. Counting distinct ids alone couldn’t tell a substitution of Q4 for Q2. Built terms check the emitted id count against the source count less empty cells. Claims check before flattening. An entity with no statements needn’t have a published claims row.

## Labels, descriptions, aliases

In the text path `normalise_map_direct` supplies polars-genson with the expected schema and, on releases where available, stored Avro. Language codes are keys, so adding another language does not require adding another column. Each entry has a key and a string value, or a list of strings for aliases. A changed value type can still stop the run. Built tables are already in [partition order](partitioning.md) and travel with their key indexes.

## Entities (a release)

`entities_build.ENTITY_SCHEMA` gives type, datatype, ns, title, pageid, lastrevid and modified, alongside id. An item’s datatype can be null. Its row still counts. The split and the later text path use the same field layout.

## Links

For text, `normalise_sitelinks` supplies `SITELINKS_AVRO`, a map of records, with key/value encoding. The record holds site and title and, for a release, the badges list. A chunk with only one site still has a map. The site field names the folder.

## Claims

One entity can have many properties and a property can have many statements. The compiled path can build their arrays straight from the dump lines using the current schema. It can decline a shape it can’t represent. On the text path `normalise_claims_direct` obtains Arrow batches from genson, reads the stream into a table, checks ids and produces [statement rows](partitioning.md#claims). A stream interface here needn’t imply constant memory.

`CLAIMS_INFERENCE_OPTIONS` treats property keys as a map and the main snak as a record. Scalar promotion lets a string and an object occur under the same field. Look in `datavalue.datavalue__string` for a string and `datavalue.id` for an entity value. For globe coordinates the release code standardises latitude, longitude and precision in their `__number` children even for integral input. Time precision can still be in `precision__integer`. The coordinate conversion checks Arrow’s safe cast and rejects a cell with both numbers set.

A release’s lookup is empty until [finalise builds claims_labels](claims-labels.md). On the text path, records pruned by `QUARANTINE_FIELDS` (including value and error fields from failed renderings) are saved locally under `quarantine/`. A pruned main snak takes its statement with it. The rule recognises shapes, without consulting Wikidata for a property’s current status.

## Schema checks

Suppose one chunk introduces a field z, then another adds a. Write each new field at the end as it arrives and one worker order gives z, a while another gives a, z. `ReleaseSchema.schema` instead applies **all** accepted changes to the same stored base. Each record retains its original fields in order, then its additions sorted by name. Either discovery order now gives a, z.

A target mismatch in `evolve_in_schema` causes a new inference without the target. `propose` compares with the latest version under a file lock. A field absent from the chunk or seen only as null can fit. A new field can be added, and one newly introduced as Null can later be typed. A field already Null in the stored schema getting a value, or an existing scalar turning into a list, is a conflict.

Both sets share `releases/{release}/schema/claims.json`. In auto mode compatible additions advance the log. Strict mode records proposals and stops. Review with `just show-schema 20260928`. Only after reviewing **all** pending changes, `just accept-schema 20260928` accepts them together. Resume with unchanged inputs. After a release, `just promote-schema 20260928` writes source schema files for review. It is separate from publishing a dataset.

Version zero needs no tag. Later files carry `wikidata.schema_version`. Earlier files can keep their version until a merge needs a common schema. Finalise freezes a version per set. Check the tag and schema together. Two valid intermediate files needn’t yet have identical schemas.

## The older reference layout

The [older source](../guide/source-copy.md) embeds multilingual labels. Genson can extract maps keyed by id, property or unit. `lookup_to_long` gives field, ref, language and label. That accounts for the lookup in the six-table edition.

There’s a problem rebuilding that edition now. Compare the two reference types before looking at any values.

```text
older     [ [ {key, value: [snak]} ] ]
release   [ {hash, snaks: [ {key, value: [snak]} ], snaks-order} ]
```

In this revision `canonical_coordinates` visits the reference child as a struct with a `snaks` field. In the first line that child is itself a list. This can raise `AttributeError` even for an empty list. Flattening the statements separately reaches a second failure in `claims_refs.write_refs`. It tries to take the same field before checking whether to write a sidecar at all.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/process.py` | `212c0c50889ba7ec85bf71a19f15b3f4029e8bebc593faa0f1873061e198da92` |
    | `src/wikidata/claims_build.py` | `614dd65d70a778be8187e55a38f2f804ae552a9278a2db29c30b00a172074daa` |
    | `src/wikidata/claims_refs.py` | `b686d14de789428a1c5a52bd480f92a208804a22451786e9b3c054854c9ec312` |
    | `src/wikidata/claims_numeric.py` | `ddea86ea86e4be2554b9bc17da330bf4a6ba02c79fd6810a8c4ca442d165583e` |
    | `src/wikidata/claims_schema.py` | `5d9f49b8f0d31fb7ee6917743081b6c4af7eda919db8b323c0850cd85444db0a` |
    | `src/wikidata/entities_build.py` | `662171b531ab490d4b303c7a4e2e688a37ec68f4b94af79e2376fde53ccafcff` |
    | `src/wikidata/release_schema.py` | `405b1fab022c63b563bbb37f78292aa4b64bed875339b1afaf8defcbacb37771` |
    | `src/wikidata/schema_evolution.py` | `3d1fc76dfa1303028447e56bb89ce5ba32407ce85e70e2a8dea6a01c9ed4211e` |
    | `src/wikidata/partitioning/claims.py` | `9383cbc6cc728a052773e3b457e1328f429fcae69c2ecffb67b47372d1cd237b` |
    | `reshape/src/claims_arrow.rs` | `fe884f585eabfe17a149f88395ff5514da3b1b248288c7bf8f8b9cc9cb6ea231` |
