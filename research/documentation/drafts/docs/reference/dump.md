# Dump and routing

`download-dump`, `split-dump` and `dump.run_route()` take one release, with `WIKIDATA_SCHOLAR` unset. There is one input for both sets.

## Download

`latest_release()` looks through dated directories newest first for the chosen filename. Finding a name in the listing doesn’t verify a download. `download()` checks `wikidata-{date}-md5sums.txt` at dumps.wikimedia.org even when `WIKIDATA_DUMPS_URL` supplies a mirror for the data. It checks an existing completed file, too. If that file doesn’t match, the command stops and leaves it in place.

A new download asks for the length, then for 32 MiB ranges over one to three connections (three by default). They can finish out of order. Only the next range in order is appended to `.part`, so the length on disk tells a new process where to resume, and a split can read the same prefix. The lookahead is two pieces per connection. Allow for other connections sharing the same IP. Range transport failures back off up to a minute. A 429 or 503 uses a numeric Retry-After or a minute. A server ignoring a range can stop the download.

A matching MD5 lets the downloader rename the part into place. A mismatch moves the part aside as `.bad` and writes `dump/download.failed`. The [recovery](../guide/monitoring.md#when-a-run-stops) then depends on whether either set has taken a chunk.

## Split

The feeder reads compressed bytes, waiting at the end of a growing part. For bz2 the default reader is `wikidata_reshape.Bz2Decoder` backed by mibz2. Its worker request defaults to the available physical core count capped at four (logical fallback). See the log for the decoder’s own count. `WIKIDATA_BZ2_DECODER=lbzip2` selects the external command. For gz the split tries igzip, pigz, gzip. None of these choices changes the unit being read, one entity per line in the dump array.

`split()` assigns batches of up to 10,000 lines to a **thread** pool. The default worker count is the logical CPU count less two, at least one. The input queue uses a 4 GiB threshold, reduced to at most 512 MiB times the worker count once that many batches are pending. One batch can enter an empty queue even if larger. Decoded tables, writers and the decoder need memory too.

### What is in a chunk?

`entity_row` describes the logical row. `reshape(lines)` returns the frame, mismatch count and sets of fields seen. A map written as `[]` is treated as empty. Labels and descriptions keep each language key and its value, aliases the list of values. An unexpected term shape or a language that disagrees with its key can count towards `mismatched_terms` in the split manifest. Sitelinks keep site, title and badges. For a snak, the part of a statement giving a property and its value, `datavalue.value` becomes `datavalue` and its type goes in `datavalue_type`. The entity’s other fields go in `entity`.

That’s also the layout you can ask for with all three split builders set to `json`. Ordinarily the split can write tables while it still has the rows to hand. For a part where all succeed, **only id** remains in `chunk_N.parquet` (the part writer uses zstd level 3). Look beside it.

| Columns omitted from the part | What took their place | Manifest entry |
|---|---|---|
| claims | statement file | claims_bytes |
| entity | entities file | entities_bytes |
| labels, descriptions, aliases, sitelinks | four tables, each with a key index and a file if nonempty | terms_bytes by table |

`claims_build.reshape_built` can build claims and terms during the compiled scan. It can retry without the terms, then fall back to text. `route_parts` can still build tables from that text. If the terms can’t be built for a part, all four columns stay together. Look for `claims_json`, `terms_json` or `entities_json` for the reasons. Unexpected entity or sitelink fields outside `EXPECTED_FIELDS` stop a manifest **reader**. A completed split alone doesn’t certify the schema.

## Scholarly works

An “instance of” (P31) main snak with an item value in `scholarly.SCHOLARLY_CLASSES` puts the whole entity in scholar. The list has 43 ids, including Q13442814 (scholarly article), Q187685 (doctoral thesis) and Q23927052 (conference paper). It grew out of the comparison with the older copy in `scripts/p31_survey.py`. There is no subclass traversal or rank filter. A deprecated main statement can count. A P31 in a qualifier alone cannot.

The compiled scan checks matches, even though it can guess the likely set from the first P31 to prepare storage. Otherwise `is_scholarly` matches the reshaped claims text. Both target the dump layout. For example, the regex expects an item object beginning with `entity-type`, `numeric-id`, `id`, in that order. Moving `id` to the front can change this answer even for an equivalent JSON object.

## Route

Take four invented rows, two to a batch for illustration. Only Q3 has the qualifying P31. Read down each column to see the numbering in that directory.

```text
split                 main             scholar
0   Q2 Q10     →      0   Q2 Q10       ·
1   Q3 Q4      →      1   Q4           0   Q3
```

Scholar chunk 0 therefore has `split_chunk: 1`. Empty parts have no number. The split writes parts under `routed/`. It records batches in order in the main `data/manifest.split.jsonl`. As soon as a prefix is ready, `_Numbering` places the files under each set’s numbers before appending to its `manifest.jsonl`. A follower (`SetManifest.update`) takes only complete newline-terminated entries and returns the new rows and a completion flag.

The split also records an order census. Within each of eight shards (fourth SHA-1 byte of the id modulo eight) it compares Q numbers with the largest previously seen. It separates numbers below 10,000 and counts lags greater than 10,000 separately. This measures how far ids arrive out of sequence. No part of the [published sort](sort.md) relies on future ids respecting that margin.

A restart reads through the compressed stream again and skips writing batches in the split log. The main `split.done` is written **before** `route()`. Route finishes both manifests and markers, including `route.done`. For an older, unsplit-by-set layout it can still route whole chunks with eight processes and log them in `route.jsonl` before removal. Ordinary `split_manifest()` requires both markers.

## The pull step for a release

`check_chunk` checks a local part, its declared tables and indexes before processing. It checks recorded sizes and, where available, SHA-256 values, recording them for [group close](push.md#files-changed-on-disk). An older manifest without digests gives less protection. Replacing one byte keeps the size. At step PULL it checks again, looking also in results for files already moved. From PROCESS onwards that input check no longer runs.

For a refused input, stop both sets before recovery. Preserve the checked dump, manifests, state and logs. Reproduce the split from the same bytes, code and settings in an isolated directory, and compare the set numbers and recorded digests before restoring affected inputs. Account for files already placed in results at PULL. Leaving `split.done` in the working directory and simply repeating split won’t repair an input. Damage discovered later needs [different checks](push.md#files-changed-on-disk).

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/scholarly.py` | `29a2d326b616c6334b65b0121ca8299964a3b1de057bf4ee71e2bb51c1aef9f8` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/claims_build.py` | `614dd65d70a778be8187e55a38f2f804ae552a9278a2db29c30b00a172074daa` |
    | `src/wikidata/claims_numeric.py` | `ddea86ea86e4be2554b9bc17da330bf4a6ba02c79fd6810a8c4ca442d165583e` |
    | `src/wikidata/entities_build.py` | `662171b531ab490d4b303c7a4e2e688a37ec68f4b94af79e2376fde53ccafcff` |
    | `src/wikidata/release_schema.py` | `405b1fab022c63b563bbb37f78292aa4b64bed875339b1afaf8defcbacb37771` |
    | `src/wikidata/schema_evolution.py` | `3d1fc76dfa1303028447e56bb89ce5ba32407ce85e70e2a8dea6a01c9ed4211e` |
    | `reshape/src/lib.rs` | `28ddf10a983537dbcba358eca9986b0a240cc89761e3103e8335f218f11f7de3` |
    | `reshape/src/bz2_py.rs` | `18c4000700e3ec832e4d44762f37c1d9f5082ffe3cad448f21740dc207277e87` |
    | `reshape/src/scan.rs` | `97dbdc6b6f5ab3d065c4b8e785aca0c5e642f3c47fdafe422cdabc13069b893e` |
    | `reshape/src/claims.rs` | `015c87b5fe5539720ec85676ed5c0ceafe3cf1a47863405727765944252325db` |
    | `reshape/src/snaks.rs` | `0e1f8fb3b6e856ec36300ea30fe75d2bba50cd7f8081a8af09f9a8e19306a5a9` |
    | `reshape/src/terms.rs` | `2128fc7e63e217056f40b9ea3784db46d85ff1671be21ebba4fc9f257c96f2c0` |
