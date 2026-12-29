# claims_labels

An article names an author by id. You want the author’s English name. The statement lives in scholar, but the author’s label may be in main. Take the **claims_labels of the set containing the statement**. At build time that lookup consulted both sets’ labels.

| field | Join ref to | Id used to look up the label |
|---|---|---|
| property-labels | property | the property id |
| labels | datavalue.id | the value’s id |
| unit-labels | datavalue.unit | the id after `http://www.wikidata.org/entity/` |

A property id such as P31 can be both the property and a value. Joining on ref alone can match both rows. Select the role and language as well. A quantity with unit `1` has no entity URI to look up. Even a valid ref needn’t have an English label. Use a left join to keep such statements.

## From the philippesaade copy

The older copy embedded label maps in claims. [Processing](process.md#claims) extracted them per chunk and compaction removed duplicates across a key. For the current rebuild limitation see [the older reference layout](process.md#the-older-reference-layout).

## For a release

`state/claims_labels_build.jsonl` records three stages.

1. **refs**. Take distinct property, entity value and entity unit references from main snaks, qualifiers and reference snaks. The claims writers save field and ref under `claims_refs/`. If sidecars are present and the statement counts in their metadata sum to the sorted claims row count, use their union, reconstructing id. Equal totals alone don’t establish file identity. If a missing sidecar for one statement mentioning P31 is replaced by an unrelated one for one statement mentioning P99, the count still passes. Otherwise read selected leaves from sorted claims, saving per-file work under `compact/claims_labels_build/refs/`. The result goes in `compact/claims_labels_build/refs.parquet`. Once recorded, the sidecars can go.
2. **written**. Inner join refs on id to the local labels from both sets. Eligible languages can share a join in a batch. Each language’s result has field, ref, language and label, ordered by ref then field. Where these pairs ascend strictly, there are no duplicates. Otherwise the direct path keeps first occurrences of distinct whole rows and checks the distinct count with Arrow. A stable sort by ref would leave already ordered rows in place. The code checks that identity permutation. When the rows qualify and the plan fits memory, write published parts with the sort’s writer, check them, and compare the plan from their footers. Otherwise write a group for ordinary compaction and sorting. An empty result needs no file.
3. **staged**. Ensure the repo and branch, then move any fallback groups into `compact/src/claims_labels`. The [sort](sort.md) commits and verifies both routes. The build retains refs until the table finishes, so it can rebuild changed direct parts which have no compacted source.

The inner join explains the missing English rows. To try another language, make another lookup in that language. There is no implicit fallback to mul.

## When the whole lookup is empty

A small sample can have statements in both sets and still lack a label for **every** id one of them mentions. Give each scholarly item a statement P31 → Q13442814 and include neither the property nor the class among the labelled entities. The scholar lookup has no rows in any language. The writer creates no part. On a fresh run with default cleanup, `finish_table` can then raise `FileNotFoundError` on `compact/sort/out/claims_labels` after verification of zero keys. The scholar set hasn’t finished. In that example, include Q13442814 with a label in main and the scholar lookup can write the corresponding value row. This demonstrates why a sampled input can fail even when every statement parses.

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/claims_labels.py` | `6690eecdde6abe0a0155c67e40dde6b84c8795a99b13c0fa479b4cfb86aca760` |
    | `src/wikidata/process.py` | `212c0c50889ba7ec85bf71a19f15b3f4029e8bebc593faa0f1873061e198da92` |
    | `src/wikidata/claims_refs.py` | `b686d14de789428a1c5a52bd480f92a208804a22451786e9b3c054854c9ec312` |
    | `src/wikidata/claims_schema.py` | `5d9f49b8f0d31fb7ee6917743081b6c4af7eda919db8b323c0850cd85444db0a` |
    | `src/wikidata/partitioning/claims.py` | `9383cbc6cc728a052773e3b457e1328f429fcae69c2ecffb67b47372d1cd237b` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
    | `src/wikidata/compact.py` | `74bf50c122b73265bdcb3cb9cd28524751c58b1a1647c9b85e8bce39593e0b3e` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
