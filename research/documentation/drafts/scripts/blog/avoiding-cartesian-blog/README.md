# Which labels belong together?

These scripts follow an experiment from January 2026. In that version of
the build we were trying to write one claims subset per language. Today
you can choose the language [when you read the data](../../../docs/reference/claims-labels.md).
The reason to keep a row number during the old join still comes up in
queries on nested data.

Take one statement using P31 with value Q5. Suppose we have just these labels.

| Property P31 | Value Q5 |
|---|---|
| en · instance of | fr · être humain |
| de · ist ein(e) | en · human |
| fr · nature de l’élément | es · ser humano |

In English we'd like to read “instance of” alongside “human”. Taking the
first label from each column pairs English with French. Taking the second
from each pairs German with English. The languages aren't in the same
order. They aren't even the same set.

## Nine pairs, two matches

[View 1](1_view_cartesian_intermediate.py) makes a row for each property label.
Each row still carries the list of value labels. Expanding **that** list
on each row gives three lots of three.

```text
       fr  en  es               fr  en  es
  en    ●   ●   ●          en    ·   ●   ·
  de    ●   ●   ●    →     de    ·   ·   ·
  fr    ●   ●   ●          fr    ●   ·   ·
```

The filter in [compare_perf.py](compare_perf.py) keeps the pairs on the
right. There is no German label for Q5 in this example, so we have lost
the German property label. A reader interested in the statement might
still find “ist ein(e) Q5” useful.

If we do want just the matches, we know enough to discard German before
looking up any text. [View 2](2_view_dv_langs.py) gets the list
`[fr, en, es]`. [View 3](3_view_divergence_point.py) tests each property
language against it. For English and French we can now find a value
label by looking through the original list. That's what `map_elements`
does here. It calls a Python function for each surviving row.

## Why a row number?

A second statement can also have an English label for its value. If we
expand the two columns separately and join on language, **either** of
the English labels can match the first statement. Number the statements
before expanding either column, carry the number with each label, and
join on **number and language**. That's the
[join in the January implementation](https://github.com/lmmx/wikidata-pq/blob/ca007052687855cb9aa808887423c03368e0fba0/src/wikidata/partitioning/claims.py#L48-L89).
The number is local to these two expansions. It isn't an entity id.

For a statement with *p* property labels and *v* value labels, the first
method forms *p × v* candidate pairs. The join can take *p* rows on one
side and *v* on the other. For each language it returns one row per pair
with that language on **this** statement, exactly the pairs the filter
kept. This counts real labels. An empty or absent list supplies no
matching language. Equal-key joins can still return many rows.

Suppose the property has one English label and the value list contains
`(en, one)` and `(en, two)`. Both the join and the filtered product give
two rows. The Python search stops at `one`. Repeating a key is an
artificial test of the list representation. With a single label per
language, the three methods agree on the pairs.

## What happened to the German row?

In [a later version](https://github.com/lmmx/wikidata-pq/blob/d298a7a1b2cd30db2e80611b002ba845ea0de90d/src/wikidata/partitioning/claims.py#L45-L80)
a statement went into each language in which the **subject** or the
**property** had a label. Monolingual text also went into its own
language. Value and unit labels could then be missing. If the subject
in our example has just an Italian label, the four languages are de,
en, fr and it. The Spanish value label alone doesn't put the statement
in es. Without either a property or subject label, an item-valued
statement can miss every subset.

Even for a subject with very few labels, a property such as P31 could
put the statement in a great many subsets. See [the September
measurement](../../../docs/journal/2026-09-26-claims-unsplit.md).
The [change that followed](https://github.com/lmmx/wikidata-pq/blob/1f7aeac87d66dd459a78801e8fc36f50aaa78430/src/wikidata/partitioning/claims.py)
kept the statement once. With the dump layout, select your language
in `claims_labels` and look up the property and value separately by
role and id. A left join can keep the id even where the label is
missing.

## Replaying the examples

[View 0](0_view_base_df.py) shows what the scripts call a base row.
They expect `results/claims/chunk_0-00400-of-00546.parquet` relative
to the working directory, with nested `claims` including both label
lists. That input isn’t tracked. A current `claims/all` file is
already at statement level. The views also take different samples.
0 and 2 take the first one and three rows respectively. 1 and 3
first select item and property datatypes and take the first of those.

[View 4](4_view_final_shape.py) takes five after that filter and needs
`scripts/` on `PYTHONPATH` to import `debug_claims5`, which runs a
comparison at import. It compares the schemas of three selected columns
and displays ten rows. `compare_perf.py` takes up to *n* base rows
**before** filtering, times two transformations of a collected frame
and compares row counts. [debug_claims_map_elems.py](debug_claims_map_elems.py)
filters **before** limiting. It times lazy queries through collection
and checks ten sorted rows in four columns if the counts agree.

A change on row eleven can pass those checks. A different order among
equal sort keys can give a warning for identical rows. To check an
alternative, carry a statement number through each path, then compare
all the label pairs per statement, including repetitions. The two
scripts time different amounts of work. Neither times a release.
