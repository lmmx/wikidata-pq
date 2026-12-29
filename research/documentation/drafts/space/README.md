---
title: Wikidata ID Features
emoji: 🪆
colorFrom: indigo
colorTo: pink
sdk: static
app_file: index.html
pinned: false
license: cc0-1.0
short_description: Explore patterns in Wikidata’s external identifiers
datasets:
- permutans/wikidata-id-matryoshka-sae-features
---

Search for **Kalman filter** or enter **Q846780**. Which other items would you find from its external identifiers alone? Follow a feature to see the properties that gave it its name. Compare neighbours with the kind filter on and off.

The page reads [the tables](https://huggingface.co/datasets/permutans/wikidata-id-matryoshka-sae-features) in the browser with [hyparquet](https://github.com/hyparam/hyparquet). It requests byte ranges and uses a file’s statistics to pick row groups. It loads the feature table and, when needed, the class table in full. It also asks **Wikidata directly** for links, some labels and descriptions, statement checks and statement searches. Those requests can disclose the ids you’re exploring. Live statements can differ from the dump used for training.

For a local copy or mirror, serve byte ranges. On a file larger than 1 MiB the first request needs the **end** of the file. A server returning the whole file instead can cause a footer error. A failed open can stay cached and a long session can retain more than six million feature postings. Reloading starts a new reader.

## What to try

- Pick a run or use `?run=v0#item=Q846780`. The page defaults to the last entry in the dataset’s `runs.json`. Changing runs keeps the current address fragment. Feature numbers are local to a run. If a run has no release field the page shows 2026-05-07, the date used for the earlier copy.
- Enter at least three characters of a name, or a Q id. Enable aliases to include English and multilingual aliases. Name search reads up to three row groups per prefix and returns at most 40 different ids. Another exact match can be in a later group. With several words it can use the last words to match the English description. Type suggestions become available after the classes load.
- A missing code has several possible causes. The subject might be absent from the run, have too few retained properties or have no activation above the export threshold. Its current Wikidata page can still have statements.
- With **Same kind by default**, the first offered kind starts selected. Additional kinds narrow the list together. Choosing **anything** clears the kind selection. You can also pin property/value pairs from the live links. The app tries the first 200 candidates matching the kinds and, if needed, up to 1,000, plus cached results. A failed request can leave matches out.
- **Under this type** follows direct members and continues through subclass links for up to three levels, stopping at 500 results. The view shows up to 60 when the subject has a code, up to 200 otherwise. The separate Wikidata statement search requests up to 1,000 hits.

## What the score measures

To find a neighbour the page needs the other ids active on the same features. A feature on millions of subjects would mean reading a very long list. The page skips features on more than 250,000 and uses at most 16 of the remaining ones, heaviest first. A dot means the other item shares that column’s feature. The feature name describes decoder coefficients. It needn’t be an identifier the two items have in common.

The score adds the products of the two normalised weights on those selected features. The other item’s fraction is rounded in the stored list. The lengths used for normalisation still include **all** the weights. This is an approximation to cosine, so a shared feature outside the selection contributes nothing. The default list displays up to 40 matches. See [the SQL examples](https://huggingface.co/datasets/permutans/wikidata-id-matryoshka-sae-features#queries) and [training notes](https://github.com/lmmx/wikidata-pq/tree/master/sae) for other ways of comparing the codes.
