# wikidata-pq

If you want the English names of items in Wikidata, the JSON dump has them. It also has their names in every other language, every statement about them and the references for each statement. You would have to read through the lot.

wikidata-pq does that reading once for a release, one of Wikidata’s dated dumps. It writes the names to Parquet, with the English ones together in `labels/en`. Now you can take just that folder. Within it the rows are in string order of id, so a reader that uses Parquet statistics can skip row groups whose range misses the id you asked for.

## What it produces

There are two sets. An item with an “instance of” statement for a [scholarly class](reference/dump.md#scholarly-works) goes into the scholarly set. The rest go into the main set. Look in both for all of Wikidata. Under [permutans](https://huggingface.co/permutans) the repo names are `wikidata-{table}` and `wikidata-scholar-{table}`.

| Table | What a row gives you | Folder |
|---|---|---|
| labels | an entity’s name in one language | language |
| descriptions | its description in that language | language |
| aliases | one other name | language |
| links | its page on a site, with the title and badges | site |
| entities | the entity’s own fields, including page and revision ids | all |
| claims | one statement, including its rank, qualifiers and references | all |
| claims_labels | a label for an id used by the set’s claims, with its role | language |

A statement about an article can name an author in the other set. So when we look up the names used in a set’s claims, we need the labels from **both**. That’s why the sets can be processed separately but have to meet again at [finalise](reference/finalise.md).

## How it runs

```mermaid
flowchart TD
  D[download-dump] --> S[split-dump]
  S --> M[main groups]
  S --> A[scholar groups]
  M --> L[main sorted labels]
  A --> R[scholar sorted labels]
  M --> C[main claims refs]
  A --> T[scholar claims refs]
  C --> X[main claims_labels]
  T --> Y[scholar claims_labels]
  L --> X
  R --> X
  L --> Y
  R --> Y
```

These are data dependencies. A split can start while the download is still coming in. The groups go to build branches. After both sets finish, including their cards, the release recipe [promotes](reference/hub.md) one repo at a time. Use a common release tag for a reproducible read.

## Where to read next

- [User guide](guide/index.md) for building and resuming a release.
- [Reference](reference/index.md) for the files, algorithms and checks.
- [Changelog](changelog.md) and [About](about.md) for dates and provenance.
