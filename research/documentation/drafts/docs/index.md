# wikidata-pq

Say you want to look up a few items by id and give their English names. The Wikidata dump has the labels. To find yours you’d have to read past all the other languages, the statements about the items and the references for those statements.

wikidata-pq does that reading once for a release, one of Wikidata’s dated dumps. It writes the names to Parquet with the explicit English labels together in `labels/en`. Within that folder the rows are in string order of id, so a reader that uses Parquet statistics can skip row groups whose range misses the id you asked for.

An item may have a name in `mul`, the default for several languages, and none in English. If you’d like that name in the absence of an English one, read `labels/mul` as well and try the same id there.

## What it produces

There are two sets. When the [dump reader](reference/dump.md#scholarly-works) recognises an “instance of” statement for a listed scholarly class, it puts the whole entity in the scholarly set. The rest go into the main set. Look in both to cover the dump. Under [permutans](https://huggingface.co/permutans) the repo names are `wikidata-{table}` and `wikidata-scholar-{table}`.

| Table | What a row gives you | Folder |
|---|---|---|
| labels | an entity’s name in one language | language |
| descriptions | its description in that language | language |
| aliases | an alternative name, sometimes a [null](reference/partitioning.md#preparing-each-table) | language |
| links | its page on a site, with the title and badges | site |
| entities | the entity’s own fields, including page and revision ids | all |
| claims | one statement, including its rank, qualifiers and references | all |
| claims_labels | a label for an id used by the set’s claims, with its role | language |

A statement about an article can name an author in the other set. To give names to the ids used in the article’s claims we need the labels of **both** sets. Those statements still belong to the scholarly set. Read down either column to see which inputs go into that set’s `claims_labels`.

```text
                     claims_labels
                     main  scholar
ids in main claims     ●      ·
ids in scholar claims  ·      ●
main labels            ●      ●
scholar labels         ●      ●
```

The [list of ids](reference/claims-labels.md#for-a-release) can come from files saved while writing claims, or from the sorted claims themselves. The need for both sets of labels is why the two builds have to meet again at [finalise](reference/finalise.md).

## How it runs

```mermaid
flowchart TD
  D[download-dump] --> S["split-dump<br/>including routing"]
  S --> A["run-release<br/>scholar"]
  S --> M["run-release<br/>main"]
  M --> F["finalise<br/>both sets"]
  A --> F
  F --> P["promote-release<br/>one set at a time"]
```

These are the dependencies for a whole release. The [release recipe](guide/release.md#4-just-release) starts after the split. It runs scholar then main, uploading [groups](reference/push.md) to build branches. After finalise, including the cards, it [promotes](reference/hub.md) main then scholar, one repo at a time. Use a common release tag for a reproducible read.

The arrows don’t tell you when work can start. For example, a split can begin while the download is still coming in. Both sets can start processing as soon as they have chunks. See [starting earlier](guide/release.md#starting-the-processing-earlier).

## Where to read next

- [User guide](guide/index.md) for building and resuming a release.
- [Reference](reference/index.md) for the files, algorithms and checks.
- [Changelog](changelog.md) and [About](about.md) for dates and provenance.
