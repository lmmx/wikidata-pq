# Finalise

`finalise-wikidata` calls `main.finalise` for one set. It checks for remaining incomplete chunks and unfinished groups in state. These checks presuppose a correctly initialised run. They don’t validate the completeness of the dump.

## Order for a release

The first pass takes each ordinary table through [local compaction](compact.md) and [sorting](sort.md). Claims normally go first so their large sort can run before the other local copies accumulate. `WIKIDATA_FINALISE_CLAIMS_LAST=1` moves them behind the other ordinary tables.

A table can be **written** locally while its predecessor is still uploading. The committer normally takes two tables at once, each with its own repo, and returns finished tables to the parent in submission order. The parent collects refs when claims are done and, with cleanup enabled, removes the local claims copy. This can happen after another table has started. Setting the pending upload limit to zero makes these commits synchronous.

The next table, [claims_labels](claims-labels.md), needs the other set’s labels. In cross-run mode we can wait for an active run there. If its labels aren’t done, mark the handoff in that mode, join outstanding commits and return without a new `finalise.done`. Otherwise wait for our own labels and claims, build claims_labels and take it through the same stage bookkeeping, including its directly written parts.

After the last handoff and outstanding commits, update stale figures, render and push changed [cards](cards.md), then write `state/finalise.done`. A successful process exit can therefore mean either a handoff or completion. Only the latter marker permits [promotion](hub.md).

For a small sample, check that each set can [find at least one label](claims-labels.md#when-the-whole-lookup-is-empty) for its refs. Even after a message verifying zero keys, cleanup can fail on a missing sort directory. Check both sets’ markers.

## Running both sets

`finalise-release-runs` starts main, scholar, main. It watches for the preceding run’s written marker or successful exit, waits for every process it started and propagates failure. The optional `--after FILE` gate requires a zero exit status in the file before starting scholar. In the default overlapping mode a lock serialises runs of the same set and each can throttle new tables on the other’s pending bytes. See [the recipes](../guide/release.md#finalise-release) for the serial option.

## Without a release

If it gets through processing, `main.run` calls finalise itself. See the [older claims failure](process.md#the-older-reference-layout). For each of the six tables in enum order compact then sort, including the lookup extracted from the source claims. Wait for commits before the figures and cards. This path targets main directly.
