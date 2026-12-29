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

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/cross_run.py` | `ac8a997d0bf5b89794fc05f00fbe56c94c04bd07dd64e8bd9cec08e07e8827f2` |
    | `src/wikidata/handover.py` | `d55d3f82b3d4a3781752bf2f79432059d9b49cf7502e33c3f86819030c7b36bd` |
    | `src/wikidata/claims_labels.py` | `6690eecdde6abe0a0155c67e40dde6b84c8795a99b13c0fa479b4cfb86aca760` |
    | `src/wikidata/compact.py` | `74bf50c122b73265bdcb3cb9cd28524751c58b1a1647c9b85e8bce39593e0b3e` |
    | `src/wikidata/sort_by_id.py` | `e0a88b9e42ab57a5b43741373425ce7912917e1a2d41fe43e59fd93366174388` |
