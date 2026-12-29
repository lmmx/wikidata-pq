# Build a release

Choose a dump date and find out what release each target repo’s `main` currently holds. They answer different questions. The first names the new files. The second is the tag you are about to give the old ones. The recipe takes one previous date for both sets. If those histories differ, check the tags and use the [individual promotion commands](../reference/hub.md) with the right previous release for each.

## 1. Download

After [setup](setup.md), with `WIKIDATA_SCHOLAR` unset, list the latest available date in your chosen format. The dates below illustrate the first transition from the older build. Substitute dates you’ve checked.

```sh
just latest-dump
just download-dump 20260928
just split-dump 20260928
```

Download resumes a partial file and checks the complete dump against Wikimedia’s MD5 before renaming it. The default is bz2 over up to three connections. A mirror can supply the bytes. Use the same [format and settings](../reference/config.md) throughout. To run both commands together, use `just download-split 20260928` in place of the last two lines. The split follows the growing file.

## 2. Split and route

A full batch has 10,000 entities. Its scholarly articles and other [scholarly works](../reference/dump.md#scholarly-works) go to `releases/20260928-scholar/data/`. Its remaining entities go to `releases/20260928/data/`. Each set numbers its own nonempty parts. Check the two manifests and `route.done` in both directories before a separate run.

The split normally finishes the routing itself. If it wrote `split.done` but stopped before finishing the route, repeating the split alone returns immediately. Use `just route-release 20260928` to finish routing after resolving the interruption. Keep the dump for a possible re-split.

## 3. Build and publish

This command writes to the Hub, replaces files on **main** and tags them. Run it only after checking the destination and previous date.

```sh
just release 20260928 20260507
```

### run-release

The recipe runs `just run-release 20260928 scholar`, then `just run-release 20260928 main`. Each processes numbered chunks and uploads [groups](../reference/push.md) to the table repos’ `build-20260928` branches. The split may already have written most of the tables. A release builds its seventh table, `claims_labels`, during finalise.

### finalise-release

Suppose an article names an author. To give the author’s name alongside the scholar claims, we may need the main labels. The converse is possible too. So the default `finalise-release-runs` schedules **main, scholar, main**. Each can start after the preceding run hands off its last table or finishes successfully. Commits can still be going on. The two main runs share a lock in this mode.

On a fresh build the first main run can return successfully with the other labels still missing. Scholar can then build its own `claims_labels` and the last main run can finish. Look for `state/finalise.done` on **both** sides. With `WIKIDATA_FINALISE_CROSS_RUN=0` the recipe calls `just finalise-release 20260928 main`, then the scholar and main variants, serially. See [Finalise](../reference/finalise.md).

### promote-release

Finally the recipe runs `just promote-release 20260928 20260507 main`, then its scholar equivalent. [Promotion](../reference/hub.md) proceeds repo by repo. Check tags in every repo before announcing a release.

## Starting the processing earlier

For an overlapping build start here instead of step 1’s download and split. The first command already uploads to build branches. The second completes the sequence, including publication.

```sh
just overlap-release 20260928
just release 20260928 20260507
```

The two runs follow the split as it numbers chunks. Each gets `WIKIDATA_OVERLAP_WORKERS` workers (default 2) at nice 10. By default main can start finalise as soon as its run succeeds. Scholar finalise also waits for the scholar processor’s success. With cross-run overlap off, only the first main finalise runs early. With `WIKIDATA_FINALISE_EARLY=0`, all finalisation waits for the release command. Overlap itself never promotes. After an interruption, [check the ledgers first](monitoring.md).

??? info "Documented against"
    Commit `d5caf136` (2026-12-29). See [About these docs](../about.md) to check for changes.

    | File | SHA-256 |
    |---|---|
    | `Justfile` | `b043d721a59e7dd9ab8528d59dcb4a0cf169db047f2bfbdf06962f2d7f8163d3` |
    | `src/wikidata/dump.py` | `8011b03972089bea9faa12ba31a70ae014f55cf184bdcecea6bd73f532585ac9` |
    | `src/wikidata/main.py` | `e67277dd258ed5bd8f57794b1c399e355b986b554bf3531671a977c128df7de6` |
    | `src/wikidata/hub.py` | `7cbbddbea5f8ac38245f8e7c36b7bbfd942adeac7e9378de47858817b82111ff` |
    | `src/wikidata/config.py` | `6238510ef4dbc097f09b1cca080d7e5f0c09e88dbec328ef93ea0f316013ac01` |
    | `src/wikidata/cross_run.py` | `ac8a997d0bf5b89794fc05f00fbe56c94c04bd07dd64e8bd9cec08e07e8827f2` |
    | `src/wikidata/state.py` | `ce82baa0f38e3ed57c495a91ad9b231c1089ea45adb4dda35424cf030f0fb53a` |
