# Hub branches and promotion

## The build branch

The two sets use the same branch name, `build-{release}`, in separate dataset repos. On first creation `ensure_build_branch` branches from main and then requests deletion of everything except `README.md` and `.gitattributes`. A branch already there is left alone. If creation succeeded but that deletion failed, check for old files before resuming. The branch’s existence alone cannot distinguish that state from work in progress.

## Promotion

`promote-release` requires a release and the set’s `state/finalise.done`. For the main set the command also requires `WIKIDATA_PREVIOUS_RELEASE`. Use the previous date appropriate to each set, for example `just promote-release 20260928 20260507 main` for a first update from the older build.

For each table, `promote` checks **tag names**. The new release tag already present skips the repo, even if main has since moved. Otherwise the build branch must exist. Files other than the two kept names count as data. If main has data, even for scholar, the previous date is required. A missing previous tag is created there. An existing tag is left where it is.

The operations copy the build data and README from the branch, then delete stale data on main, in batches of at most 1,000 operations. With 1,000 copies and one deletion, the old file is still there after the first commit. Only after the commits does the code tag main with the release and delete the build branch. If deletion alone fails, a retry skips that repo.

A reader who needs the same release across tables should check that all the tags exist and request the tag in every read, e.g. `load_dataset("permutans/wikidata-labels", "en", revision="20260928", split="train")` for a repo with that release and config. During promotion main can contain a mixture of releases. A tag name alone says nothing about which files an operator put under it.
