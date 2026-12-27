# 2026-12-26: Commit attribution made a CI check, and what it found already published

CLAUDE.md's attribution rule was a convention. The check in `docs/ops/attribution-gate.md`
now reads every commit a pull request or a push to master introduces, and the pull request's
live title and body.

## Already published, and left as it is

All 504 commits of master at c757354 were scanned, and every other branch, every pull
request's commits (`refs/pull/*/head`), the tags, and the titles and bodies of all 245
pull requests.

| where | found |
|---|---|
| master | 2 commits: `9c54898f` (#17) and `f976afe2` (#18), both of 22 October |
| pull request commits not on master | 5, on #17 and #18: the source of the two above |
| other branches, tags | none |
| author or committer identities | none: the owner's, GitHub's on squash merges, and github-actions[bot] |
| pull request titles | none |
| pull request bodies | 88 with a generated footer, 61 of them with a session link; 63 were merged, and #255 and #256 are open |

The two commits carry co-author and session trailers. Each squash merge took its message
from its pull request's commits, GitHub's default here. Published history is not rewritten,
so they stay. The check reads only what a pull request or a push introduces, so they do not
fail it.

## The first design did not run

#257 put the check on `pull_request_target`, so that a pull request could not edit its own
check. GitHub has blocked that event by default in public repositories since 2 December 2026,
so every pull request run failed at startup, while the audit of pushes to master worked. The
way round it was an Actions policy and a ruleset, which are settings. lmmx/upigz had met the
same block and starts the check through `workflow_run`, which is also taken from master and
needs no setting. Its design replaced this one on 27 December 2026.
