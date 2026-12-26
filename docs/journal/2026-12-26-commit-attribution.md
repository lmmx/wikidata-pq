# 2026-12-26: Commit attribution made a CI check, and what it found already published

CLAUDE.md's attribution rule was a convention. `.github/workflows/no-ai-attribution.yml`
(ported from lmmx/mibz2) now checks every commit a pull request or a push to master
introduces, and the pull request's live title and body.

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

## Differences from mibz2's workflow

- A push is checked over its whole range (`before..after`). mibz2 checks the last commit.
  A push with no commit before it, or a forced one, fails.
- The check is a script with fixtures (`.github/check_ai_attribution.py`,
  `.github/test_ai_attribution.py`), and shares one pattern with the footer's removal.
- It runs on `pull_request_target`, so the workflow and its scripts are master's: a pull
  request that edits them is still judged by the rule before its edit. The job never checks
  out or runs anything of the pull request's.
- Only lines that are generated from end to end are stripped from a body. mibz2 removes any
  line that matches the pattern, prose that mentions a footer included. The hidden
  `claude-*-attribution` comment is stripped, and refused in a commit or a title.
- Agent identities are refused by name as well as by address, and so are the markers that
  make GitHub skip workflows, which would skip this one on master.

## What it cannot do

A merge message edited by hand is seen only once it is on master, where the check then
fails. A required check (a ruleset on master) is what makes a red or missing result hold a
merge.
