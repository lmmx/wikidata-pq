# The attribution check

No commit and no pull request carries AI attribution (CLAUDE.md, Attribution). Agents write compliant
commits in the first place. This is how that is checked, and what the checks can't do. Adapted
from lmmx/upigz's check (its #25, #28 and #29), itself from lmmx/mibz2's.

## Three checks

1. **Locally, before every push.** It reads every commit about to be pushed:

   ```bash
   python3 .github/attribution/check_ai_attribution.py range origin/master..HEAD
   ```

2. **On every PR.** The commit status `no-ai-attribution` on its head, renewed when the PR is
   opened, pushed to, reopened or edited. No PR merges without it green. No agent has an
   exception: a PR that changes the check itself is red by design, and only Louis merges it.
3. **After every push to master.** The same workflow audits each commit the push introduced, a
   merge's second parent included, and marks master's new commit green or red. Whoever pushed looks
   at it.

A direct push to master is an ordinary commit: check 1, `git push origin master`, then check 3
by itself. No other branch, no setting, and nothing to wait for. GitHub starts no workflow for a
push made with `GITHUB_TOKEN`, so a workflow's own push gets no audit. None here pushes to
master: the bench, the site and the run signals push to `bench-results`, `gh-pages` and tags,
which nothing here touches.

**If a violation is found on a shared branch,** it is reported to Louis. History is not rewritten.

## What is checked

- **Every commit:** author, committer and the whole message. On a PR that is everything the head
  would bring to master (`master..head`), whatever branch the PR targets.
- **Every open PR at that head:** its title and body, read live. A footer that an integration
  appended to the body, or a hidden marker at its head, is stripped first. Only whole generated
  lines at either end are: prose that mentions one is kept, and may be refused. The title is never edited.
- **Text:** AI co-author trailers, session trailers and links, and "Generated with/by" lines
  (`PATTERN` in `.github/attribution/strip_ai_footer.py`). A co-author who is a person passes. So
  does `[pre-commit.ci skip]`, but `[skip ci]` and its like fail, since they would skip check 3.
- **Identities:** locally and on this repository's PRs, only the owner's, `github-actions[bot]`'s
  and `pre-commit-ci[bot]`'s, with `GitHub` as the committer of its own merges and web edits. On a
  fork's PR, and in the audit of master, any but an AI tool's.
- **The check itself:** a PR that changes its workflows or `.github/attribution/` fails, and
  so does one with another workflow that names the status. An agent never
  merges such a PR. It leaves the merge to Louis, with an independent review, and says whether
  the run's log has any other error: the same red could hide real attribution.
- **Unreadable is a failure:** an API error, a missing commit, a shallow clone, an empty range, a
  NUL in a commit.

## Whose code decides

A PR's verdict comes from master's copy of the check. `attribution-request.yml` runs on the PR and
decides nothing; GitHub then starts `no-ai-attribution.yml` from master (`workflow_run`), which
reads the PR's commit as data and runs nothing of the PR's. A PR that stops the first workflow
gets no status, which is not green.

If a status is missing, ask for it by hand:

```bash
gh api -X POST repos/lmmx/wikidata-pq/actions/workflows/no-ai-attribution.yml/dispatches \
  -f ref=master -f "inputs[sha]=<the full head SHA>"
```

To repeat an audit of master, re-run its own run instead. Asked for by hand, a commit already on
master introduces nothing, and fails.

## What it can't do

**Nothing on GitHub blocks a violation.** There is no ruleset or Actions policy, by Louis's
decision of 27 December 2026: a required status would also refuse ordinary pushes to master. So:

- **A push to master is not stopped.** Check 1 is the only one that comes before it, and it
  depends on being run. The audit reports a violation once it is already public.
- **A red or missing status doesn't stop a merge.** Whoever merges has to look at it.
- **A green status can be out of date.** After an edit to the title or body, the old one stands
  until the new run starts. With a merge conflict GitHub starts no run at all, so an edit then
  leaves the old one in place. Re-running the asking workflow doesn't renew it: ask by hand.
- **A PR opened before `attribution-request.yml` reached master may not ask by itself.** GitHub
  runs that workflow from its test merge of the PR, and doesn't always remake the merge when
  master moves (seen on upigz's #23). A push to the PR remakes it; or ask by hand.
  A PR between two old branches doesn't ask until one of them has the file, or the PR is moved to master.
- **A job can be named `no-ai-attribution`** and pass, beside the status. The status is the one
  listed by `gh api repos/lmmx/wikidata-pq/commits/<sha>/status`. The check fails a PR with another
  workflow file that contains that name, but a workflow can build the name so that it isn't found.
- **The merge message is judged only by the audit,** unless it is checked first:
  `printf '%s\n\n%s\n' "$TITLE" "$MESSAGE" | python3 .github/attribution/check_ai_attribution.py message`.
- **A push whose last message says `[skip ci]` gets no audit.** Check 1 refuses such a message.
- **The audit reads the pushed commit's own copy of the workflow,** and master's scripts, so a
  direct push that changes the check is audited by the changed one.
- **Other branches are not audited** until a PR is opened from them.
- **A forged status** is possible for anyone who can push here, from a workflow given
  `statuses: write`, or with a token of their own.
- **An unknown identity on master** that isn't an AI tool's passes the audit, because a fork's
  contributor looks the same.
