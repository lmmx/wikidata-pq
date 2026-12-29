# The attribution check

A reviewer needs the verdict for the **current head commit**. A title or body can change without a new commit. Check when the verdict ran, too. The [repository instructions](../../CLAUDE.md) give the rule on authorship and who may merge. The status reports a check. The rules for people deciding to push or merge apply even where GitHub would accept the change.

## Three checks

1. **Before a push** run the local check over the commits the push would introduce. For work based on master, with a current remote-tracking ref and complete history,

    ```bash
    python3 .github/attribution/check_ai_attribution.py range refs/remotes/origin/master..HEAD
    ```

    The command reads the requested revision range. It doesn't refresh the ref or read PRs. It fails on an empty range. For the text of a proposed merge message use `message` with the complete subject and body on standard input. That checks the message alone.

2. **For a PR** look for the commit status `no-ai-attribution` on its head. The [request](../../.github/workflows/attribution-request.yml) listens for opening, synchronising, reopening and editing. The [verdict](../../.github/workflows/no-ai-attribution.yml) starts on a request for that workflow. It can update a PR body and write commit statuses. Look for the status itself, including the linked run. The separate [rule tests](../../.github/workflows/attribution-rule.yml) exercise the check in scratch repositories when its files change.
3. **On a push to master** the audit checks the commits introduced by the push, including commits from a merge's second parent. On branch creation it checks the history from the root. This happens after the push. Check the result. If there's a problem in shared history, tell Louis. Don't rewrite it.

## What is checked

The [script](../../.github/attribution/check_ai_attribution.py) reads each commit's author, committer and entire message. Its message rules include attribution and CI-skip text. The local range check uses the strict identity list in the script. On master the post-push audit allows contributors outside the strict list, while still checking for prohibited identities. A shallow clone, malformed or missing metadata, a NUL in the commit or failure to read a required input prevents a clean verdict.

For a PR the range runs from origin’s master to the head, whatever the PR's target branch. The check looks at **all open PRs with that head**. If any is from this repo it uses the strict identity list. If all are from forks it applies the contributor rule. It applies the [footer filter](../../.github/attribution/strip_ai_footer.py) to a body, writes the stripped body when needed and re-reads the title and body. A generated line at the edge of the body can be removed. A sentence discussing it can still fail. Titles are checked as messages. Bodies get the attribution text check.

The check compares the tree a merge would give with master. A PR changing the check's three workflows or the attribution directory fails by design. So does another workflow naming the status. Only Louis merges changes to this check, with independent review. Report any other errors in the run.

## Whose code decides

The PR requests the verdict. GitHub uses the workflow on the default branch for the verdict and the job checks out master to read the scripts. It fetches the head to inspect it as data. An ordinary push to master uses the workflow from the push, with the scripts from master.

## What it can't do

A cancelled verdict may leave a pending status. An edit, conflict or old PR can leave an earlier result on the same head. A run of the tests or an unrelated check with a similar name doesn't establish that the live metadata was checked. The [original December account](https://github.com/lmmx/wikidata-pq/blob/23ef13d/docs/ops/attribution-gate.md) describes the repository settings at the time. Check the current status and policy before a merge.

For a missing PR verdict, the manual **no AI attribution** workflow takes a full 40-character `sha`. It runs the PR checks against master and can edit bodies and post statuses. A dispatch with no open PR at that head uses the strict identity rules. A commit already on master gives an empty range. To review an earlier push, inspect its push audit.
