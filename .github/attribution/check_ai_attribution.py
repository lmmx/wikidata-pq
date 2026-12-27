#!/usr/bin/env python3
"""The attribution gate: no AI attribution in commits, PR titles or bodies, or merge messages.

  check_ai_attribution.py ci                 in Actions (.github/workflows/no-ai-attribution.yml)
  check_ai_attribution.py range A..B         before a push: the commits' identities and messages
  check_ai_attribution.py message < message  before a merge: the title and message it will use

Exit 0: clean. Exit 1: a violation. Exit 2: something could not be read, which is never clean.

**Identities.** Only the owner, his agents and the repository's bots can push a branch here, so
there every author and committer must be on the lists below. A fork's commits are other people's:
on a fork's PR, and on master once one is merged, only an AI tool's identity is refused.
"""

import json
import os
import re
import subprocess
import sys

from strip_ai_footer import PATTERN, strip

OWNER = {
    ("Louis Maddox", "louismmx@gmail.com"),
    # GitHub's merges and web edits
    ("Louis Maddox", "lmmx@users.noreply.github.com"),
    ("Louis Maddox", "2979452+lmmx@users.noreply.github.com"),
    ("lmmx", "lmmx@users.noreply.github.com"),
}
ACTIONS = ("github-actions[bot]", "41898282+github-actions[bot]@users.noreply.github.com")
# Automation, not agents: release and benchmark commits, and pre-commit.ci's fixes and updates
BOTS = {
    ACTIONS,
    ("pre-commit-ci[bot]", "66853113+pre-commit-ci[bot]@users.noreply.github.com"),
}
# GitHub commits a merge or a web edit; it never authors one
GITHUB = {("GitHub", "noreply@github.com")}

AI_NAME = re.compile(
    r"claude( code)?|(openai )?codex|chatgpt|(github )?copilot|cursor( agent)?|devin ai|gemini cli",
    re.IGNORECASE,
)
AI_EMAIL = re.compile(
    r".*@(.*\.)?(anthropic|openai)\.com|cursoragent@cursor\.com"
    r"|(\d+\+)?(claude|codex|copilot|cursoragent|[\w-]*(claude|codex|copilot|cursor|devin|gemini)[\w-]*\[bot\])"
    r"@users\.noreply\.github\.com",
    re.IGNORECASE,
)
# GitHub starts no push or pull_request workflow for these, this gate included
SKIP_CI = re.compile(
    r"\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|^skip-checks:\s*true", re.IGNORECASE
)
SHA = re.compile(r"[0-9a-f]{40}")

# In full: a tag named origin/master would win over the short name
MASTER = "refs/remotes/origin/master"
CONTEXT = "no-ai-attribution"
# The whole directory: Python would import a module added beside the scripts
GATE = (
    ".github/workflows/no-ai-attribution.yml",
    ".github/workflows/attribution-request.yml",
    ".github/workflows/attribution-rule.yml",
    ".github/attribution/",
)


class Unreadable(Exception):
    """The metadata could not be read, so nothing can be said of it."""


def run_bytes(*cmd, stdin=None):
    data = None if stdin is None else stdin.encode()
    try:
        return subprocess.run(cmd, check=True, capture_output=True, input=data).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        err = getattr(e, "stderr", None) or b""
        raise Unreadable(f"{' '.join(cmd[:4])}: {e} {err.decode(errors='replace')}") from e


def run(*cmd, stdin=None):
    try:
        return run_bytes(*cmd, stdin=stdin).decode()
    except UnicodeDecodeError as e:
        raise Unreadable(f"{' '.join(cmd[:4])}: {e}") from e


def text_problems(text):
    """Every line of a message, title or body that carries attribution."""
    return [f"AI attribution: {line.strip()}" for line in text.split("\n") if PATTERN.search(line)]


def message_problems(text):
    """A commit or merge message: attribution, or an instruction that would skip this gate."""
    skips = [line.strip() for line in text.split("\n") if SKIP_CI.search(line)]
    return text_problems(text) + [f"skips CI, and this gate with it: {line}" for line in skips]


def identity_problems(role, name, email, strict):
    who = f"{role} {name} <{email}>"
    if AI_NAME.fullmatch(name) or AI_EMAIL.fullmatch(email):
        return [f"AI identity: {who}"]
    allowed = OWNER | BOTS | (GITHUB if role == "committer" else set())
    if strict and (name, email) not in allowed:
        return [f"not the owner's identity or a known bot's: {who}"]
    return []


def full_sha(env, name):
    value = env[name]
    if not SHA.fullmatch(value):
        raise Unreadable(f"{name} is not a commit: {value!r}")
    return value


def commit_problems(revs, strict):
    """(commits checked, problems) over every commit of `revs`, a git range or one commit."""
    if run("git", "rev-parse", "--is-shallow-repository").strip() != "false":
        raise Unreadable("a shallow clone hides commits: fetch the full history")
    commits = run("git", "rev-list", revs, "--").split()
    if not commits:
        raise Unreadable(f"no commits in {revs}")
    problems = []
    for c in commits:
        # git's own formats stop at a NUL, so what follows one would go unread
        if b"\0" in run_bytes("git", "cat-file", "commit", c):
            raise Unreadable(f"commit {c}: a NUL in its metadata")
        fields = run("git", "show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce%x00%B", c)
        fields = fields.split("\0", 4)
        if len(fields) != 5:
            raise Unreadable(f"commit {c}: malformed metadata")
        an, ae, cn, ce, message = fields
        found = (
            identity_problems("author", an, ae, strict)
            + identity_problems("committer", cn, ce, strict)
            + message_problems(message)
        )
        problems += [f"commit {c[:12]}: {p}" for p in found]
    return len(commits), problems


def open_pulls(repo, sha):
    """The open PRs whose head is `sha`: their numbers, and whether each is from a fork."""
    found, page = {}, 1
    while True:
        batch = api(f"repos/{repo}/pulls?state=open&per_page=100&page={page}")
        if not isinstance(batch, list):
            raise Unreadable("the open pull requests are not a list")
        for pull in batch:
            if pull["head"]["sha"] == sha:
                head_repo = pull["head"]["repo"] or {}  # null: a fork since deleted
                found[pull["number"]] = head_repo.get("full_name") != repo
        if len(batch) < 100:
            return found
        page += 1


def api(path, *args, stdin=None):
    try:
        return json.loads(run("gh", "api", path, *args, stdin=stdin))
    except ValueError as e:
        raise Unreadable(f"{path}: {e}") from e


def live_pull(repo, number):
    """The PR's title and body now: an event's payload goes stale once the footer is stripped."""
    pull = api(f"repos/{repo}/pulls/{number}")
    title, body = pull["title"], pull["body"] or ""
    if not isinstance(title, str) or not isinstance(body, str) or not title:
        raise Unreadable(f"PR #{number}: no title")
    return title, body


def pull_problems(repo, number):
    """Strip an integration's footer from the PR's body, then judge its title and body."""
    path = f"repos/{repo}/pulls/{number}"
    _, body = live_pull(repo, number)
    if strip(body) != body:
        api(path, "-X", "PATCH", "--input", "-", stdin=json.dumps({"body": strip(body)}))
        print(f"PR #{number}: stripped the footer from its body")
    title, body = live_pull(repo, number)
    return [f"PR #{number} title: {p}" for p in message_problems(title)] + [
        f"PR #{number} body: {p}" for p in text_problems(body)
    ]


def merged_tree(sha):
    """Master's tree once `sha` is merged, by the merge itself.

    Not `git diff master...sha`: with more than one merge base, that compares with one of them.
    """
    merge = ["git", "merge-tree", "--write-tree", "-z", MASTER, sha]
    done = subprocess.run(merge, capture_output=True)
    if done.returncode not in (0, 1):  # 1: conflicts, which are changes like any other
        raise Unreadable(f"{sha} can't be merged: {done.stderr.decode(errors='replace')}")
    return done.stdout.split(b"\0")[0].decode()


def changed_paths(tree):
    """The paths of `tree` that differ from master's."""
    diff = run("git", "diff", "--no-renames", "--name-only", "-z", MASTER, tree, "--")
    return [p for p in diff.split("\0") if p]


def gate_problems(sha):
    """Changes that would weaken the gate for the PRs after this one."""
    tree = merged_tree(sha)
    problems = [
        f"changes the gate itself ({p}): only the owner merges it (docs/ops/attribution-gate.md)"
        for p in changed_paths(tree)
        if p.startswith(GATE)
    ]
    # (the merge's workflows, not the head's: an old branch still has the files master removed)
    listing = run("git", "ls-tree", "-r", "-z", "--name-only", tree, "--", ".github/workflows/")
    for path in listing.split("\0"):
        if path and path not in GATE and CONTEXT in run("git", "show", f"{tree}:{path}"):
            problems.append(f"another workflow names the status {CONTEXT}: {path}")
    return problems


def ci(env):
    repo, sha, asked = env["REPO"], full_sha(env, "SHA"), env["ASKED"]
    if asked == "push":
        before = full_sha(env, "BEFORE")
        # all zeros: the push created the branch, so all of its history is new
        revs = sha if set(before) == {"0"} else f"{before}..{sha}"
        count, problems = commit_problems(revs, strict=False)
        print(f"landed on master: {count} commit(s) in {revs}")
        return problems
    if asked not in ("pull_request", "workflow_dispatch"):
        raise Unreadable(f"no rule for the event {asked!r}")
    # The status belongs to the commit, whichever PR asked. So it covers every open PR at that
    # commit, and everything the commit would bring to master, whatever a PR's base is.
    pulls = open_pulls(repo, sha)
    if asked == "pull_request" and not pulls:
        raise Unreadable(f"no open PR has the head {sha}")
    strict = not pulls or not all(pulls.values())
    count, problems = commit_problems(f"{MASTER}..{sha}", strict)
    problems += gate_problems(sha)
    for number in pulls:
        problems += pull_problems(repo, number)
    where = ", ".join(f"PR #{n}" for n in pulls) or "no PR"
    print(f"{where}: {count} commit(s) in {MASTER}..{sha}")
    return problems


def main(argv, env):
    try:
        if argv == ["ci"]:
            problems = ci(env)
        elif len(argv) == 2 and argv[0] == "range":
            count, problems = commit_problems(argv[1], strict=True)
            print(f"{count} commit(s) in {argv[1]}")
        elif argv == ["message"]:
            message = sys.stdin.buffer.read().decode()
            if not message.strip():
                raise Unreadable("the message is empty")
            problems = message_problems(message)
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except (Unreadable, KeyError, TypeError, ValueError) as e:
        print(f"::error::attribution metadata unreadable, so the check fails: {e!r}")
        return 2
    for p in problems:
        print(f"::error::{p}")
    print("FAILED" if problems else "clean: no AI attribution")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], os.environ))
