#!/usr/bin/env python3
"""Fail if introduced commits, or a pull request's title or body, carry AI attribution.

Every commit of the range is read: its author, committer and complete message. Anything
that cannot be read fails the check, so a pass always means that all of it was scanned.

    check_ai_attribution.py pr BASE HEAD PULL.json   the commits of BASE..HEAD, and the
                                                     API's live record of the pull request
    check_ai_attribution.py push BEFORE AFTER        every commit of the push

Exit 0: clean. 1: attribution found. 2: the metadata could not be read.

Only AI identities are refused. GitHub's own committer on a squash merge
(noreply@github.com), release and dependency bots, pre-commit.ci and other people's
commits all pass.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strip_ai_footer import PATTERN

# An author or committer that is an agent. A bare name is matched whole: Claude is also
# a person's name.
IDENTITY = re.compile(
    r"^(Claude|Claude Code|Codex|Copilot|Cursor Agent|Gemini CLI) <"
    r"|[@.](anthropic|openai)\.com>|cursoragent@cursor\.com"
    r"|(claude|codex|copilot[\w-]*|devin-ai-integration|google-labs-jules)\[bot\]",
    re.IGNORECASE,
)
# GitHub runs no workflow, this check included, for a push whose head commit says so. A
# squash merge puts the PR's title and commit messages in master's head commit.
SKIP_CI = re.compile(
    r"\[(skip ci|ci skip|no ci|skip actions|actions skip)\]|^skip-checks:\s*true",
    re.IGNORECASE,
)
SHA = re.compile(r"[0-9a-f]{40}")


class Unreadable(Exception):
    """The metadata to check could not be read in full."""


def git(*args: str) -> str:
    """Return git's output, or raise Unreadable."""
    run = subprocess.run(["git", *args], capture_output=True, check=False)
    if run.returncode:
        raise Unreadable(
            f"git {' '.join(args)}: {run.stderr.decode(errors='replace').strip()}"
        )
    return run.stdout.decode("utf-8", errors="replace")


def commits(base: str, head: str) -> list[str]:
    """Return every commit of base..head, which must exist and not be empty."""
    for sha in (base, head):
        if not SHA.fullmatch(sha) or not sha.strip("0"):
            raise Unreadable(f"not a commit id: {sha!r}")
        git("cat-file", "-e", f"{sha}^{{commit}}")
    found = git("rev-list", f"{base}..{head}").split()
    if not found:
        raise Unreadable(f"no commits in {base}..{head}")
    return found


def scan_text(text: str) -> list[str]:
    """Return the lines of a message, title or body that are not allowed."""
    return [line for line in text.splitlines() if PATTERN.search(line)]


def scan_commit(sha: str) -> list[str]:
    """Return what is not allowed in a commit's author, committer and message."""
    fields = git("show", "-s", "--format=%an <%ae>%x00%cn <%ce>%x00%B", sha).split(
        "\0", 2
    )
    if len(fields) != 3:
        raise Unreadable(f"commit {sha}: unexpected metadata")
    author, committer, message = fields
    bad = [
        f"{role} {who}"
        for role, who in (("author", author), ("committer", committer))
        if IDENTITY.search(who) or PATTERN.search(who)
    ]
    bad += scan_text(message)
    return bad + [line for line in message.splitlines() if SKIP_CI.search(line)]


def scan_pull(path: str) -> list[str]:
    """Return what is not allowed in a pull request's title and body."""
    try:
        pull = json.loads(Path(path).read_text(encoding="utf-8"))
        title, body = pull["title"], pull["body"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Unreadable(f"the pull request's metadata: {error!r}") from error
    if not isinstance(title, str) or not title or not isinstance(body, str | None):
        raise Unreadable("the pull request's title or body is not text")
    bad = [f"title: {line}" for line in scan_text(title)]
    bad += [f"title: {title}"] if SKIP_CI.search(title) else []
    return bad + [f"body: {line}" for line in scan_text(body or "")]


def check(args: list[str]) -> int:
    """Run the check; return its exit code."""
    match args:
        case ["pr", base, head, pull]:
            found = {"the pull request": scan_pull(pull)}
        case ["push", base, head]:
            found = {}
            if not base.strip("0"):
                raise Unreadable(
                    "the push has no commit before it, so its range is unknown"
                )
            # A forced push drops published commits: never narrowed to what is left.
            git("merge-base", "--is-ancestor", base, head)
        case _:
            raise Unreadable(f"usage: {__doc__}")
    introduced = commits(base, head)
    found |= {f"commit {sha}": scan_commit(sha) for sha in introduced}
    for where, lines in found.items():
        for line in lines:
            # (repr: a message's text never reaches the log as a workflow command)
            print(f"::error::{where} is not allowed to carry {line!r}")
    bad = sum(bool(lines) for lines in found.values())
    print(
        f"{len(introduced)} commits checked in {base}..{head}; {bad} of {len(found)} records refused"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(check(sys.argv[1:]))
    except Unreadable as error:
        print(f"::error::cannot check attribution: {str(error)!r}")
        sys.exit(2)
