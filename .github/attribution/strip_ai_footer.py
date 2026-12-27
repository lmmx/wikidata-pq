#!/usr/bin/env python3
"""Strip an integration's AI-attribution footer from a pull request body.

After lmmx/mibz2 and lmmx/upigz. Cloud agent sessions can only write PR bodies through a path that appends a
"Generated with/by" footer and a session link. The `no AI attribution` check calls this before
it reads the body, so the footer never has to be removed by hand.

An integration writes at the ends of a body: a footer after it, a hidden marker or a link
before it. So only whole generated lines at either end are removed, with the blank lines and
`---` rule among them. Everything between is kept byte for byte, a quoted footer included: the
check may still refuse it, and a person then rewords it. The title is never edited.

Usage: strip_ai_footer.py < body > stripped   (exit 0 always)
"""

import re
import sys

# Whole names: `google-gemini` is one, `Cursory` and `Jean-Claude` aren't
OTHERS = (
    r"(?<![a-z])(Anthropic|ChatGPT|GPT|OpenAI|Codex|Gemini|Copilot|Cursor|Devin[ -]AI)(?![a-z])"
)
TOOLS = rf"((?<![\w-])Claude(?![a-z])|{OTHERS})"
# A person can be called Claude, so a co-author needs more than the first name
MODEL = r"[ -]*(\d|(Code|Opus|Sonnet|Haiku|Fable|Mythos|AI|Agent|Bot)\b)"
COAUTHOR = rf"((?<![\w-])Claude(?= *([<\[:,.]|$)|{MODEL})|{OTHERS})"

# The one pattern: check_ai_attribution.py imports it.
PATTERN = re.compile(
    r"\b(claude|codex|chatgpt|openai|gemini|copilot|cursor|devin|amp|agent|ai)-session(-id|-url)?:"
    r"|claude\.ai/(code|chat|project|share)|chatgpt\.com/(codex|c|share)\b"
    r"|noreply@(anthropic|openai)\.com"
    r"|(claude|codex|copilot|cursor|devin|gemini)[\w-]*\[bot\]"
    rf"|\bco-authored-by:.*{COAUTHOR}"
    rf"|\b(assisted|generated)-by:.*{TOOLS}"
    rf"|generated (with|by|using) [\[*_`]*{TOOLS}"
    r"|claude\.com/claude-code|(claude|codex|copilot)[\w-]*-attribution\b"
    r"|🤖",
    re.IGNORECASE,
)


URL = r"https://claude\.(?:ai/(?:code|chat|project|share)|com/claude-code)[^\s()<>]*"
# What an integration writes: a line that is nothing but one of these. PATTERN matches each.
GENERATED = re.compile(
    r"\s*(?:"
    rf"_?(?:🤖 )?Generated (?:with|by) \[Claude Code\]\({URL}\)_?"
    rf"|_Requested by [^\[\]]*\[[^\[\]]*\]\({URL}\)_"
    rf"|<?{URL}>?"
    r"|<!-- claude-[\w-]*-attribution:(?:(?!-->).)*-->"
    rf"|Claude-Session: {URL}"
    r"|Co-authored-by: [^<>]*<noreply@anthropic\.com>"
    r")\s*",
    re.IGNORECASE,
)


def generated_run(lines: list[str], between: tuple[str, ...]) -> int:
    """Return how many of the first lines are generated ones and what lies between them.

    None are, unless one is generated: a body's own blank lines and rules stay.
    """
    found = False
    for i, line in enumerate(lines):
        if GENERATED.fullmatch(line):
            found = True
        elif line.strip() not in between:
            return i if found else 0
    return len(lines) if found else 0


def strip(body: str) -> str:
    """Return body without the generated lines at its ends."""
    lines = body.split("\n")
    lines = lines[: len(lines) - generated_run(lines[::-1], ("", "---"))]
    return "\n".join(lines[generated_run(lines, ("",)) :])


if __name__ == "__main__":
    # bytes in, bytes out: no newline translation
    sys.stdout.buffer.write(strip(sys.stdin.buffer.read().decode()).encode())
