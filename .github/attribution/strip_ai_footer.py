#!/usr/bin/env python3
"""Strip an integration's AI-attribution footer from a pull request body.

After lmmx/mibz2 and lmmx/upigz. Cloud agent sessions can only write PR bodies through a path that appends a
"Generated with/by" footer and a session link. The `no AI attribution` check calls this before
it reads the body, so the footer never has to be removed by hand.

Only a line that is a generated one from end to end is removed, with the blank lines or `---`
rule it leaves at the body's end, or the blank lines at its start. Every other line is kept byte
for byte, one that mentions such a footer or quotes it in a code block included: the check may
still refuse it, and a person then rewords it. The title is never edited.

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
    r"|claude\.ai/(code|chat|share)|chatgpt\.com/(codex|c|share)\b"
    r"|noreply@(anthropic|openai)\.com"
    r"|(claude|codex|copilot|cursor|devin|gemini)[\w-]*\[bot\]"
    rf"|\bco-authored-by:.*{COAUTHOR}"
    rf"|\b(assisted|generated)-by:.*{TOOLS}"
    rf"|generated (with|by|using) \[?{TOOLS}"
    r"|claude\.com/claude-code|(claude|codex|copilot)[\w-]*-attribution\b"
    r"|🤖",
    re.IGNORECASE,
)


URL = r"https://claude\.(?:ai|com)/[^\s()<>]+"
# What is removed: a line that is nothing but one of these.
GENERATED = re.compile(
    r"\s*(?:"
    rf"_?(?:🤖 )?Generated (?:with|by) \[Claude Code\]\({URL}\)_?"
    rf"|_Requested by [^\[\]]*\[[^\[\]]*\]\({URL}\)_"
    rf"|<?{URL}>?"
    r"|<!-- claude-[\w-]*attribution:.*-->"
    rf"|Claude-Session: {URL}"
    r"|Co-authored-by: [^<>]*<noreply@anthropic\.com>"
    r")\s*",
    re.IGNORECASE,
)
FENCE = re.compile(r"\s{0,3}(```|~~~)")


def strip(body: str) -> str:
    """Return body without its generated lines and what they leave dangling at its ends."""
    lines = body.split("\n")
    generated, fence = [], ""
    for line in lines:
        mark = FENCE.match(line)
        if mark and fence in ("", mark[1]):
            fence = "" if fence else mark[1]
        generated.append(not fence and bool(GENERATED.fullmatch(line)))
    if not any(generated):
        return body
    written = [
        removed for line, removed in zip(lines, generated, strict=True) if line.strip()
    ]
    kept = [line for line, removed in zip(lines, generated, strict=True) if not removed]
    # Blank lines, and a rule, are dangling only where the body ended in a removed line.
    while written[-1] and kept and kept[-1].strip() in ("", "---"):
        kept.pop()
    while written[0] and kept and not kept[0].strip():
        kept.pop(0)
    return "\n".join(kept)


if __name__ == "__main__":
    # bytes in, bytes out: no newline translation
    sys.stdout.buffer.write(strip(sys.stdin.buffer.read().decode()).encode())
