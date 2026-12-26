#!/usr/bin/env python3
"""Strip an integration's generated attribution from a pull request body.

After lmmx/mibz2. Cloud agent sessions can only write PR bodies through a path that appends
a footer and a session link, and appends it again at every edit; some also head the body
with a hidden marker. The `no-ai-attribution` check calls this before it checks the body,
so none of it has to be removed by hand.

Only a line that is a generated one from end to end is removed, with the blank lines or
`---` rule it leaves at the body's end, or the blank lines at its start. Every other line
is kept byte for byte, one that mentions such a footer or quotes it in a code block
included: the check may still refuse it, and a person then rewords it. The title is never
edited.

Usage: strip_ai_footer.py < body > stripped   (exit 0 always)
"""

import re
import sys

# What the check refuses, anywhere in a line. check_ai_attribution.py imports it.
PATTERN = re.compile(
    r"Claude-Session:|claude\.ai/code|claude\.com/claude-code|noreply@anthropic\.com"
    r"|Co-authored-by:.*(Claude|Anthropic|OpenAI|GPT|Gemini|Copilot|Codex|cursoragent)"
    r"|Generated (with|by) \[?(Claude|ChatGPT|Gemini|Copilot|Codex)|🤖"
    r"|(claude|codex|copilot)[\w-]*-attribution\b",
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
    return ""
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
    # (bytes: no newline is translated)
    sys.stdout.buffer.write(
        strip(sys.stdin.buffer.read().decode("utf-8")).encode("utf-8")
    )
