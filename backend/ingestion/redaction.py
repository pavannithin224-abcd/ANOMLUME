"""Content masking applied BEFORE template mining.

Two purposes: (1) stable templates and high memoization hit-rate, since masked lines repeat
heavily; (2) nothing sensitive (IPs, emails, ids) reaches downstream storage or an LLM prompt.
Order matters: specific patterns first, bare numbers last. The function is idempotent.
"""

from __future__ import annotations

import re

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<EMAIL>"),
    (
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        "<UUID>",
    ),
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"), "<IP>"),
    (re.compile(r"\b0[xX][0-9a-fA-F]+\b"), "<HEX>"),
    # Multi-segment file paths (>= 2 segments, so a lone "/<IP>" is never a path). Runs after
    # block/IP masking so their placeholders may sit inside a path; before bare numbers.
    (re.compile(r"(?:/[\w.\-<>]+){2,}/?"), "<PATH>"),
    (re.compile(r"\d+"), "<NUM>"),
)


def mask_content(text: str) -> str:
    """Replace variable/sensitive substrings with fixed placeholders."""
    for pattern, repl in _RULES:
        text = pattern.sub(repl, text)
    return text
