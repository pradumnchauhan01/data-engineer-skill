"""Hide keys and personal data before text is shown, logged or sent to Claude."""

from __future__ import annotations

import re

HIDDEN = "[hidden]"

_PATTERNS = [
    # Anthropic API keys and similar "sk-..." secret keys
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), HIDDEN),
    # "Bearer <token>" in headers or error messages
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/=]{8,}"), f"Bearer {HIDDEN}"),
    # api_key=..., token: ..., password = ... (keeps the label, hides the value)
    (re.compile(r"(?i)\b(api[_-]?key|auth[_-]?token|token|secret|password)(\s*[:=]\s*)['\"]?[^\s'\",]+"),
     rf"\1\2{HIDDEN}"),
    # email addresses (personal data)
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[email hidden]"),
]


def redact(text: str) -> str:
    """Return the text with anything that looks like a key or an email address hidden."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text
