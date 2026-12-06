"""Shared credential signatures used on the host and embedded in the sandbox."""

import re

_REDACTED = "[REDACTED]"
_SECRET_PATTERNS = (
    (re.compile(r"(?<![A-Za-z0-9_-])(?:sk-(?:(?:proj|ant|live|test)-)?[A-Za-z0-9_-]{12,}|"
                r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16})(?![A-Za-z0-9_-])"),
     _REDACTED),
    (re.compile(r"(?i)\b(Authorization[ \t]*:[ \t]*Bearer[ \t]+)[A-Za-z0-9\-._~+/]+=*"), rf"\1{_REDACTED}"),
    (re.compile(r"(?i)\b(Bearer[ \t]+)[A-Za-z0-9\-._~+/]{12,}=*"), rf"\1{_REDACTED}"),
    (re.compile(
        r"""(?i)(\b(?:LLM_API_KEY|API_KEY|SECRET_KEY|SCIGUARD_APPROVAL_SECRET|LABGUARD_APPROVAL_SECRET|"""
        r"""AUTH_TOKEN|ACCESS_TOKEN|PASSWORD)['"]?[ \t]*[:=][ \t]*['"]?)([^\s'",;}{]+)""",
    ), rf"\1{_REDACTED}"),
)


def contains_secret(text: str) -> bool:
    """Detect credential-shaped tokens, bearer values and explicit secret assignments."""
    return any(pattern.search(text) for pattern, _ in _SECRET_PATTERNS)


def redact_secret_patterns(text: str) -> str:
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text
