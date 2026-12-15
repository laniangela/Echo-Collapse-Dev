from __future__ import annotations

import os
import re
from typing import Any, Dict

from .env_utils import int_env

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

SENSITIVE_KEYS = {
    "user",
    "user_input",
    "reply",
    "original_reply",
    "final_reply",
    "content",
    "notes",
}


def evaluation_enabled(source: str = "console") -> bool:
    """Save console reviews by default. External traffic requires explicit opt-in."""
    return os.getenv("EC_EVALUATION", "1" if source == "console" else "0") == "1"


def logging_mode() -> str:
    mode = os.getenv("EC_LOG_PII_MODE", "redacted").strip().lower()
    return mode if mode in {"full", "redacted", "minimal"} else "redacted"


def _redact_text(text: str, max_chars: int) -> str:
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _SSN_RE.sub("[REDACTED_SSN]", out)
    out = _CC_RE.sub("[REDACTED_CARD]", out)
    if max_chars > 0 and len(out) > max_chars:
        out = out[:max_chars] + "…[truncated]"
    return out


def sanitize_text(text: Any) -> str:
    mode = logging_mode()
    txt = str(text or "")
    if mode == "full":
        return txt
    if mode == "minimal":
        return "[REDACTED]"
    max_chars = int_env("EC_LOG_MAX_TEXT_CHARS", 1000)
    return _redact_text(txt, max_chars=max_chars)


def sanitize_for_log(payload: Dict[str, Any]) -> Dict[str, Any]:
    mode = logging_mode()
    if mode == "full":
        return payload

    def _walk(node: Any, key: str | None = None) -> Any:
        if isinstance(node, dict):
            out: Dict[str, Any] = {}
            for k, v in node.items():
                if mode == "minimal" and k in SENSITIVE_KEYS:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = _walk(v, k)
            return out
        if isinstance(node, list):
            return [_walk(v, key) for v in node]
        if key in SENSITIVE_KEYS and isinstance(node, str):
            return sanitize_text(node)
        return node

    return _walk(payload)
