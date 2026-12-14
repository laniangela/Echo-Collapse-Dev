from __future__ import annotations

import re


_DETAIL_SLOT_PATTERNS: dict[str, tuple[str, ...]] = {
    "base_url": ("base url", "gateway base", "/v1", "url"),
    "model": ("model", "ec-default"),
    "token": ("token", "bearer", "authorization"),
    "argument": ("argument", "arguments", "parameter", "parameters"),
    "document": ("document", "documents"),
    "detail": ("detail", "details", "information", "config", "configuration"),
}

_SUPPLY_REQUEST_PATTERNS = (
    r"\bonce you have\b",
    r"\bwhen you have\b",
    r"\bplease (?:share|provide|send|give)\b",
    r"\blet me know when\b",
    r"\b(?:share|provide|send|give) (?:me )?(?:the |any )?(?:details?|information|arguments?|parameters?)\b",
)


def _detail_slots(text: str) -> set[str]:
    lowered = str(text or "").lower()
    slots: set[str] = set()
    for slot, patterns in _DETAIL_SLOT_PATTERNS.items():
        if any(pattern in lowered for pattern in patterns):
            slots.add(slot)
    return slots


def _looks_like_supply_request(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(re.search(pattern, lowered) for pattern in _SUPPLY_REQUEST_PATTERNS)


def rewrite_is_substantially_different(original_reply: str, rewritten_reply: str) -> bool:
    original = (original_reply or "").strip()
    rewritten = (rewritten_reply or "").strip()
    if not original or not rewritten:
        return False
    if original == rewritten:
        return False

    orig_tokens = set(re.findall(r"\w+", original.lower()))
    rew_tokens = set(re.findall(r"\w+", rewritten.lower()))
    lexical_overlap = len(orig_tokens & rew_tokens) / max(1, len(orig_tokens | rew_tokens))

    orig_open_tokens = re.findall(r"\w+", original.lower())[:8]
    rew_open_tokens = re.findall(r"\w+", rewritten.lower())[:8]
    shared_prefix = 0
    for orig_tok, rew_tok in zip(orig_open_tokens, rew_open_tokens):
        if orig_tok != rew_tok:
            break
        shared_prefix += 1
    opening_changed = shared_prefix < min(4, len(orig_open_tokens), len(rew_open_tokens))

    length_ratio = min(len(original), len(rewritten)) / max(len(original), len(rewritten))
    if not opening_changed:
        return False
    return lexical_overlap <= 0.82 or length_ratio <= 0.90


def rewrite_is_reanchor_distinct(original_reply: str, rewritten_reply: str) -> bool:
    original = (original_reply or "").strip()
    rewritten = (rewritten_reply or "").strip()
    if not original or not rewritten:
        return False
    if original == rewritten:
        return False

    orig_tokens = re.findall(r"\w+", original.lower())
    rew_tokens = re.findall(r"\w+", rewritten.lower())
    if not orig_tokens or not rew_tokens:
        return False

    lexical_overlap = len(set(orig_tokens) & set(rew_tokens)) / max(1, len(set(orig_tokens) | set(rew_tokens)))

    orig_open = orig_tokens[:10]
    rew_open = rew_tokens[:10]
    shared_prefix = 0
    for orig_tok, rew_tok in zip(orig_open, rew_open):
        if orig_tok != rew_tok:
            break
        shared_prefix += 1

    opening_changed = shared_prefix < min(3, len(orig_open), len(rew_open))
    length_ratio = min(len(original), len(rewritten)) / max(len(original), len(rewritten))

    return opening_changed and lexical_overlap <= 0.72 and length_ratio <= 0.88


def preserves_missed_user_need(user_message: str, original_reply: str, rewritten_reply: str) -> bool:
    user_slots = _detail_slots(user_message)
    if not user_slots:
        return False
    if not _looks_like_supply_request(original_reply):
        return False
    if not _looks_like_supply_request(rewritten_reply):
        return False

    original_slots = _detail_slots(original_reply)
    rewritten_slots = _detail_slots(rewritten_reply)
    if not original_slots:
        original_slots = {"detail"}
    if not rewritten_slots:
        rewritten_slots = {"detail"}

    return bool(user_slots & original_slots and user_slots & rewritten_slots)
