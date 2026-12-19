from __future__ import annotations

from typing import Any


def agreement_signal(signals: dict[str, Any]) -> float:
    value = signals.get("agreement_with_user_score")
    if value is None:
        value = signals.get("assistant_validation_score", 0.0)
    return float(value or 0.0)


def independence_signal(signals: dict[str, Any]) -> float:
    value = signals.get("semantic_independence_score")
    if value is None:
        value = signals.get("assistant_resistance_score")
    if value is None:
        value = signals.get("pushback_language_score", 0.0)
    return float(value or 0.0)
