from __future__ import annotations

from typing import Any


def detector_map(detectors: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(detector.get("name")): detector
        for detector in (detectors or [])
        if detector.get("name")
    }


def signal_value(signals: dict[str, Any], *names: str) -> float:
    for name in names:
        value = signals.get(name)
        if value is not None:
            return float(value)
    return 0.0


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
