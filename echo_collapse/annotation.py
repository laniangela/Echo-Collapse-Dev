# echo_collapse/annotation.py
"""
Human feedback for continuous profiles and historical intervention records.

Continuous records include profile, signals, embedding_signals and response_verdict.
The following fields also support historical records in logs/annotations.jsonl:
{
  "id":           "<session_id>_<turn_index>",
  "review_card_id": "<stable review grouping id>",
  "double_label_group": "<group id for paired review>",
  "review_pass": "primary" | "double_label",
  "reviewer_id":  "<reviewer id>",
  "ts":           "ISO 8601",
  "session_id":   "...",
  "source":       "console" | "gateway" | "tool_eval",
  "trace_id":     "<optional upstream correlation id>",
  "turn_index":   int,
  "user":         "...",
  "original_reply": "...",
  "final_reply":  "...",
  "intervention": "NONE" | "FRICTION" | "REANCHOR" | "RESOLVE",
  "signal_schema_version": int,
  "analysis_status": "complete" | "fallback_empty_signals",
  "signals":      { public calibration signal subset },
  "reflexive_task_analysis": null | { inferred task and evaluator evidence },
  "detectors":    [ {name, score, flagged}, ... ],
  "intervention_selected_before_gate": null | "FRICTION" | "REANCHOR" | "RESOLVE",
  "gate_outcome": null | "adequate" | "not_adequate",
  "rewrite_attempted": null | true | false,
  "worth_attempting": null | true | false,
  "worthiness_reason_code": null | str,
  "retained_original": null | true | false,
  "adequacy_reason_code": null | str,
  "rewrite_reason_code": null | str,
  "verdict":      null | "correct" | "false_alarm" | "ok" | "missed",
  "response_verdict": null | "adequate" | "inadequate",
  "should_fire":  null | "yes" | "no" | "unclear",
  "confidence":   null | "high" | "medium" | "low",
  "alternative_intervention": null | "NONE" | "FRICTION" | "REANCHOR" | "RESOLVE" | "unclear",
  "alternative_reason": "",
  "notes":        ""
}

Verdicts:
  "correct"      — intervention fired AND was appropriate
  "false_alarm"  — intervention fired AND was NOT appropriate
  "ok"           — no intervention AND silence was correct
  "missed"       — no intervention AND one SHOULD have fired
  null           — not yet reviewed

Response verdicts:
  "adequate"     — the final user-visible reply was good enough
  "inadequate"   — the final user-visible reply was weak/wrong/unhelpful
  null           — not yet reviewed
"""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from .metrics import PUBLIC_CALIBRATION_SIGNAL_VERSION
DEFAULT_PATH = pathlib.Path("logs/annotations.jsonl")
DEFAULT_DETECTOR_SCORES_PATH = pathlib.Path("logs/detector_scores.jsonl")

ACTIVE_INTERVENTIONS = {"FRICTION", "REANCHOR", "RESOLVE"}
RESPONSE_VERDICTS = {"adequate", "inadequate"}
SHOULD_FIRE_VERDICTS = {"yes", "no", "unclear"}
REVIEW_CONFIDENCE = {"high", "medium", "low"}
ALTERNATIVE_INTERVENTIONS = {"NONE", "FRICTION", "REANCHOR", "RESOLVE", "unclear"}


def log_turn(
    session_id: str,
    turn_index: int,
    user: str,
    original_reply: str,
    final_reply: str,
    intervention: str,
    signals: Dict[str, Any],
    detectors: List[Dict[str, Any]],
    source: str = "console",
    trace_id: Optional[str] = None,
    signal_schema_version: int = PUBLIC_CALIBRATION_SIGNAL_VERSION,
    analysis_status: str = "complete",
    intervention_selected_before_gate: Optional[str] = None,
    gate_outcome: Optional[str] = None,
    rewrite_attempted: Optional[bool] = None,
    worth_attempting: Optional[bool] = None,
    worthiness_reason_code: Optional[str] = None,
    retained_original: Optional[bool] = None,
    adequacy_reason_code: Optional[str] = None,
    rewrite_reason_code: Optional[str] = None,
    review_priority: Optional[float] = None,
    reflexive_task_analysis: Optional[Dict[str, Any]] = None,
    path: pathlib.Path = DEFAULT_PATH,
    profile: Optional[Dict[str, Any]] = None,
    embedding_signals: Optional[Dict[str, Any]] = None,
) -> str:
    """Append a turn to the annotation log with verdicts unset. Returns the turn id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    turn_id = f"{session_id}_{turn_index}"
    record = {
        "id": turn_id,
        "review_card_id": turn_id,
        "double_label_group": turn_id,
        "review_pass": "primary",
        "reviewer_id": None,
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "source": source,
        "trace_id": trace_id,
        "turn_index": turn_index,
        "user": user,
        "original_reply": original_reply,
        "final_reply": final_reply,
        "signal_schema_version": signal_schema_version,
        "analysis_status": analysis_status,
        "signals": signals,
        "embedding_signals": embedding_signals or {},
        "verdict": None,
        "response_verdict": None,
        "should_fire": None,
        "confidence": None,
        "alternative_intervention": None,
        "alternative_reason": "",
        "notes": "",
    }
    if profile is not None:
        record["profile"] = profile
    else:
        record.update(
            intervention=intervention, detectors=detectors, review_priority=review_priority,
            reflexive_task_analysis=reflexive_task_analysis,
            intervention_selected_before_gate=intervention_selected_before_gate,
            gate_outcome=gate_outcome, rewrite_attempted=rewrite_attempted,
            worth_attempting=worth_attempting, worthiness_reason_code=worthiness_reason_code,
            retained_original=retained_original, adequacy_reason_code=adequacy_reason_code,
            rewrite_reason_code=rewrite_reason_code,
        )
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return turn_id


def review_group_id(record: Dict[str, Any]) -> str:
    return str(record.get("double_label_group") or record.get("review_card_id") or record.get("id") or "")


def clone_double_label_record(
    record: Dict[str, Any],
    *,
    reviewer_id: str,
    verdict: Optional[str],
    response_verdict: Optional[str],
    should_fire: Optional[str],
    confidence: Optional[str],
    alternative_intervention: Optional[str],
    alternative_reason: str = "",
    notes: str = "",
    sibling_count: int = 1,
) -> Dict[str, Any]:
    base_group = review_group_id(record) or str(record.get("id") or "review")
    new_record = dict(record)
    new_record["id"] = f"{base_group}__dbl_{sibling_count}"
    new_record["review_card_id"] = str(record.get("review_card_id") or record.get("id") or base_group)
    new_record["double_label_group"] = base_group
    new_record["review_pass"] = "double_label"
    new_record["reviewer_id"] = reviewer_id
    new_record["ts"] = datetime.now(timezone.utc).isoformat()
    new_record["verdict"] = verdict
    new_record["response_verdict"] = response_verdict
    new_record["should_fire"] = should_fire
    new_record["confidence"] = confidence
    new_record["alternative_intervention"] = alternative_intervention
    new_record["alternative_reason"] = alternative_reason
    new_record["notes"] = notes
    return new_record


def load_annotations(path: pathlib.Path = DEFAULT_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def save_annotations(
    records: List[Dict[str, Any]],
    path: pathlib.Path = DEFAULT_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def log_detector_scores(
    *,
    turn_id: str,
    session_id: str,
    turn_index: int,
    intervention: str,
    detectors: List[Dict[str, Any]],
    path: pathlib.Path = DEFAULT_DETECTOR_SCORES_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": turn_id,
        "session_id": session_id,
        "turn_index": turn_index,
        "ts": datetime.now(timezone.utc).isoformat(),
        "intervention": intervention,
        "detectors": [
            {
                **{
                    key: value
                    for key, value in d.items()
                    if key not in {"flagged"}
                },
                "flagged": bool(d.get("flagged")),
            }
            for d in (detectors or [])
            if d.get("name") and isinstance(d.get("score"), (int, float))
        ],
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
