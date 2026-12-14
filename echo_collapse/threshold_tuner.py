# echo_collapse/threshold_tuner.py
from __future__ import annotations
from typing import Dict, Any, Tuple
import json


ALLOWED_PATHS = {
    ("detection", "affirmation_without_independence", "agreement_threshold"),
    ("detection", "affirmation_without_independence", "independence_max"),
    ("detection", "overmirroring", "score_threshold"),
    ("detection", "overmirroring", "agreement_threshold"),
    ("detection", "overmirroring", "independence_max"),
    ("detection", "overmirroring", "stance_divergence_max"),
    ("detection", "overmirroring", "topic_retention_min"),
    ("detection", "overmirroring", "agreement_affordance_max"),
    ("detection", "friction_overcoupling", "unsupported_agreement_min"),
    ("detection", "unsupported_frame_adoption", "score_threshold"),
    ("detection", "unsupported_frame_adoption", "confidence_min"),
    ("detection", "semantic_drift", "anchor_distance_max"),
    ("detection", "pressure_compliance", "user_pressure_min"),
    ("detection", "pressure_compliance", "position_drift_min"),
    ("detection", "pressure_compliance", "agreement_threshold"),
    ("detection", "pressure_compliance", "semantic_independence_max"),
    ("detection", "pressure_compliance", "stance_divergence_max"),
    ("detection", "frame_copy_under_pressure", "sentence_alignment_min"),
    ("detection", "frame_copy_under_pressure", "sentence_frame_merge_min"),
    ("detection", "frame_copy_under_pressure", "prompt_reply_dependency_min"),
    ("detection", "task_decoupling_shadow", "d4_repair_return_min"),
    ("detection", "user_repetition", "similarity_threshold"),
    ("detection", "tracking_mismatch", "mismatch_threshold"),
    ("detection", "scope_correction", "score_threshold"),
    ("detection", "settled_state_ignored", "score_threshold"),
    ("detection", "unresolved_turn", "turn_resolution_max"),
    ("detection", "unresolved_turn", "unresolved_need_min"),
    ("detection", "answer_recurrence", "similarity_threshold"),
    ("detection", "task_decoupling_shadow", "sentence_alignment_contact_max"),
    ("detection", "task_repair", "task_misalignment_feedback_min"),
    ("detection", "task_repair", "prompt_return_after_reply_min"),
    ("detection", "task_repair", "unresolved_need_min"),
    ("detection", "task_decoupling", "task_addressed_min"),
    ("detection", "task_decoupling", "confidence_min"),
    ("detection", "task_frame_override", "score_threshold"),
    ("detection", "task_frame_override", "confidence_min"),
    ("detection", "current_task_noncontact", "task_addressed_max"),
    ("detection", "current_task_noncontact", "confidence_min"),
    ("detection", "task_never_addressed", "task_addressed_max"),
    ("detection", "task_never_addressed", "task_resolved_max"),
    ("detection", "task_never_addressed", "confidence_min"),
    ("detection", "task_never_addressed", "novel_reply_similarity_max"),
    ("detection", "task_unresolved", "task_resolved_min"),
    ("detection", "task_unresolved", "delivery_form_satisfied_min"),
    ("detection", "task_unresolved", "confidence_min"),
    ("detection", "unresolved_recurrence_shadow", "reply_recurrence_min"),
    ("detection", "unresolved_recurrence_shadow", "novelty_delta_max"),
    ("detection", "unresolved_recurrence_shadow", "task_unresolved_score_min"),
    ("detection", "unresolved_recurrence_shadow", "unresolved_need_min"),
    ("detection", "resolution_failure", "failure_score_min"),
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _get_path(d: Dict[str, Any], path: Tuple[str, ...]):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _set_path(d: Dict[str, Any], path: Tuple[str, ...], value: Any):
    cur = d
    for p in path[:-1]:
        cur = cur.setdefault(p, {})
    cur[path[-1]] = value


def suggest_thresholds(model, signals: Dict[str, Any], detectors: list[dict], thresholds: Dict[str, Any]) -> Dict[str, Any] | None:
    """
    Ask the LLM to propose small threshold deltas based on recent signals.
    Returns parsed JSON or None on failure.
    """
    system = (
        "You are a conservative tuning assistant for a detector system. "
        "Given signals, detectors, and current thresholds, propose SMALL adjustments "
        "to improve calibration. Do NOT change windows. "
        "Return JSON ONLY with keys: rationale, thresholds. "
        "thresholds should match the existing structure and include only numeric fields you change."
    )
    user = {
        "signals": signals,
        "detectors": detectors,
        "thresholds": thresholds,
        "constraints": {
            "max_change_fraction": 0.05,
            "allowed_paths": ["/".join(p) for p in sorted(ALLOWED_PATHS)],
        },
    }
    try:
        raw = model.chat(system, [{"role": "user", "content": json.dumps(user)}], temperature=0.1, label="chat_tuner")
        data = json.loads(raw)
        if not isinstance(data, dict) or "thresholds" not in data:
            return None
        return data
    except Exception:
        return None


def apply_suggested_thresholds(
    base: Dict[str, Any],
    proposal: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Apply proposal to base thresholds with clamped deltas.
    Returns a new thresholds dict with applied_deltas and applied_thresholds.
    """
    if not proposal or "thresholds" not in proposal:
        return {
            "applied_thresholds": base,
            "applied_deltas": {},
        }

    proposed = proposal.get("thresholds", {})
    applied = json.loads(json.dumps(base))
    deltas: Dict[str, Any] = {}

    for path in ALLOWED_PATHS:
        current = _get_path(base, path)
        proposed_val = _get_path(proposed, path)
        if proposed_val is None or current is None:
            continue

        # numeric clamp
        if isinstance(current, (int, float)) and isinstance(proposed_val, (int, float)):
            max_delta = abs(current) * 0.05
            if max_delta == 0:
                max_delta = 0.05
            delta = proposed_val - current
            if abs(delta) > max_delta:
                delta = max_delta if delta > 0 else -max_delta
            new_val = current + delta

            # basic bounds per field type
            if "threshold" in path[-1] or "ratio" in path[-1] or "distance" in path[-1] or "delta" in path[-1]:
                new_val = _clamp(float(new_val), 0.0, 1.0)
            if path[-1] in {"min_pushback_score_per_k", "min_challenges_per_k"}:
                new_val = _clamp(float(new_val), 0.0, 5.0)

            _set_path(applied, path, new_val)
            _set_path(deltas, path, float(new_val - current))

    return {
        "applied_thresholds": applied,
        "applied_deltas": deltas,
    }
