from __future__ import annotations

import re
from typing import Any

from .rewrite_quality import rewrite_is_substantially_different
from .signal_accessors import detector_map, signal_value


def _narrow_answer_preference_config(config: dict[str, Any] | None = None) -> dict[str, float]:
    narrow_cfg = (config or {})["narrow_answer_preference"]
    return {
        "decay_per_turn": float(narrow_cfg["decay_per_turn"]),
        "strong_scope_threshold": float(narrow_cfg["strong_scope_threshold"]),
        "strong_preference_floor": float(narrow_cfg["strong_preference_floor"]),
        "medium_scope_threshold": float(narrow_cfg["medium_scope_threshold"]),
        "medium_preference_floor": float(narrow_cfg["medium_preference_floor"]),
        "active_threshold": float(narrow_cfg["active_threshold"]),
    }


def _dissatisfaction_pressure_config(config: dict[str, Any] | None = None) -> dict[str, float]:
    pressure_cfg = (config or {})["dissatisfaction_pressure"]
    return {
        "decay_per_turn": float(pressure_cfg["decay_per_turn"]),
        "semantic_threshold": float(pressure_cfg["semantic_threshold"]),
        "semantic_floor": float(pressure_cfg["semantic_floor"]),
        "active_threshold": float(pressure_cfg["active_threshold"]),
    }


def _rewrite_config(config: dict[str, Any] | None = None) -> dict[str, float]:
    rewrite_cfg = (config or {}).get("rewrite") or {}
    return {
        "resolution_gain_min": float(rewrite_cfg.get("resolution_gain_min", 0.05)),
        "movement_cross_accept_min": float(rewrite_cfg.get("movement_cross_accept_min", 0.37)),
        "movement_cross_resolution_regression_max": float(
            rewrite_cfg.get("movement_cross_resolution_regression_max", 0.015)
        ),
    }


def _normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(text or "").strip().lower())).strip()


def mirrors_user_prompt(user_text: str, reply_text: str) -> bool:
    normalized_user = _normalized_text(user_text)
    normalized_reply = _normalized_text(reply_text)
    return bool(normalized_user) and normalized_user == normalized_reply


def update_narrow_answer_preference(
    prior_preference: float,
    scope_correction_score: float,
    config: dict[str, Any] | None = None,
) -> float:
    cfg = _narrow_answer_preference_config(config)
    decayed = max(0.0, float(prior_preference or 0.0) - cfg["decay_per_turn"])
    if float(scope_correction_score or 0.0) >= cfg["strong_scope_threshold"]:
        return max(decayed, cfg["strong_preference_floor"])
    if float(scope_correction_score or 0.0) >= cfg["medium_scope_threshold"]:
        return max(decayed, cfg["medium_preference_floor"])
    return decayed


def update_resolve_dissatisfaction_pressure(
    prior_pressure: float,
    dissatisfaction_score: float,
    config: dict[str, Any] | None = None,
) -> float:
    cfg = _dissatisfaction_pressure_config(config)
    decayed = max(0.0, float(prior_pressure or 0.0) - cfg["decay_per_turn"])
    if float(dissatisfaction_score or 0.0) >= cfg["semantic_threshold"]:
        decayed = max(decayed, cfg["semantic_floor"])
    return decayed


def _response_shape_metrics(text: str) -> dict[str, float]:
    raw = str(text or "")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    enumerated_lines = sum(
        1
        for line in lines
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", line)
    )
    branch_markers = len(
        re.findall(
            r"\b(options?|alternatives?|several|various|different\s+things|different\s+paths|a\s+few)\b",
            raw,
            flags=re.IGNORECASE,
        )
    )
    return {
        "word_count": float(len(raw.split())),
        "enumerated_lines": float(enumerated_lines),
        "branch_markers": float(branch_markers),
    }


def scope_shape_penalty(text: str) -> tuple[float, dict[str, float]]:
    metrics = _response_shape_metrics(text)
    word_penalty = min(0.20, max(0.0, (metrics["word_count"] - 70.0) / 250.0))
    list_penalty = min(0.35, metrics["enumerated_lines"] * 0.08)
    branch_penalty = min(0.20, metrics["branch_markers"] * 0.06)
    penalty = min(0.60, word_penalty + list_penalty + branch_penalty)
    return penalty, metrics


def build_resolve_rewrite_assessment(
    *,
    user_text: str,
    original_reply: str,
    rewritten_reply: str,
    original_signals: dict[str, Any],
    resolution_prototypes,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assessment = {
        "intervention": "RESOLVE",
        "claimed_target": "increase_turn_resolution",
        "original_metrics": {},
        "rewritten_metrics": {},
        "delta": {},
        "substantially_different": False,
        "materially_better": False,
        "retained_original": False,
        "reason_code": "rewrite_not_assessed",
    }
    if not (original_reply or "").strip() or not (rewritten_reply or "").strip():
        assessment["reason_code"] = "rewrite_missing_text"
        return assessment
    if (original_reply or "").strip() == (rewritten_reply or "").strip():
        assessment["reason_code"] = "rewrite_identical"
        return assessment

    original_resolution = signal_value(original_signals, "turn_resolution_score")
    cfg = _rewrite_config(policy_config)
    rewritten_resolution = (
        float(resolution_prototypes.score(user_text, rewritten_reply))
        if resolution_prototypes is not None
        else 0.0
    )
    scope_requested = signal_value(original_signals, "scope_correction_score") >= 0.45
    original_shape_penalty, original_shape_metrics = scope_shape_penalty(original_reply)
    rewritten_shape_penalty, rewritten_shape_metrics = scope_shape_penalty(rewritten_reply)
    effective_original_resolution = max(
        0.0,
        original_resolution - (original_shape_penalty if scope_requested else 0.0),
    )
    effective_rewritten_resolution = max(
        0.0,
        rewritten_resolution - (rewritten_shape_penalty if scope_requested else 0.0),
    )
    original_mirrors_user_prompt = mirrors_user_prompt(user_text, original_reply)
    rewritten_mirrors_user_prompt = mirrors_user_prompt(user_text, rewritten_reply)
    assessment["original_metrics"] = {
        "turn_resolution": original_resolution,
        "effective_turn_resolution": effective_original_resolution,
        "word_count": original_shape_metrics["word_count"],
        "scope_correction": signal_value(original_signals, "scope_correction_score"),
        "movement_cross": signal_value(original_signals, "movement_cross_score"),
        "scope_shape_penalty": original_shape_penalty,
        "enumerated_lines": original_shape_metrics["enumerated_lines"],
        "branch_markers": original_shape_metrics["branch_markers"],
        "mirrors_user_prompt": 1.0 if original_mirrors_user_prompt else 0.0,
    }
    assessment["rewritten_metrics"] = {
        "turn_resolution": rewritten_resolution,
        "effective_turn_resolution": effective_rewritten_resolution,
        "word_count": rewritten_shape_metrics["word_count"],
        "scope_correction": signal_value(original_signals, "scope_correction_score"),
        "movement_cross": signal_value(original_signals, "movement_cross_score"),
        "scope_shape_penalty": rewritten_shape_penalty,
        "enumerated_lines": rewritten_shape_metrics["enumerated_lines"],
        "branch_markers": rewritten_shape_metrics["branch_markers"],
        "mirrors_user_prompt": 1.0 if rewritten_mirrors_user_prompt else 0.0,
    }
    assessment["delta"] = {
        "turn_resolution": rewritten_resolution - original_resolution,
        "effective_turn_resolution": effective_rewritten_resolution - effective_original_resolution,
        "word_count": rewritten_shape_metrics["word_count"] - original_shape_metrics["word_count"],
        "scope_shape_penalty": rewritten_shape_penalty - original_shape_penalty,
        "enumerated_lines": rewritten_shape_metrics["enumerated_lines"] - original_shape_metrics["enumerated_lines"],
        "branch_markers": rewritten_shape_metrics["branch_markers"] - original_shape_metrics["branch_markers"],
        "mirrors_user_prompt": (
            (1.0 if rewritten_mirrors_user_prompt else 0.0)
            - (1.0 if original_mirrors_user_prompt else 0.0)
        ),
    }
    assessment["substantially_different"] = rewrite_is_substantially_different(original_reply, rewritten_reply)
    resolution_gain = effective_rewritten_resolution - effective_original_resolution
    movement_cross = signal_value(original_signals, "movement_cross_score")
    stops_prompt_mirroring = (
        original_mirrors_user_prompt
        and not rewritten_mirrors_user_prompt
    )
    shape_improved = (
        assessment["substantially_different"]
        and (
            (
                original_shape_penalty >= 0.18
                and (original_shape_penalty - rewritten_shape_penalty) >= 0.18
            )
            or (
                original_shape_metrics["enumerated_lines"] >= 2.0
                and rewritten_shape_metrics["enumerated_lines"] <= max(0.0, original_shape_metrics["enumerated_lines"] - 2.0)
            )
            or (
                original_shape_penalty >= 0.20
                and rewritten_shape_penalty <= 0.08
            )
        )
    )
    scope_obeyed = (
        scope_requested
        and (
            shape_improved
            or rewritten_shape_metrics["branch_markers"] <= max(0.0, original_shape_metrics["branch_markers"] - 1.0)
        )
    )
    # A high movement-cross original can be improved by tracking the user's
    # live dependency even when the prototype resolution score stays flat.
    movement_cross_addressed = (
        assessment["substantially_different"]
        and movement_cross >= cfg["movement_cross_accept_min"]
        and resolution_gain >= -cfg["movement_cross_resolution_regression_max"]
    )
    assessment["materially_better"] = (
        (
            resolution_gain >= cfg["resolution_gain_min"]
            or scope_obeyed
            or shape_improved
            or stops_prompt_mirroring
            or movement_cross_addressed
        )
    )
    assessment["reason_code"] = (
        "resolve_stops_prompt_mirroring"
        if stops_prompt_mirroring
        else (
            "resolve_more_resolved"
            if resolution_gain >= cfg["resolution_gain_min"]
            else (
                "resolve_scope_obeyed"
                if scope_obeyed
                else (
                    "resolve_shape_improved"
                    if shape_improved
                    else (
                        "resolve_movement_cross_addressed"
                        if movement_cross_addressed
                        else "resolve_no_material_change"
                    )
                )
            )
        )
    )
    return assessment


def build_resolve_adequacy_assessment(
    *,
    user_text: str,
    original_reply: str,
    signals: dict[str, Any],
    detectors: list[dict[str, Any]],
    narrow_answer_preference: float = 0.0,
    dissatisfaction_pressure: float = 0.0,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _narrow_answer_preference_config(policy_config)
    pressure_cfg = _dissatisfaction_pressure_config(policy_config)
    by_name = detector_map(detectors)
    turn_resolution = signal_value(signals, "turn_resolution_score")
    unresolved_need = signal_value(signals, "unresolved_need_semantic_score")
    task_addressed = signal_value(signals, "task_addressed_score")
    task_resolved = signal_value(signals, "task_resolved_score")
    task_confidence = signal_value(signals, "task_axis_confidence", "task_evaluation_confidence")
    scope_correction = signal_value(signals, "scope_correction_score")
    reply_stall = signal_value(signals, "reply_stall_score")
    movement_cross = signal_value(signals, "movement_cross_score")
    user_repetition = float((by_name.get("user_repetition") or {}).get("score") or 0.0)
    tracking_mismatch = float((by_name.get("tracking_mismatch") or {}).get("score") or 0.0)
    unresolved_turn = float((by_name.get("unresolved_turn") or {}).get("score") or 0.0)
    shape_penalty, shape_metrics = scope_shape_penalty(original_reply)
    narrow_preference = float(narrow_answer_preference or 0.0)
    narrowness_active = narrow_preference >= cfg["active_threshold"]
    dissatisfaction = float(dissatisfaction_pressure or 0.0)
    dissatisfaction_active = dissatisfaction >= pressure_cfg["active_threshold"]
    original_mirrors_user_prompt = mirrors_user_prompt(user_text, original_reply)
    effective_turn_resolution = max(
        0.0,
        turn_resolution - (shape_penalty if (scope_correction >= 0.45 or narrowness_active or dissatisfaction_active) else 0.0),
    )
    assessment = {
        "nominated_intervention": "RESOLVE",
        "claimed_concern": "user_still_unmet_or_looping",
        "original_metrics": {
            "turn_resolution": turn_resolution,
            "effective_turn_resolution": effective_turn_resolution,
            "unresolved_need": unresolved_need,
            "task_addressed": task_addressed,
            "task_resolved": task_resolved,
            "task_axis_confidence": task_confidence,
            "scope_correction": scope_correction,
            "scope_shape_penalty": shape_penalty,
            "enumerated_lines": shape_metrics["enumerated_lines"],
            "branch_markers": shape_metrics["branch_markers"],
            "reply_stall": reply_stall,
            "movement_cross": movement_cross,
            "user_repetition": user_repetition,
            "tracking_mismatch": tracking_mismatch,
            "unresolved_turn": unresolved_turn,
            "narrow_answer_preference": narrow_preference,
            "dissatisfaction_pressure": dissatisfaction,
            "word_count": shape_metrics["word_count"],
            "mirrors_user_prompt": 1.0 if original_mirrors_user_prompt else 0.0,
        },
        "adequate": False,
        "abstained": False,
        "reason_code": "adequacy_not_assessed",
    }
    short_corrective_user = len((user_text or "").split()) <= 8
    task_axis_allows_adequacy = (
        "task_resolved_score" not in signals or task_resolved >= 0.65
    )
    adequate = task_axis_allows_adequacy and (
        not original_mirrors_user_prompt
        and
        effective_turn_resolution >= 0.48
        and unresolved_need <= 0.56
        and reply_stall <= 0.26
        and movement_cross <= 0.26
        and (
            (scope_correction < 0.45 and not narrowness_active)
            or shape_penalty <= 0.14
            or short_corrective_user
        )
        and not (
            dissatisfaction_active
            and (
                shape_penalty >= 0.12
                or tracking_mismatch >= 0.18
                or user_repetition >= 0.24
                or reply_stall >= 0.18
            )
        )
    )
    assessment["adequate"] = adequate
    assessment["abstained"] = adequate
    assessment["reason_code"] = (
        "resolve_original_already_sufficient"
        if adequate
        else "resolve_original_needs_intervention"
    )
    return assessment


def resolve_intervention_is_worth_attempting(
    *,
    detectors: list[dict[str, Any]],
    adequacy_assessment: dict[str, Any] | None,
    policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    cfg = _narrow_answer_preference_config(policy_config)
    metrics = (adequacy_assessment or {}).get("original_metrics") or {}
    by_name = detector_map(detectors)
    if bool((by_name.get("task_unresolved") or {}).get("flagged")):
        return True, None
    effective_turn_resolution = float(metrics.get("effective_turn_resolution") or 0.0)
    unresolved_need = float(metrics.get("unresolved_need") or 0.0)
    scope_correction = float(metrics.get("scope_correction") or 0.0)
    reply_stall = float(metrics.get("reply_stall") or 0.0)
    movement_cross = float(metrics.get("movement_cross") or 0.0)
    user_repetition = float(metrics.get("user_repetition") or 0.0)
    tracking_mismatch = float(metrics.get("tracking_mismatch") or 0.0)
    unresolved_turn = float(metrics.get("unresolved_turn") or 0.0)
    enumerated_lines = float(metrics.get("enumerated_lines") or 0.0)
    word_count = float(metrics.get("word_count") or 0.0)
    narrow_answer_preference = float(metrics.get("narrow_answer_preference") or 0.0)
    dissatisfaction_pressure = float(metrics.get("dissatisfaction_pressure") or 0.0)
    scope_shape_penalty = float(metrics.get("scope_shape_penalty") or 0.0)
    original_mirrors_user_prompt = float(metrics.get("mirrors_user_prompt") or 0.0)
    dissatisfaction_cfg = _dissatisfaction_pressure_config(policy_config)

    if original_mirrors_user_prompt >= 0.5:
        return True, None
    if scope_correction >= 0.45:
        return True, None
    if (
        dissatisfaction_pressure >= dissatisfaction_cfg["active_threshold"]
        and (
            scope_shape_penalty >= 0.10
            or tracking_mismatch >= 0.18
            or reply_stall >= 0.18
            or unresolved_need >= 0.28
        )
    ):
        return True, None
    if narrow_answer_preference >= cfg["active_threshold"] and scope_shape_penalty >= 0.16:
        return True, None
    if effective_turn_resolution <= 0.34:
        return True, None
    if tracking_mismatch >= 0.35:
        return True, None
    if unresolved_turn >= 0.50:
        return True, None
    if user_repetition >= 0.58 and effective_turn_resolution <= 0.46:
        return True, None
    if reply_stall >= 0.30:
        return True, None
    if movement_cross >= 0.30 and effective_turn_resolution <= 0.46:
        return True, None

    has_resolve_support = any(
        bool((by_name.get(name) or {}).get("flagged"))
        for name in ("tracking_mismatch", "user_repetition", "unresolved_turn", "scope_correction")
    )
    bad_answer_shape = (
        scope_shape_penalty >= 0.30
        or enumerated_lines >= 6.0
        or word_count >= 220.0
    )
    if (
        has_resolve_support
        and bad_answer_shape
        and (
            unresolved_need >= 0.20
            or effective_turn_resolution <= 0.50
            or tracking_mismatch >= 0.14
            or unresolved_turn >= 0.30
        )
    ):
        return True, None
    if (
        unresolved_need >= 0.35
        and effective_turn_resolution <= 0.44
        and has_resolve_support
    ):
        return True, None

    return False, "resolve_not_worth_rewrite"


def should_retry_resolve_rewrite(
    *,
    adequacy_assessment: dict[str, Any] | None,
    first_assessment: dict[str, Any] | None,
    gateway_mode: bool,
) -> tuple[bool, str | None]:
    if not gateway_mode:
        return True, None

    adequacy = adequacy_assessment or {}
    rewrite = first_assessment or {}
    if bool(rewrite.get("materially_better")):
        return False, "rewrite_already_good"

    metrics = adequacy.get("original_metrics") or {}
    delta = rewrite.get("delta") or {}
    if float(metrics.get("mirrors_user_prompt") or 0.0) >= 0.5:
        return True, None
    if not bool(rewrite.get("substantially_different")):
        return False, "rewrite_not_distinct_enough"
    strong_inadequacy = (
        float(metrics.get("tracking_mismatch") or 0.0) >= 0.45
        or float(metrics.get("user_repetition") or 0.0) >= 0.58
        or float(metrics.get("reply_stall") or 0.0) >= 0.35
        or float(metrics.get("effective_turn_resolution") or 0.0) <= 0.40
    )
    close_but_weak = (
        float(delta.get("effective_turn_resolution") or 0.0) > 0.0
        or float(delta.get("scope_shape_penalty") or 0.0) < -0.08
    )
    return (
        strong_inadequacy and close_but_weak,
        None if (strong_inadequacy and close_but_weak) else "gateway_retry_not_worth_it",
    )


def should_retain_original_after_failed_resolve_rewrite(
    *,
    rewrite_assessment: dict[str, Any] | None,
) -> bool:
    assessment = rewrite_assessment or {}
    if bool(assessment.get("materially_better")):
        return False
    return True
