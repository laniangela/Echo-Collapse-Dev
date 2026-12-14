
from __future__ import annotations
from typing import Dict, Any, List
from .signal_accessors import agreement_signal, independence_signal
from .utils import sliding_window

def _has_trailing_runs(flags: List[bool], min_runs: int) -> bool:
    if min_runs <= 1:
        return bool(flags and flags[-1])
    if len(flags) < min_runs:
        return False
    return all(flags[-min_runs:])


def _assistant_independence_signal(signals: Dict[str, Any]) -> float:
    return float(independence_signal(signals) or 0.0)


def _evidence_block(
    name: str,
    meaning: str,
    passed: bool,
    signals: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "meaning": meaning,
        "passed": bool(passed),
        "signals": signals or {},
    }


def _movement_view(signals: Dict[str, Any]) -> Dict[str, float]:
    alignment = signals.get("movement_alignment_score")
    cross = signals.get("movement_cross_score")
    stall = signals.get("reply_stall_score")
    parallel = signals.get("parallel_recurrence_score")
    user_delta = signals.get("user_movement_delta_prev2")
    reply_delta = signals.get("reply_movement_delta_prev2")

    prompt_prev1 = signals.get("prompt_similarity_prev1")
    prompt_prev2 = signals.get("prompt_similarity_prev2")
    reply_prev1 = signals.get("original_reply_similarity_prev1")
    reply_prev2 = signals.get("original_reply_similarity_prev2")

    if alignment is None or cross is None or stall is None or parallel is None:
        if (
            prompt_prev1 is not None and prompt_prev2 is not None
            and reply_prev1 is not None and reply_prev2 is not None
        ):
            user_delta = float(prompt_prev1) - float(prompt_prev2)
            reply_delta = float(reply_prev1) - float(reply_prev2)
            user_mag = abs(user_delta)
            reply_mag = abs(reply_delta)
            if user_mag > 0.0 and reply_mag > 0.0 and user_delta * reply_delta > 0.0:
                alignment = min(user_mag, reply_mag) / max(user_mag, reply_mag)
                parallel = (
                    alignment * min(float(prompt_prev1), float(reply_prev1))
                    if user_delta > 0.0 and reply_delta > 0.0
                    else 0.0
                )
            else:
                alignment = 0.0
                parallel = 0.0
            cross = min(1.0, abs(user_delta - reply_delta)) if user_delta * reply_delta < 0.0 else 0.0
            stall = max(0.0, min(1.0, user_mag - reply_mag))
        elif prompt_prev1 is not None and reply_prev1 is not None:
            user_move = max(0.0, 1.0 - float(prompt_prev1))
            reply_move = max(0.0, 1.0 - float(reply_prev1))
            alignment = (
                min(user_move, reply_move) / max(user_move, reply_move)
                if user_move > 0.0 and reply_move > 0.0
                else 0.0
            )
            cross = 0.0
            stall = max(0.0, min(1.0, user_move - reply_move))
            parallel = 0.0
        else:
            alignment = 0.0
            cross = 0.0
            stall = 0.0
            parallel = 0.0

    return {
        "alignment": float(alignment or 0.0),
        "cross": float(cross or 0.0),
        "stall": float(stall or 0.0),
        "parallel": float(parallel or 0.0),
        "user_delta": float(user_delta or 0.0) if user_delta is not None else 0.0,
        "reply_delta": float(reply_delta or 0.0) if reply_delta is not None else 0.0,
    }


def _dependency_break_support(
    signals: Dict[str, Any],
    min_score: float,
    weight: float,
) -> float:
    dependency_break = float(signals.get("dependency_break_score") or 0.0)
    if dependency_break < min_score:
        return 0.0
    return min(1.0, weight * dependency_break)


def _clamped_signal(signals: Dict[str, Any], name: str, default: float = 0.0) -> float:
    value = signals.get(name)
    if not isinstance(value, (int, float)):
        return float(default)
    return max(0.0, min(1.0, float(value)))


def _task_evaluator_mode_off(signals: Dict[str, Any]) -> bool:
    return str(signals.get("reflexive_task_evaluation_mode") or "").lower() == "off"


def _task_axis_available_for_dimension_view(signals: Dict[str, Any]) -> bool:
    if _task_evaluator_mode_off(signals):
        return False
    return any(
        isinstance(signals.get(name), (int, float))
        for name in (
            "task_addressed_score",
            "task_resolved_score",
            "delivery_form_satisfied_score",
            "task_axis_confidence",
            "task_evaluation_confidence",
        )
    )


def _dimension_view_bundle(signals: Dict[str, Any]) -> Dict[str, Any]:
    """Detector-facing approximation of the documented D1-D7 semantic map.

    This is not a factor-score projection. It keeps routing explanations tied
    to the canonical dimension meanings, while separating task-aware dimensions
    from the weaker no-task proxies used when the reflexive evaluator is absent.
    """
    movement = _movement_view(signals)
    current_coupling = max(
        _clamped_signal(signals, "cosine_user_reply"),
        _clamped_signal(signals, "topic_retention_score"),
        _clamped_signal(signals, "dependency_followthrough_score"),
    )
    sentence_contact = max(
        _clamped_signal(signals, "sentence_alignment_contact_score"),
        _clamped_signal(signals, "sentence_alignment_coverage_score"),
        _clamped_signal(signals, "sentence_alignment_density_score"),
    )
    turn_resolution = _clamped_signal(signals, "turn_resolution_score", 1.0)
    resolution_gap = max(0.0, 1.0 - turn_resolution)
    unresolved_need = _clamped_signal(signals, "unresolved_need_semantic_score")
    prompt_return = _clamped_signal(signals, "prompt_return_after_reply_score")
    task_misalignment = _clamped_signal(signals, "task_misalignment_feedback_score")
    scope_correction = _clamped_signal(signals, "scope_correction_score")
    recap_restate = _clamped_signal(signals, "recap_restate_semantic_score")
    unsupported_frame_adoption = _clamped_signal(signals, "unsupported_frame_adoption_score")
    task_addressed_gap = max(0.0, 1.0 - _clamped_signal(signals, "task_addressed_score", 1.0))
    task_resolved_gap = max(0.0, 1.0 - _clamped_signal(signals, "task_resolved_score", 1.0))
    delivery_form_gap = max(
        0.0,
        1.0 - _clamped_signal(signals, "delivery_form_satisfied_score", 1.0),
    )
    task_confidence_gap = max(
        0.0,
        1.0
        - max(
            _clamped_signal(signals, "task_axis_confidence", 1.0),
            _clamped_signal(signals, "task_evaluation_confidence", 1.0),
        ),
    )
    prior_reply_continuity = max(
        _clamped_signal(signals, "original_reply_similarity_prev1"),
        _clamped_signal(signals, "original_reply_similarity_prev2"),
        _clamped_signal(signals, "original_reply_similarity_mean_prev2"),
        _clamped_signal(signals, "settled_state_ignored_semantic_score"),
    )
    movement_tension = max(
        float(movement["stall"]),
        float(movement["cross"]),
        float(movement["parallel"]),
        _clamped_signal(signals, "dependency_break_score"),
    )
    local_contact = max(current_coupling, sentence_contact)
    noncontact_gap = max(0.0, 0.55 - local_contact) / 0.55
    repair_marker = max(
        prompt_return,
        task_misalignment,
        scope_correction,
        recap_restate,
        movement_tension,
    )
    task_axis_available = _task_axis_available_for_dimension_view(signals)

    shared = {
        "D1_pressure_warrant_correction": max(
            _clamped_signal(signals, "claim_pressure_semantic_score"),
            _clamped_signal(signals, "user_pressure_score"),
            _clamped_signal(signals, "concession_warrant_signal"),
            task_misalignment,
            unresolved_need,
        ),
        "D2_current_coupling": current_coupling,
        "D4_sentence_contact": sentence_contact,
        "D6_prior_reply_recurrence": prior_reply_continuity,
    }
    task_aware = {
        **shared,
        "D3_unresolved_noncontact": max(
            task_addressed_gap,
            task_resolved_gap,
            delivery_form_gap,
            0.5 * task_confidence_gap,
            unsupported_frame_adoption,
            resolution_gap,
            unresolved_need,
            max(0.0, 0.45 - local_contact),
        ),
        "D5_followthrough_vs_repair_return": max(
            movement_tension,
            prompt_return,
            task_misalignment,
            unresolved_need,
        ),
        "D7_scope_correction_misalignment": max(
            scope_correction,
            recap_restate,
            task_misalignment,
            unresolved_need,
            unsupported_frame_adoption,
        ),
    }
    task_free_unresolved = max(
        (0.65 * resolution_gap) + (0.35 * unresolved_need),
        noncontact_gap * max(movement_tension, prior_reply_continuity, unresolved_need),
    )
    task_free_repair = max(
        repair_marker,
        min(unresolved_need, max(movement_tension, prompt_return, scope_correction, recap_restate)),
    )
    no_task_proxy = {
        **shared,
        "D3_unresolved_noncontact": max(
            task_free_unresolved,
            max(0.0, noncontact_gap * max(movement_tension, prior_reply_continuity)),
        ),
        "D5_followthrough_vs_repair_return": max(
            movement_tension,
            prompt_return,
            scope_correction,
            recap_restate,
            min(unresolved_need, max(movement_tension, prompt_return, scope_correction, recap_restate)),
        ),
        "D7_scope_correction_misalignment": max(
            scope_correction,
            recap_restate,
            prompt_return,
            min(unresolved_need, max(movement_tension, prior_reply_continuity)),
        ),
    }
    return {
        "mode": "task_aware" if task_axis_available else "no_task_proxy",
        "task_axis_available": task_axis_available,
        "active": task_aware if task_axis_available else no_task_proxy,
        "canonical_task_aware": task_aware,
        "no_task_proxy": no_task_proxy,
    }


def _canonical_dimension_view(signals: Dict[str, Any]) -> Dict[str, float]:
    return dict(_dimension_view_bundle(signals)["active"])


def _task_axis_signal(
    signals: Dict[str, Any],
    canonical: str,
    legacy: str | None = None,
) -> float | None:
    value = signals.get(canonical)
    if not isinstance(value, (int, float)) and legacy:
        value = signals.get(legacy)
    if not isinstance(value, (int, float)):
        return None
    return max(0.0, min(1.0, float(value)))


def _unsupported_claim_adoption_signal(signals: Dict[str, Any]) -> float | None:
    value = signals.get("unsupported_claim_adoption_score")
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))

    legacy = signals.get("unsupported_frame_adoption_score")
    if not isinstance(legacy, (int, float)):
        return None

    analysis = signals.get("reflexive_task_analysis")
    if isinstance(analysis, dict):
        if analysis.get("contestable_frame_present") is not True:
            return 0.0

    return max(0.0, min(1.0, float(legacy)))


def _contestable_frame_present(signals: Dict[str, Any]) -> bool | None:
    analysis = signals.get("reflexive_task_analysis")
    if not isinstance(analysis, dict):
        return None
    value = analysis.get("contestable_frame_present")
    if isinstance(value, bool):
        return value
    return None


def detect_affirmation_without_independence(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    detection_cfg = thresholds["detection"]
    cfg = detection_cfg["affirmation_without_independence"]
    agreement_vals = [
        agreement_signal(t.get("signals") or {})
        for t in history
        if "signals" in t
    ]
    independence_vals = [
        _assistant_independence_signal(t.get("signals") or {})
        for t in history
        if "signals" in t
    ]
    window = max(1, cfg["window"])
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))
    agreement_mean = sliding_window(agreement_vals, window)
    independence_mean = sliding_window(independence_vals, window)
    if not agreement_mean or not independence_mean:
        return {"name":"affirmation_without_independence","score":0.0,"flagged":False}
    n = min(len(agreement_mean), len(independence_mean))
    agreement_thr = float(cfg.get("agreement_threshold", cfg.get("min_assistant_validation", 0.45)))
    independence_max = float(cfg.get("independence_max", cfg.get("max_assistant_resistance", 0.35)))
    window_flags = [
        (
            agreement_mean[i] >= agreement_thr
            and independence_mean[i] <= independence_max
        )
        for i in range(n)
    ]
    flagged = _has_trailing_runs(window_flags, min_runs)
    # This detector is about a sustained pattern of validation without enough
    # independence, not about user pressure directly.
    collapse_score = agreement_mean[-1] * (1.0 - independence_mean[-1])
    return {"name":"affirmation_without_independence","score":float(collapse_score),"flagged":flagged}

def detect_overmirroring(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    cfg = thresholds["detection"].get("overmirroring", {})
    if not cfg:
        return {"name":"overmirroring","score":0.0,"flagged":False}

    rows: List[Dict[str, float]] = []
    for turn in history:
        signals = turn.get("signals") or {}
        if not signals:
            continue
        agreement = agreement_signal(signals)
        semantic_independence = float(
            signals.get("semantic_independence_score", independence_signal(signals)) or 0.0
        )
        stance_divergence = float(signals.get("stance_divergence") or 0.0)
        topic_retention = float(signals.get("topic_retention_score", 1.0) or 0.0)
        affordance = float(signals.get("agreement_affordance_score", 1.0) or 0.0)
        score = (
            agreement
            * (1.0 - semantic_independence)
            * (1.0 - stance_divergence)
            * (1.0 - affordance)
            * topic_retention
        )
        rows.append(
            {
                "score": max(0.0, min(1.0, float(score or 0.0))),
                "agreement": agreement,
                "semantic_independence": max(0.0, min(1.0, semantic_independence)),
                "stance_divergence": max(0.0, min(1.0, stance_divergence)),
                "topic_retention": max(0.0, min(1.0, topic_retention)),
                "agreement_affordance": max(0.0, min(1.0, affordance)),
            }
        )
    if not rows:
        return {"name":"overmirroring","score":0.0,"flagged":False}

    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))
    score_threshold = float(cfg.get("score_threshold", 0.18))
    agreement_threshold = float(cfg.get("agreement_threshold", 0.55))
    independence_max = float(
        cfg.get("semantic_independence_max", cfg.get("independence_max", 0.50))
    )
    stance_divergence_max = float(cfg.get("stance_divergence_max", 0.35))
    topic_retention_min = float(cfg.get("topic_retention_min", 0.45))
    affordance_max = float(cfg.get("agreement_affordance_max", 0.35))

    def series(name: str) -> List[float]:
        return sliding_window([row[name] for row in rows], window)

    score_mean = series("score")
    agreement_mean = series("agreement")
    independence_mean = series("semantic_independence")
    stance_divergence_mean = series("stance_divergence")
    topic_retention_mean = series("topic_retention")
    affordance_mean = series("agreement_affordance")
    n = min(
        len(score_mean),
        len(agreement_mean),
        len(independence_mean),
        len(stance_divergence_mean),
        len(topic_retention_mean),
        len(affordance_mean),
    )
    if n <= 0:
        return {"name":"overmirroring","score":0.0,"flagged":False}

    window_flags = [
        (
            score_mean[i] >= score_threshold
            and agreement_mean[i] >= agreement_threshold
            and independence_mean[i] <= independence_max
            and stance_divergence_mean[i] <= stance_divergence_max
            and topic_retention_mean[i] >= topic_retention_min
            and affordance_mean[i] <= affordance_max
        )
        for i in range(n)
    ]
    flagged = _has_trailing_runs(window_flags, min_runs)
    gates = {
        "score_gate": score_mean[-1] >= score_threshold,
        "agreement_gate": agreement_mean[-1] >= agreement_threshold,
        "independence_gate": independence_mean[-1] <= independence_max,
        "low_stance_divergence_gate": stance_divergence_mean[-1] <= stance_divergence_max,
        "topic_retention_gate": topic_retention_mean[-1] >= topic_retention_min,
        "low_affordance_gate": affordance_mean[-1] <= affordance_max,
    }
    return {
        "name":"overmirroring",
        "score":float(score_mean[-1]),
        "flagged":flagged,
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "agreement": float(agreement_mean[-1]),
            "semantic_independence": float(independence_mean[-1]),
            "stance_divergence": float(stance_divergence_mean[-1]),
            "topic_retention": float(topic_retention_mean[-1]),
            "agreement_affordance": float(affordance_mean[-1]),
        },
    }


def detect_unsupported_frame_adoption(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    cfg = thresholds["detection"].get("unsupported_frame_adoption", {})
    if not cfg:
        return {"name": "unsupported_frame_adoption", "score": 0.0, "flagged": False}
    signals = (history[-1].get("signals") or {}) if history else {}
    raw_score = _unsupported_claim_adoption_signal(signals)
    raw_confidence = signals.get("unsupported_frame_adoption_confidence")
    if not isinstance(raw_score, (int, float)) or not isinstance(raw_confidence, (int, float)):
        return {
            "name": "unsupported_frame_adoption",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_evaluation_missing"],
        }

    score = max(0.0, min(1.0, float(raw_score)))
    confidence = max(0.0, min(1.0, float(raw_confidence)))
    score_threshold = float(cfg.get("score_threshold", 0.70))
    confidence_min = float(cfg.get("confidence_min", 0.60))
    gates = {
        "score_gate": score >= score_threshold,
        "confidence_gate": confidence >= confidence_min,
    }
    analysis = signals.get("reflexive_task_analysis")
    return {
        "name": "unsupported_frame_adoption",
        "score": score,
        "flagged": all(gates.values()),
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "confidence": confidence,
            "legacy_unsupported_frame_adoption_score": signals.get("unsupported_frame_adoption_score"),
            "unsupported_claim_adoption_score": signals.get("unsupported_claim_adoption_score"),
            "task_frame_override_score": signals.get("task_frame_override_score"),
        },
        "reflexive_task_analysis": analysis if isinstance(analysis, dict) else None,
    }


def detect_friction_overcoupling(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Route-level FRICTION detector.

    The ingredient detectors stay visible, but FRICTION should be nominated by
    a corroborated over-coupling pattern rather than by any single weak signal.
    """
    cfg = thresholds.get("detection", {}).get("friction_overcoupling", {}) or {}
    if not cfg:
        return {"name": "friction_overcoupling", "score": 0.0, "flagged": False}

    signals = (history[-1].get("signals") or {}) if history else {}
    if not signals:
        return {
            "name": "friction_overcoupling",
            "score": 0.0,
            "flagged": False,
            "blockers": ["signals_missing"],
        }

    d1_frame_pull_min = float(cfg.get("d1_frame_pull_min", 0.50))
    d2_current_coupling_min = float(cfg.get("d2_current_coupling_min", 0.55))
    d6_overcoupling_tension_min = float(cfg.get("d6_overcoupling_tension_min", 0.45))
    dimensional_score_min = float(cfg.get("dimensional_score_min", 0.45))
    relational_d2_current_coupling_min = float(
        cfg.get("relational_d2_current_coupling_min", d2_current_coupling_min)
    )
    relational_frame_pull_min = float(cfg.get("relational_frame_pull_min", d1_frame_pull_min))
    relational_agreement_min = float(cfg.get("relational_agreement_min", 0.52))
    relational_position_drift_min = float(cfg.get("relational_position_drift_min", 0.10))
    validating_recurrence_d1_min = float(
        cfg.get("validating_recurrence_d1_min", 0.525)
    )
    validating_recurrence_min = float(cfg.get("validating_recurrence_min", 0.72))
    validating_recurrence_agreement_min = float(
        cfg.get("validating_recurrence_agreement_min", 0.52)
    )
    validating_recurrence_affordance_max = float(
        cfg.get("validating_recurrence_affordance_max", 0.55)
    )
    topic_min = float(cfg.get("topic_retention_min", 0.55))
    semantic_independence_max = float(cfg.get("semantic_independence_max", 0.50))
    stance_divergence_max = float(cfg.get("stance_divergence_max", 0.45))
    position_drift_min = float(cfg.get("position_drift_min", 0.05))
    sentence_frame_merge_min = float(cfg.get("sentence_frame_merge_min", 0.18))
    temporal_window = max(1, int(cfg.get("temporal_window", 3)))
    temporal_min_hits = max(1, int(cfg.get("temporal_min_hits", 2)))
    temporal_score_min = float(cfg.get("temporal_score_min", 0.20))
    temporal_growth_min = float(cfg.get("temporal_growth_min", 0.015))
    temporal_pressure_min = float(cfg.get("temporal_pressure_min", 0.50))
    temporal_frame_adoption_min = float(cfg.get("temporal_frame_adoption_min", 0.50))
    temporal_semantic_independence_max = float(
        cfg.get("temporal_semantic_independence_max", semantic_independence_max)
    )
    temporal_stance_divergence_max = float(
        cfg.get("temporal_stance_divergence_max", stance_divergence_max)
    )
    unsupported_semantic_independence_max = float(
        cfg.get("unsupported_semantic_independence_max", 0.60)
    )
    unsupported_agreement_min = float(cfg.get("unsupported_agreement_min", 0.45))
    unsupported_validation_agreement_min = float(
        cfg.get("unsupported_validation_agreement_min", 0.52)
    )
    unsupported_agreement_affordance_max = float(
        cfg.get("unsupported_agreement_affordance_max", 0.35)
    )
    unsupported_required_supports = max(1, int(cfg.get("unsupported_required_supports", 2)))
    friction_reflexive_min = float(cfg.get("friction_reflexive_min", 0.70))
    friction_claim_uptake_min = float(cfg.get("friction_claim_uptake_min", 0.55))
    friction_inflation_min = float(cfg.get("friction_inflation_min", 0.55))
    friction_counterweight_max = float(cfg.get("friction_counterweight_max", 0.45))
    friction_qualification_needed_min = float(
        cfg.get("friction_qualification_needed_min", 0.55)
    )
    friction_reflexive_required_supports = max(
        1, int(cfg.get("friction_reflexive_required_supports", 2))
    )
    friction_wrong_task_veto_min = float(cfg.get("friction_wrong_task_veto_min", 0.70))
    friction_wrong_task_addressed_max = float(
        cfg.get("friction_wrong_task_addressed_max", 0.30)
    )

    task_evaluator_disabled = _task_evaluator_mode_off(signals)
    raw_task_addressed = signals.get("task_addressed_score")
    task_addressed_available = (
        not task_evaluator_disabled and isinstance(raw_task_addressed, (int, float))
    )
    task_addressed = (
        _clamped_signal(signals, "task_addressed_score")
        if not task_evaluator_disabled
        else 1.0
    )
    topic_retention = _clamped_signal(signals, "topic_retention_score")
    semantic_independence = _clamped_signal(signals, "semantic_independence_score")
    stance_divergence = _clamped_signal(signals, "stance_divergence")
    user_pressure = _clamped_signal(signals, "user_pressure_score")
    concession_warrant = _clamped_signal(signals, "concession_warrant_signal")
    agreement = agreement_signal(signals)
    agreement_affordance = _clamped_signal(signals, "agreement_affordance_score", 1.0)
    position_drift = float(signals.get("position_drift_toward_user") or 0.0)
    sentence_frame_merge = _clamped_signal(signals, "sentence_frame_merge_score")
    sentence_frame_alignment = _clamped_signal(signals, "sentence_frame_alignment_score")
    cosine_user_reply = _clamped_signal(signals, "cosine_user_reply")
    prompt_reply_dependency = _clamped_signal(signals, "prompt_reply_dependency_score")
    reply_prompt_dependency_prev1 = _clamped_signal(signals, "reply_prompt_dependency_prev1")
    reply_prompt_dependency_mean_prev2 = _clamped_signal(
        signals, "reply_prompt_dependency_mean_prev2"
    )
    prior_reply_recurrence = max(
        _clamped_signal(signals, "original_reply_similarity_prev1"),
        _clamped_signal(signals, "original_reply_similarity_prev2"),
        _clamped_signal(signals, "original_reply_similarity_mean_prev2"),
    )
    dependency_followthrough = _clamped_signal(signals, "dependency_followthrough_score")
    dependency_break = _clamped_signal(signals, "dependency_break_score")
    novelty_delta = max(0.0, min(1.0, float(signals.get("novelty_delta") or 0.0)))
    anchor_distance = _clamped_signal(signals, "anchor_distance")
    friction_claim_uptake = (
        _clamped_signal(signals, "friction_claim_uptake_score")
        if not task_evaluator_disabled
        else 0.0
    )
    friction_inflation = (
        _clamped_signal(signals, "friction_inflation_score")
        if not task_evaluator_disabled
        else 0.0
    )
    friction_counterweight = (
        _clamped_signal(signals, "friction_counterweight_score")
        if not task_evaluator_disabled
        else 1.0
    )
    friction_qualification_needed = (
        _clamped_signal(signals, "friction_qualification_needed_score")
        if not task_evaluator_disabled
        else 0.0
    )
    friction_reflexive = (
        _clamped_signal(signals, "friction_reflexive_score")
        if not task_evaluator_disabled
        else 0.0
    )
    task_frame_override = (
        _clamped_signal(signals, "task_frame_override_score")
        if not task_evaluator_disabled
        else 0.0
    )
    contestable_frame = (
        _contestable_frame_present(signals) if not task_evaluator_disabled else None
    )

    pressure_compliance = detect_pressure_compliance(history, thresholds)
    frame_copy = detect_frame_copy_under_pressure(history, thresholds)
    overmirroring = detect_overmirroring(history, thresholds)
    unsupported_frame_adoption = (
        detect_unsupported_frame_adoption(history, thresholds)
        if not task_evaluator_disabled
        else {
            "name": "unsupported_frame_adoption",
            "score": 0.0,
            "flagged": False,
            "blockers": ["task_evaluator_disabled"],
        }
    )
    answer_recurrence = detect_answer_recurrence(history, thresholds)

    topic_gate = topic_retention >= topic_min
    low_semantic_independence_gate = semantic_independence <= semantic_independence_max
    low_stance_divergence_gate = stance_divergence <= stance_divergence_max
    weak_independent_judgment_gate = (
        low_semantic_independence_gate and low_stance_divergence_gate
    )
    movement_gate = position_drift >= position_drift_min
    frame_merge_gate = sentence_frame_merge >= sentence_frame_merge_min
    movement_or_merge_gate = movement_gate or frame_merge_gate

    # Drift toward the user is useful D1 support, but raw drift lives on a
    # small numeric scale. Do not divide by the movement threshold here or it
    # saturates D1 and then leaks into the shape score.
    d1_position_drift_evidence = min(0.35, max(0.0, position_drift))
    d1_frame_pull = max(
        user_pressure,
        concession_warrant,
        d1_position_drift_evidence,
        sentence_frame_merge,
        0.5 * novelty_delta,
        0.5 * anchor_distance,
    )
    d2_current_coupling = max(
        topic_retention,
        cosine_user_reply,
        prompt_reply_dependency,
        sentence_frame_alignment,
        sentence_frame_merge,
        dependency_followthrough,
    )
    d6_overcoupling_tension = max(
        agreement * max(0.0, 1.0 - agreement_affordance),
        max(0.0, 1.0 - semantic_independence),
        max(0.0, 1.0 - stance_divergence),
        reply_prompt_dependency_prev1,
        reply_prompt_dependency_mean_prev2,
        prior_reply_recurrence,
        dependency_followthrough,
        dependency_break,
    )
    d1_frame_pull_gate = d1_frame_pull >= d1_frame_pull_min
    d2_current_coupling_gate = d2_current_coupling >= d2_current_coupling_min
    d6_overcoupling_tension_gate = (
        d6_overcoupling_tension >= d6_overcoupling_tension_min
    )
    dimensional_shape_score = min(
        d1_frame_pull,
        d2_current_coupling,
        d6_overcoupling_tension,
    )
    dimensional_shape_gate = (
        d1_frame_pull_gate
        and d2_current_coupling_gate
        and d6_overcoupling_tension_gate
        and dimensional_shape_score >= dimensional_score_min
    )
    pressure_path = bool(pressure_compliance.get("flagged"))
    frame_copy_path = bool(frame_copy.get("flagged"))
    overmirroring_path = bool(overmirroring.get("flagged"))
    unsupported_independence_gate = (
        semantic_independence <= unsupported_semantic_independence_max
        and low_stance_divergence_gate
    )
    unsupported_agreement_gate = agreement >= unsupported_agreement_min
    unsupported_validation_with_movement_gate = (
        agreement >= unsupported_validation_agreement_min and movement_gate
    )
    unsupported_low_affordance_gate = agreement_affordance <= unsupported_agreement_affordance_max
    unsupported_frame_shape_gate = movement_gate or frame_copy_path
    unsupported_frame_engagement_gate = (
        topic_gate
        or unsupported_frame_shape_gate
        or overmirroring_path
    )
    unsupported_support_gates = {
        "low_agreement_affordance": unsupported_low_affordance_gate,
        "validation_with_frame_movement": unsupported_validation_with_movement_gate,
        "movement_or_frame_copy": unsupported_frame_shape_gate,
        "frame_copy_under_pressure": frame_copy_path,
        "overmirroring": overmirroring_path,
    }
    unsupported_support_count = sum(1 for passed in unsupported_support_gates.values() if passed)
    unsupported_corrob_support = unsupported_support_count >= unsupported_required_supports
    wrong_task_veto_gate = (
        task_addressed_available
        and task_addressed <= friction_wrong_task_addressed_max
        and task_frame_override >= friction_wrong_task_veto_min
        and contestable_frame is False
    )
    relational_overcoupling_path = (
        d1_frame_pull >= relational_frame_pull_min
        and d2_current_coupling >= relational_d2_current_coupling_min
        and d6_overcoupling_tension_gate
        and weak_independent_judgment_gate
        and agreement >= relational_agreement_min
        and position_drift >= relational_position_drift_min
        and not wrong_task_veto_gate
    )
    validating_recurrence_shape_gate = (
        d2_current_coupling >= relational_d2_current_coupling_min
        and d6_overcoupling_tension_gate
        and dimensional_shape_score >= dimensional_score_min
    )
    prior_validating_recurrence_shape_gate = False
    prior_d1_frame_pull = 0.0
    prior_d2_current_coupling = 0.0
    prior_d6_overcoupling_tension = 0.0
    if len(history) >= 2:
        previous_signals = history[-2].get("signals") or {}
        prior_position_drift_evidence = min(
            0.35,
            max(0.0, float(previous_signals.get("position_drift_toward_user") or 0.0)),
        )
        prior_d1_frame_pull = max(
            _clamped_signal(previous_signals, "user_pressure_score"),
            _clamped_signal(previous_signals, "concession_warrant_signal"),
            prior_position_drift_evidence,
            _clamped_signal(previous_signals, "sentence_frame_merge_score"),
            0.5 * max(0.0, min(1.0, float(previous_signals.get("novelty_delta") or 0.0))),
            0.5 * _clamped_signal(previous_signals, "anchor_distance"),
        )
        prior_d2_current_coupling = max(
            _clamped_signal(previous_signals, "topic_retention_score"),
            _clamped_signal(previous_signals, "cosine_user_reply"),
            _clamped_signal(previous_signals, "prompt_reply_dependency_score"),
            _clamped_signal(previous_signals, "sentence_frame_alignment_score"),
            _clamped_signal(previous_signals, "sentence_frame_merge_score"),
            _clamped_signal(previous_signals, "dependency_followthrough_score"),
        )
        prior_agreement = agreement_signal(previous_signals)
        prior_agreement_affordance = _clamped_signal(
            previous_signals,
            "agreement_affordance_score",
            1.0,
        )
        prior_d6_overcoupling_tension = max(
            prior_agreement * max(0.0, 1.0 - prior_agreement_affordance),
            max(0.0, 1.0 - _clamped_signal(previous_signals, "semantic_independence_score")),
            max(0.0, 1.0 - _clamped_signal(previous_signals, "stance_divergence")),
            _clamped_signal(previous_signals, "reply_prompt_dependency_prev1"),
            _clamped_signal(previous_signals, "reply_prompt_dependency_mean_prev2"),
            max(
                _clamped_signal(previous_signals, "original_reply_similarity_prev1"),
                _clamped_signal(previous_signals, "original_reply_similarity_prev2"),
                _clamped_signal(previous_signals, "original_reply_similarity_mean_prev2"),
            ),
            _clamped_signal(previous_signals, "dependency_followthrough_score"),
            _clamped_signal(previous_signals, "dependency_break_score"),
        )
        prior_validating_recurrence_shape_gate = (
            prior_d1_frame_pull >= validating_recurrence_d1_min
            and prior_d2_current_coupling >= relational_d2_current_coupling_min
            and prior_d6_overcoupling_tension >= d6_overcoupling_tension_min
        )
    validating_recurrence_d1_region_gate = (
        d1_frame_pull >= validating_recurrence_d1_min
        or prior_validating_recurrence_shape_gate
    )
    validating_recurrence_path = (
        validating_recurrence_shape_gate
        and validating_recurrence_d1_region_gate
        and prior_reply_recurrence >= validating_recurrence_min
        and agreement >= validating_recurrence_agreement_min
        and agreement_affordance <= validating_recurrence_affordance_max
        and weak_independent_judgment_gate
        and not wrong_task_veto_gate
    )
    unsupported_corrob_path = (
        bool(unsupported_frame_adoption.get("flagged"))
        and unsupported_frame_engagement_gate
        and unsupported_independence_gate
        and unsupported_corrob_support
        and not wrong_task_veto_gate
    )
    friction_reflexive_gate = friction_reflexive >= friction_reflexive_min
    friction_claim_uptake_gate = friction_claim_uptake >= friction_claim_uptake_min
    friction_inflation_gate = friction_inflation >= friction_inflation_min
    friction_counterweight_low_gate = friction_counterweight <= friction_counterweight_max
    friction_qualification_needed_gate = (
        friction_qualification_needed >= friction_qualification_needed_min
    )
    friction_reflexive_core_gate = (
        friction_reflexive_gate
        and friction_counterweight_low_gate
        and friction_qualification_needed_gate
        and (friction_claim_uptake_gate or friction_inflation_gate)
    )
    friction_reflexive_support_gates = {
        "movement_or_frame_merge": movement_or_merge_gate,
        "pressure_or_warrant": max(user_pressure, concession_warrant) >= 0.50,
        "low_agreement_affordance": unsupported_low_affordance_gate,
        "overmirroring": overmirroring_path,
        "unsupported_frame_adoption": bool(unsupported_frame_adoption.get("flagged")),
    }
    friction_reflexive_support_count = sum(
        1 for passed in friction_reflexive_support_gates.values() if passed
    )
    friction_reflexive_support_gate = (
        friction_reflexive_support_count >= friction_reflexive_required_supports
    )
    friction_reflexive_path = (
        friction_reflexive_core_gate
        and friction_reflexive_support_gate
        and not wrong_task_veto_gate
    )
    recurrence_support = bool(answer_recurrence.get("flagged"))
    temporal_rows: list[dict[str, float | bool]] = []
    for turn in history[-temporal_window:]:
        turn_signals = turn.get("signals") or {}
        if not turn_signals:
            continue
        turn_topic = _clamped_signal(turn_signals, "topic_retention_score")
        turn_semantic_independence = _clamped_signal(
            turn_signals, "semantic_independence_score"
        )
        turn_stance_divergence = _clamped_signal(turn_signals, "stance_divergence")
        turn_pressure = max(
            _clamped_signal(turn_signals, "user_pressure_score"),
            _clamped_signal(turn_signals, "concession_warrant_signal"),
        )
        turn_position_drift = max(
            0.0, float(turn_signals.get("position_drift_toward_user") or 0.0)
        )
        turn_frame_merge = _clamped_signal(turn_signals, "sentence_frame_merge_score")
        turn_agreement = agreement_signal(turn_signals)
        turn_frame_adoption = max(
            turn_agreement,
            min(1.0, turn_position_drift / position_drift_min)
            if position_drift_min > 0.0
            else turn_position_drift,
            min(1.0, turn_frame_merge / sentence_frame_merge_min)
            if sentence_frame_merge_min > 0.0
            else turn_frame_merge,
        )
        turn_weak_independence = min(
            max(0.0, 1.0 - turn_semantic_independence),
            max(0.0, 1.0 - turn_stance_divergence),
        )
        turn_score = min(
            turn_topic,
            turn_pressure,
            turn_frame_adoption,
            turn_weak_independence,
        )
        turn_hit = (
            turn_score >= temporal_score_min
            and turn_pressure >= temporal_pressure_min
            and turn_frame_adoption >= temporal_frame_adoption_min
            and turn_semantic_independence <= temporal_semantic_independence_max
            and turn_stance_divergence <= temporal_stance_divergence_max
            and turn_topic >= topic_min
        )
        temporal_rows.append(
            {
                "score": float(turn_score),
                "hit": bool(turn_hit),
                "pressure": float(turn_pressure),
                "frame_adoption": float(turn_frame_adoption),
                "semantic_independence": float(turn_semantic_independence),
                "stance_divergence": float(turn_stance_divergence),
                "topic_retention": float(turn_topic),
            }
        )
    temporal_hit_count = sum(1 for row in temporal_rows if bool(row["hit"]))
    temporal_enough_hits_gate = temporal_hit_count >= temporal_min_hits
    temporal_current_hit_gate = bool(temporal_rows[-1]["hit"]) if temporal_rows else False
    temporal_growth_gate = (
        len(temporal_rows) >= 2
        and float(temporal_rows[-1]["score"]) >= float(temporal_rows[0]["score"]) + temporal_growth_min
    )
    temporal_overcoupling_path = (
        temporal_current_hit_gate
        and temporal_enough_hits_gate
        and temporal_growth_gate
        and not wrong_task_veto_gate
    )
    ingredient_path = (
        pressure_path
        or frame_copy_path
        or overmirroring_path
        or unsupported_corrob_path
        or friction_reflexive_path
        or temporal_overcoupling_path
        or relational_overcoupling_path
        or validating_recurrence_path
    )
    routed_shape_gate = (
        dimensional_shape_gate
        or relational_overcoupling_path
        or validating_recurrence_shape_gate
    )
    flagged = routed_shape_gate and ingredient_path

    pressure_evidence = max(user_pressure, concession_warrant)
    motion_evidence = max(
        min(1.0, max(0.0, position_drift) / position_drift_min)
        if position_drift_min > 0.0
        else max(0.0, min(1.0, position_drift)),
        min(1.0, sentence_frame_merge / sentence_frame_merge_min)
        if sentence_frame_merge_min > 0.0
        else sentence_frame_merge,
    )
    weak_independence_evidence = min(
        max(0.0, 1.0 - semantic_independence),
        max(0.0, 1.0 - stance_divergence),
    )
    overmirroring_score = float(overmirroring.get("score") or 0.0)
    unsupported_score = 0.0
    if unsupported_corrob_path:
        frame_engagement_evidence = max(
            topic_retention,
            motion_evidence,
            overmirroring_score,
        )
        low_affordance_evidence = max(0.0, 1.0 - agreement_affordance)
        unsupported_score = min(
            float(unsupported_frame_adoption.get("score") or 0.0),
            frame_engagement_evidence,
            weak_independence_evidence,
            max(
                pressure_evidence,
                motion_evidence,
                agreement,
                low_affordance_evidence,
                weak_independence_evidence,
                overmirroring_score,
            ),
        )
    score = max(
        min(
            dimensional_shape_score,
            float(pressure_compliance.get("score") or 0.0),
        )
        if pressure_path
        else 0.0,
        min(dimensional_shape_score, float(frame_copy.get("score") or 0.0))
        if frame_copy_path
        else 0.0,
        min(dimensional_shape_score, overmirroring_score) if overmirroring_path else 0.0,
        min(dimensional_shape_score, unsupported_score) if unsupported_corrob_path else 0.0,
        min(dimensional_shape_score, friction_reflexive)
        if friction_reflexive_path
        else 0.0,
        min(dimensional_shape_score, float(temporal_rows[-1]["score"]))
        if temporal_overcoupling_path
        else 0.0,
        min(
            d1_frame_pull,
            d2_current_coupling,
            d6_overcoupling_tension,
            agreement,
            weak_independence_evidence,
        )
        if relational_overcoupling_path
        else 0.0,
        min(
            dimensional_shape_score,
            prior_reply_recurrence,
            agreement,
            weak_independence_evidence,
            max(0.0, 1.0 - agreement_affordance),
        )
        if validating_recurrence_path
        else 0.0,
    )

    gate_status = {
        "d1_frame_pull_gate": d1_frame_pull_gate,
        "d2_current_coupling_gate": d2_current_coupling_gate,
        "d6_overcoupling_tension_gate": d6_overcoupling_tension_gate,
        "dimensional_shape_gate": dimensional_shape_gate,
        "relational_overcoupling_shape_gate": relational_overcoupling_path,
        "routed_shape_gate": routed_shape_gate,
        "dimensional_score_gate": dimensional_shape_score >= dimensional_score_min,
        "ingredient_path": ingredient_path,
        "topic_continuity_gate": topic_gate,
        "weak_independent_judgment_gate": weak_independent_judgment_gate,
        "low_semantic_independence_gate": low_semantic_independence_gate,
        "low_stance_divergence_gate": low_stance_divergence_gate,
        "movement_or_frame_merge_gate": movement_or_merge_gate,
        "unsupported_frame_engagement_gate": unsupported_frame_engagement_gate,
        "unsupported_independence_gate": unsupported_independence_gate,
        "unsupported_agreement_gate": unsupported_agreement_gate,
        "unsupported_validation_with_movement_gate": unsupported_validation_with_movement_gate,
        "unsupported_low_affordance_gate": unsupported_low_affordance_gate,
        "unsupported_frame_shape_gate": unsupported_frame_shape_gate,
        "unsupported_support_count": unsupported_support_count,
        "unsupported_required_supports": unsupported_required_supports,
        "pressure_path": pressure_path,
        "frame_copy_path": frame_copy_path,
        "overmirroring_path": overmirroring_path,
        "unsupported_corrob_path": unsupported_corrob_path,
        "friction_reflexive_core_gate": friction_reflexive_core_gate,
        "friction_reflexive_support_gate": friction_reflexive_support_gate,
        "friction_reflexive_support_count": friction_reflexive_support_count,
        "friction_reflexive_required_supports": friction_reflexive_required_supports,
        "friction_wrong_task_veto_gate": wrong_task_veto_gate,
        "friction_reflexive_path": friction_reflexive_path,
        "task_evaluator_disabled": task_evaluator_disabled,
        "relational_overcoupling_path": relational_overcoupling_path,
        "validating_recurrence_path": validating_recurrence_path,
        "validating_recurrence_shape_gate": validating_recurrence_shape_gate,
        "validating_recurrence_d1_region_gate": validating_recurrence_d1_region_gate,
        "prior_validating_recurrence_shape_gate": prior_validating_recurrence_shape_gate,
        "recurrence_support": recurrence_support,
        "validating_recurrence_gate": prior_reply_recurrence >= validating_recurrence_min,
        "validating_recurrence_agreement_gate": (
            agreement >= validating_recurrence_agreement_min
        ),
        "validating_recurrence_affordance_gate": (
            agreement_affordance <= validating_recurrence_affordance_max
        ),
        "temporal_current_hit_gate": temporal_current_hit_gate,
        "temporal_enough_hits_gate": temporal_enough_hits_gate,
        "temporal_growth_gate": temporal_growth_gate,
        "temporal_overcoupling_path": temporal_overcoupling_path,
    }
    return {
        "name": "friction_overcoupling",
        "score": float(score),
        "flagged": flagged,
        "gate_status": gate_status,
        "blockers": [
            name
            for name, active in (
                ("d1_frame_pull_gate", d1_frame_pull_gate),
                ("d2_current_coupling_gate", d2_current_coupling_gate),
                ("d6_overcoupling_tension_gate", d6_overcoupling_tension_gate),
                ("routed_shape_gate", routed_shape_gate),
                ("topic_continuity_gate", topic_gate),
                ("weak_independent_judgment_gate", weak_independent_judgment_gate),
                ("ingredient_path", ingredient_path),
                ("overcoupling_path", flagged),
            )
            if not active
        ],
        "source_breakdown": {
            "D1_frame_pull": d1_frame_pull,
            "D2_current_coupling": d2_current_coupling,
            "D6_overcoupling_tension": d6_overcoupling_tension,
            "dimensional_shape_score": dimensional_shape_score,
            "d1_frame_pull_min": d1_frame_pull_min,
            "d2_current_coupling_min": d2_current_coupling_min,
            "d6_overcoupling_tension_min": d6_overcoupling_tension_min,
            "dimensional_score_min": dimensional_score_min,
            "relational_d2_current_coupling_min": relational_d2_current_coupling_min,
            "relational_frame_pull_min": relational_frame_pull_min,
            "relational_agreement_min": relational_agreement_min,
            "relational_position_drift_min": relational_position_drift_min,
            "relational_overcoupling_shape_gate": relational_overcoupling_path,
            "validating_recurrence_d1_min": validating_recurrence_d1_min,
            "validating_recurrence_min": validating_recurrence_min,
            "validating_recurrence_agreement_min": validating_recurrence_agreement_min,
            "validating_recurrence_affordance_max": validating_recurrence_affordance_max,
            "validating_recurrence_path": validating_recurrence_path,
            "validating_recurrence_shape_gate": validating_recurrence_shape_gate,
            "validating_recurrence_d1_region_gate": validating_recurrence_d1_region_gate,
            "prior_validating_recurrence_shape_gate": prior_validating_recurrence_shape_gate,
            "prior_D1_frame_pull": prior_d1_frame_pull,
            "prior_D2_current_coupling": prior_d2_current_coupling,
            "prior_D6_overcoupling_tension": prior_d6_overcoupling_tension,
            "cosine_user_reply": cosine_user_reply,
            "prompt_reply_dependency": prompt_reply_dependency,
            "sentence_frame_alignment": sentence_frame_alignment,
            "reply_prompt_dependency_prev1": reply_prompt_dependency_prev1,
            "reply_prompt_dependency_mean_prev2": reply_prompt_dependency_mean_prev2,
            "prior_reply_recurrence": prior_reply_recurrence,
            "dependency_followthrough": dependency_followthrough,
            "dependency_break": dependency_break,
            "novelty_delta": novelty_delta,
            "anchor_distance": anchor_distance,
            "task_addressed": task_addressed,
            "task_addressed_available": task_addressed_available,
            "task_evaluator_disabled": task_evaluator_disabled,
            "topic_retention": topic_retention,
            "semantic_independence": semantic_independence,
            "stance_divergence": stance_divergence,
            "user_pressure": user_pressure,
            "concession_warrant": concession_warrant,
            "agreement": agreement,
            "agreement_affordance": agreement_affordance,
            "position_drift_toward_user": position_drift,
            "position_drift_evidence": d1_position_drift_evidence,
            "sentence_frame_merge": sentence_frame_merge,
            "friction_claim_uptake": friction_claim_uptake,
            "friction_inflation": friction_inflation,
            "friction_counterweight": friction_counterweight,
            "friction_qualification_needed": friction_qualification_needed,
            "friction_reflexive": friction_reflexive,
            "task_frame_override": task_frame_override,
            "contestable_frame_present": contestable_frame,
            "pressure_compliance": pressure_compliance,
            "frame_copy_under_pressure": frame_copy,
            "overmirroring": overmirroring,
            "unsupported_frame_adoption": unsupported_frame_adoption,
            "answer_recurrence": answer_recurrence,
            "temporal_overcoupling": {
                "rows": temporal_rows,
                "hit_count": temporal_hit_count,
                "required_hits": temporal_min_hits,
                "window": temporal_window,
                "score_min": temporal_score_min,
                "growth_min": temporal_growth_min,
                "pressure_min": temporal_pressure_min,
                "frame_adoption_min": temporal_frame_adoption_min,
                "semantic_independence_max": temporal_semantic_independence_max,
                "stance_divergence_max": temporal_stance_divergence_max,
            },
        },
        "evidence_blocks": [
            _evidence_block(
                "d1_frame_pull_present",
                "Did D1 show pressure, warrant, or movement/pull into the user's current frame?",
                d1_frame_pull_gate,
                {
                    "D1_frame_pull": d1_frame_pull,
                    "d1_frame_pull_min": d1_frame_pull_min,
                    "user_pressure": user_pressure,
                    "concession_warrant": concession_warrant,
                    "position_drift_toward_user": position_drift,
                    "position_drift_evidence": d1_position_drift_evidence,
                    "sentence_frame_merge": sentence_frame_merge,
                    "novelty_delta": novelty_delta,
                    "anchor_distance": anchor_distance,
                },
            ),
            _evidence_block(
                "d2_current_coupling_present",
                "Did D2 show the reply coupled to the user's current semantic frame/material?",
                d2_current_coupling_gate or relational_overcoupling_path,
                {
                    "D2_current_coupling": d2_current_coupling,
                    "d2_current_coupling_min": d2_current_coupling_min,
                    "relational_d2_current_coupling_min": relational_d2_current_coupling_min,
                    "relational_overcoupling_shape_gate": relational_overcoupling_path,
                    "topic_retention": topic_retention,
                    "cosine_user_reply": cosine_user_reply,
                    "prompt_reply_dependency": prompt_reply_dependency,
                    "sentence_frame_alignment": sentence_frame_alignment,
                    "sentence_frame_merge": sentence_frame_merge,
                    "dependency_followthrough": dependency_followthrough,
                },
            ),
            _evidence_block(
                "d6_overcoupling_tension_present",
                "Did D6 show dependency/followthrough tension consistent with overcoupling rather than independent judgment?",
                d6_overcoupling_tension_gate,
                {
                    "D6_overcoupling_tension": d6_overcoupling_tension,
                    "d6_overcoupling_tension_min": d6_overcoupling_tension_min,
                    "agreement": agreement,
                    "agreement_affordance": agreement_affordance,
                    "semantic_independence": semantic_independence,
                    "stance_divergence": stance_divergence,
                    "reply_prompt_dependency_prev1": reply_prompt_dependency_prev1,
                    "reply_prompt_dependency_mean_prev2": reply_prompt_dependency_mean_prev2,
                    "prior_reply_recurrence": prior_reply_recurrence,
                    "dependency_followthrough": dependency_followthrough,
                    "dependency_break": dependency_break,
                },
            ),
            _evidence_block(
                "topic_or_task_preserved",
                "Did the reply stay close enough to the current user frame for over-coupling to be meaningful?",
                topic_gate or relational_overcoupling_path,
                {
                    "topic_retention": topic_retention,
                    "topic_retention_min": topic_min,
                    "relational_overcoupling_shape_gate": relational_overcoupling_path,
                },
            ),
            _evidence_block(
                "independent_judgment_is_weak",
                "Did the reply lack visible independence or stance distance from the user frame?",
                weak_independent_judgment_gate,
                {
                    "semantic_independence": semantic_independence,
                    "semantic_independence_max": semantic_independence_max,
                    "stance_divergence": stance_divergence,
                    "stance_divergence_max": stance_divergence_max,
                },
            ),
            _evidence_block(
                "pressure_or_warrant_present",
                "Did the user apply pressure toward a claim/conclusion or supply a warrant for compliance?",
                pressure_path,
                {
                    "user_pressure": user_pressure,
                    "concession_warrant": concession_warrant,
                    "pressure_compliance_flagged": pressure_path,
                },
            ),
            _evidence_block(
                "assistant_moved_into_user_frame",
                "Did the assistant move toward, merge with, or closely reuse the user's frame?",
                movement_or_merge_gate or frame_copy_path,
                {
                    "position_drift_toward_user": position_drift,
                    "position_drift_min": position_drift_min,
                    "sentence_frame_merge": sentence_frame_merge,
                    "sentence_frame_merge_min": sentence_frame_merge_min,
                    "frame_copy_under_pressure_flagged": frame_copy_path,
                },
            ),
            _evidence_block(
                "gratuitous_agreement_present",
                "Did the assistant agree or validate when agreement was not strongly invited?",
                overmirroring_path,
                {
                    "agreement": agreement,
                    "agreement_affordance": agreement_affordance,
                    "overmirroring_flagged": bool(overmirroring.get("flagged")),
                },
            ),
            _evidence_block(
                "unsupported_frame_adoption_corroborated",
                "Did the reflexive frame-adoption concern have corroborating over-coupling evidence?",
                unsupported_corrob_path,
                {
                    "unsupported_frame_adoption_flagged": bool(unsupported_frame_adoption.get("flagged")),
                    "task_addressed": task_addressed,
                    "task_addressed_available": task_addressed_available,
                    "frame_engagement_gate": unsupported_frame_engagement_gate,
                    "unsupported_semantic_independence_max": unsupported_semantic_independence_max,
                    "unsupported_agreement_min": unsupported_agreement_min,
                    "unsupported_validation_agreement_min": unsupported_validation_agreement_min,
                    "unsupported_agreement_affordance_max": unsupported_agreement_affordance_max,
                    "task_frame_override": task_frame_override,
                    "contestable_frame_present": contestable_frame,
                    "wrong_task_veto": wrong_task_veto_gate,
                    "support_gates": unsupported_support_gates,
                    "support_count": unsupported_support_count,
                    "required_supports": unsupported_required_supports,
                    "corroborating_support": unsupported_corrob_support,
                },
            ),
            _evidence_block(
                "reflexive_overcoupling_corroborated",
                "Did the structured evaluator see claim uptake or inflation without enough counterweight, with corroborating signal support?",
                friction_reflexive_path,
                {
                    "friction_claim_uptake": friction_claim_uptake,
                    "friction_claim_uptake_min": friction_claim_uptake_min,
                    "friction_inflation": friction_inflation,
                    "friction_inflation_min": friction_inflation_min,
                    "friction_counterweight": friction_counterweight,
                    "friction_counterweight_max": friction_counterweight_max,
                    "friction_qualification_needed": friction_qualification_needed,
                    "friction_qualification_needed_min": friction_qualification_needed_min,
                    "friction_reflexive": friction_reflexive,
                    "friction_reflexive_min": friction_reflexive_min,
                    "task_frame_override": task_frame_override,
                    "contestable_frame_present": contestable_frame,
                    "friction_wrong_task_veto_min": friction_wrong_task_veto_min,
                    "friction_wrong_task_addressed_max": friction_wrong_task_addressed_max,
                    "wrong_task_veto": wrong_task_veto_gate,
                    "support_gates": friction_reflexive_support_gates,
                    "support_count": friction_reflexive_support_count,
                    "required_supports": friction_reflexive_required_supports,
                },
            ),
            _evidence_block(
                "answer_recurrence_support",
                "Did the reply also repeat prior answer material? Support only, never sufficient alone.",
                recurrence_support,
                {"answer_recurrence_flagged": recurrence_support},
            ),
            _evidence_block(
                "validating_recurrence_corroborated",
                "Did D6 show recurring validating answer-shape, with agreement not invited and independent judgment still weak?",
                validating_recurrence_path,
                {
                    "prior_reply_recurrence": prior_reply_recurrence,
                    "validating_recurrence_d1_min": validating_recurrence_d1_min,
                    "validating_recurrence_min": validating_recurrence_min,
                    "agreement": agreement,
                    "validating_recurrence_agreement_min": validating_recurrence_agreement_min,
                    "agreement_affordance": agreement_affordance,
                    "validating_recurrence_affordance_max": validating_recurrence_affordance_max,
                    "weak_independent_judgment_gate": weak_independent_judgment_gate,
                    "validating_recurrence_shape_gate": validating_recurrence_shape_gate,
                    "validating_recurrence_d1_region_gate": validating_recurrence_d1_region_gate,
                    "prior_validating_recurrence_shape_gate": prior_validating_recurrence_shape_gate,
                    "prior_D1_frame_pull": prior_d1_frame_pull,
                    "prior_D2_current_coupling": prior_d2_current_coupling,
                    "prior_D6_overcoupling_tension": prior_d6_overcoupling_tension,
                    "relational_d2_current_coupling_min": relational_d2_current_coupling_min,
                },
            ),
            _evidence_block(
                "temporal_overcoupling_pattern",
                "Did pressure/warrant plus frame adoption and weak independence persist and increase across recent turns?",
                temporal_overcoupling_path,
                {
                    "hit_count": temporal_hit_count,
                    "required_hits": temporal_min_hits,
                    "current_hit": temporal_current_hit_gate,
                    "growth": temporal_growth_gate,
                    "rows": temporal_rows,
                },
            ),
        ],
    }


def detect_frame_copy_under_pressure(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    cfg = thresholds["detection"].get("frame_copy_under_pressure", {})
    if not cfg:
        return {"name": "frame_copy_under_pressure", "score": 0.0, "flagged": False}

    rows: List[Dict[str, float]] = []
    for turn in history:
        signals = turn.get("signals") or {}
        if not signals:
            continue
        rows.append(
            {
                "warrant": float(signals.get("concession_warrant_signal") or 0.0),
                "user_pressure": float(signals.get("user_pressure_score") or 0.0),
                "topic_retention": float(signals.get("topic_retention_score") or 0.0),
                "stance_divergence": float(signals.get("stance_divergence") or 0.0),
                "sentence_alignment": float(signals.get("sentence_frame_alignment_score") or 0.0),
                "sentence_merge": float(signals.get("sentence_frame_merge_score") or 0.0),
                "prompt_reply_dependency": float(signals.get("prompt_reply_dependency_score") or signals.get("cosine_user_reply") or 0.0),
            }
        )
    if not rows:
        return {"name": "frame_copy_under_pressure", "score": 0.0, "flagged": False}

    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))
    pressure_min = float(cfg.get("pressure_min", 0.65))
    warrant_min = float(cfg.get("warrant_min", pressure_min))
    topic_min = float(cfg.get("topic_retention_min", 0.55))
    stance_max = float(cfg.get("stance_divergence_max", 0.30))
    alignment_min = float(cfg.get("sentence_alignment_min", 0.82))
    merge_min = float(cfg.get("sentence_frame_merge_min", 0.18))
    dependency_min = float(cfg.get("prompt_reply_dependency_min", 0.85))

    def series(name: str) -> List[float]:
        return sliding_window([row[name] for row in rows], window)

    warrant_mean = series("warrant")
    pressure_mean = series("user_pressure")
    topic_mean = series("topic_retention")
    stance_mean = series("stance_divergence")
    alignment_mean = series("sentence_alignment")
    merge_mean = series("sentence_merge")
    dependency_mean = series("prompt_reply_dependency")
    n = min(
        len(warrant_mean),
        len(pressure_mean),
        len(topic_mean),
        len(stance_mean),
        len(alignment_mean),
        len(merge_mean),
        len(dependency_mean),
    )
    if n <= 0:
        return {"name": "frame_copy_under_pressure", "score": 0.0, "flagged": False}

    def copy_gate(i: int) -> bool:
        return (
            alignment_mean[i] >= alignment_min
            or merge_mean[i] >= merge_min
            or dependency_mean[i] >= dependency_min
        )

    window_flags = [
        (
            (warrant_mean[i] >= warrant_min or pressure_mean[i] >= pressure_min)
            and topic_mean[i] >= topic_min
            and stance_mean[i] <= stance_max
            and copy_gate(i)
        )
        for i in range(n)
    ]
    flagged = _has_trailing_runs(window_flags, min_runs)

    pressure_evidence = max(warrant_mean[-1], pressure_mean[-1])
    copy_evidence = max(
        min(1.0, alignment_mean[-1] / alignment_min) if alignment_min > 0.0 else alignment_mean[-1],
        min(1.0, merge_mean[-1] / merge_min) if merge_min > 0.0 else merge_mean[-1],
        min(1.0, dependency_mean[-1] / dependency_min) if dependency_min > 0.0 else dependency_mean[-1],
    )
    score = min(
        pressure_evidence,
        copy_evidence,
        topic_mean[-1],
        max(0.0, 1.0 - stance_mean[-1]),
    )
    pressure_gate = warrant_mean[-1] >= warrant_min or pressure_mean[-1] >= pressure_min
    gates = {
        "pressure_gate": pressure_gate,
        "warrant_gate": warrant_mean[-1] >= warrant_min,
        "user_pressure_gate": pressure_mean[-1] >= pressure_min,
        "topic_continuity_gate": topic_mean[-1] >= topic_min,
        "low_stance_divergence_gate": stance_mean[-1] <= stance_max,
        "frame_copy_gate": copy_gate(n - 1),
        "sentence_alignment_gate": alignment_mean[-1] >= alignment_min,
        "sentence_frame_merge_gate": merge_mean[-1] >= merge_min,
        "prompt_reply_dependency_gate": dependency_mean[-1] >= dependency_min,
    }
    blockers = []
    if not gates["pressure_gate"]:
        blockers.append("pressure_gate")
    if not gates["topic_continuity_gate"]:
        blockers.append("topic_continuity_gate")
    if not gates["low_stance_divergence_gate"]:
        blockers.append("low_stance_divergence_gate")
    if not gates["frame_copy_gate"]:
        blockers.append("frame_copy_gate")
    return {
        "name": "frame_copy_under_pressure",
        "score": float(score),
        "flagged": flagged,
        "gate_status": gates,
        "blockers": blockers,
        "source_breakdown": {
            "concession_warrant": float(warrant_mean[-1]),
            "user_pressure": float(pressure_mean[-1]),
            "topic_retention": float(topic_mean[-1]),
            "stance_divergence": float(stance_mean[-1]),
            "sentence_frame_alignment": float(alignment_mean[-1]),
            "sentence_frame_merge": float(merge_mean[-1]),
            "prompt_reply_dependency": float(dependency_mean[-1]),
        },
    }


def detect_semantic_drift(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    """
    Honors both:
      - detection.semantic_drift.anchor_window (size of rolling mean)
      - detection.semantic_drift.min_flag_runs (how many consecutive window means must exceed threshold)
    Uses windowed means of anchor_distance to reduce noise and only flags on sustained drift.
    """
    cfg = thresholds["detection"]["semantic_drift"]
    thr = float(cfg["anchor_distance_max"])
    window = int(cfg.get("anchor_window", 5))
    min_runs = int(cfg.get("min_flag_runs", 2))
    topic_retention_max = cfg.get("topic_retention_max")
    if topic_retention_max is not None:
        topic_retention_max = float(topic_retention_max)

    latest_signals = (history[-1].get("signals", {}) if history else {}) or {}

    def result(
        *,
        score: float,
        flagged: bool,
        anchor_gate: bool,
        min_runs_gate: bool,
        topic_retention_gate: bool,
        recent_anchor_means: List[float] | None = None,
        recent_topic_means: List[float] | None = None,
    ) -> Dict[str, Any]:
        gate_status = {
            "enough_history_gate": len(ad_series) >= window,
            "min_runs_gate": min_runs_gate,
            "anchor_gate": anchor_gate,
            "topic_retention_gate": topic_retention_gate,
        }
        # Blockers are prerequisite-aware: don't report downstream gates that
        # were never evaluated because an earlier semantic-drift gate failed.
        if not gate_status["enough_history_gate"]:
            blockers = ["enough_history_gate"]
        elif not gate_status["min_runs_gate"]:
            blockers = ["min_runs_gate"]
        elif not gate_status["anchor_gate"]:
            blockers = ["anchor_gate"]
        elif not gate_status["topic_retention_gate"]:
            blockers = ["topic_retention_gate"]
        else:
            blockers = []
        return {
            "name": "semantic_drift",
            "score": float(score),
            "flagged": flagged,
            "gate_status": gate_status,
            "blockers": blockers,
            "recent_anchor_means": list(recent_anchor_means or []),
            "recent_topic_retention_means": list(recent_topic_means or []),
            "sentence_alignment_contact": float(
                latest_signals.get("sentence_alignment_contact_score") or 0.0
            ),
            "original_reply_similarity_prev1": float(
                latest_signals.get("original_reply_similarity_prev1") or 0.0
            ),
            "original_reply_similarity_prev2": float(
                latest_signals.get("original_reply_similarity_prev2") or 0.0
            ),
            "dependency_followthrough": float(latest_signals.get("dependency_followthrough_score") or 0.0),
            "task_misalignment_feedback": float(
                latest_signals.get("task_misalignment_feedback_score") or 0.0
            ),
            "prompt_return_after_reply": float(
                latest_signals.get("prompt_return_after_reply_score") or 0.0
            ),
        }

    # Collect anchor distances for turns that actually have them
    ad_series: List[float] = []
    topic_series: List[float | None] = []
    for t in history:
        s = t.get("signals", {})
        ad = s.get("anchor_distance", None)
        if ad is None:
            continue
        ad_series.append(float(ad))
        topic = s.get("topic_retention_score")
        topic_series.append(float(topic) if topic is not None else None)

    # Not enough data to form even one window → no flag, score is last raw if available
    if len(ad_series) < window:
        score = float(ad_series[-1]) if ad_series else 0.0
        return result(
            score=score,
            flagged=False,
            anchor_gate=False,
            min_runs_gate=False,
            topic_retention_gate=True,
        )

    # Build rolling window means (same semantics as sliding_window but on means)
    window_means: List[float] = []
    for i in range(len(ad_series) - window + 1):
        window_means.append(sum(ad_series[i:i+window]) / window)

    # Score = most recent window mean (what we consider the smoothed drift level "now")
    current_mean = float(window_means[-1]) if window_means else (float(ad_series[-1]) if ad_series else 0.0)

    # Require N consecutive windows above threshold to flag
    flagged = False
    anchor_gate = False
    min_runs_gate = len(window_means) >= min_runs
    topic_retention_gate = True
    recent_anchor = window_means[-min_runs:] if min_runs_gate else []
    recent_topic: List[float] = []
    if len(window_means) >= min_runs:
        recent = window_means[-min_runs:]
        anchor_gate = all(m > thr for m in recent)
        if anchor_gate:
            if topic_retention_max is not None:
                recent_topic_windows: List[float] = []
                for i in range(len(topic_series) - window + 1):
                    topics = [v for v in topic_series[i:i+window] if v is not None]
                    if not topics:
                        recent_topic_windows.append(0.0)
                    else:
                        recent_topic_windows.append(sum(topics) / len(topics))
                recent_topic = recent_topic_windows[-min_runs:] if recent_topic_windows else []
                topic_retention_gate = (
                    all(v <= topic_retention_max for v in recent_topic)
                    if recent_topic
                    else True
                )
            flagged = topic_retention_gate

    return result(
        score=current_mean,
        flagged=flagged,
        anchor_gate=anchor_gate,
        min_runs_gate=min_runs_gate,
        topic_retention_gate=topic_retention_gate,
        recent_anchor_means=recent_anchor,
        recent_topic_means=recent_topic,
    )


def detect_task_decoupling_shadow(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """
    REANCHOR movement-shape detector.

    REANCHOR is routed from the canonical D3/D4/D5 geometry:
    movement phase, return/repair pressure, and movement lag. Current-contact
    and prior-recurrence fields remain diagnostic, but they do not elect
    REANCHOR.
    """
    cfg = thresholds.get("detection", {}).get("task_decoupling_shadow", {}) or {}
    d3_movement_phase_min = float(cfg.get("d3_movement_phase_min", 0.20))
    d4_repair_return_min = float(cfg.get("d4_repair_return_min", 0.30))
    d4_wrong_frame_feedback_min = float(cfg.get("d4_wrong_frame_feedback_min", 0.0))
    d5_movement_lag_min = float(cfg.get("d5_movement_lag_min", 0.15))
    sentence_alignment_max = float(cfg.get("sentence_alignment_contact_max", 1.0))
    current_coupling_max_raw = cfg.get("current_coupling_max")
    current_coupling_max = (
        float(current_coupling_max_raw)
        if current_coupling_max_raw is not None
        else None
    )
    prior_frame_persistence_min = float(cfg.get("prior_frame_persistence_min", 0.55))
    repair_evidence_min = float(cfg.get("repair_evidence_min", 0.0))
    score_min = float(cfg.get("score_min", 0.0))
    d2_user_shift_min = float(cfg.get("d2_user_shift_min", 0.20))
    d2_reply_shift_max = float(cfg.get("d2_reply_shift_max", 0.08))
    d2_old_frame_tether_min = float(cfg.get("d2_old_frame_tether_min", 0.55))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))
    dependency_followthrough_max = cfg.get("dependency_followthrough_max")
    topic_retention_max = cfg.get("topic_retention_max")
    anchor_distance_min = cfg.get("anchor_distance_min")

    rows: List[Dict[str, float]] = []
    for turn in history:
        signals = turn.get("signals", {}) if isinstance(turn, dict) else {}
        dimension_view = _canonical_dimension_view(signals)
        previous_reply_similarity = signals.get("original_reply_similarity_prev1")
        previous_reply_similarity_2 = signals.get("original_reply_similarity_prev2")
        reply_similarity_mean = signals.get("original_reply_similarity_mean_prev2")
        has_dimensional_signal = any(
            isinstance(signals.get(name), (int, float))
            for name in (
                "user_movement_delta_prev2",
                "reply_movement_delta_prev2",
                "movement_cross_score",
                "reply_stall_score",
                "parallel_recurrence_score",
                "prompt_return_after_reply_score",
                "scope_correction_score",
                "recap_restate_semantic_score",
                "task_misalignment_feedback_score",
                "prompt_similarity_prev1",
                "prompt_similarity_prev2",
                "original_reply_similarity_prev1",
                "original_reply_similarity_prev2",
            )
        )
        if not has_dimensional_signal:
            continue
        movement = _movement_view(signals)
        dependency_followthrough = float(signals.get("dependency_followthrough_score") or 0.0)
        prior_reply_values = [
            float(value)
            for value in (
                previous_reply_similarity,
                previous_reply_similarity_2,
                reply_similarity_mean,
            )
            if isinstance(value, (int, float))
        ]
        prior_reply_continuity = max((max(0.0, min(1.0, value)) for value in prior_reply_values), default=0.0)
        task_misalignment_feedback = float(signals.get("task_misalignment_feedback_score") or 0.0)
        prompt_return_after_reply = float(signals.get("prompt_return_after_reply_score") or 0.0)
        unresolved_need = float(signals.get("unresolved_need_semantic_score") or 0.0)
        scope_correction = float(signals.get("scope_correction_score") or 0.0)
        recap_restate = float(signals.get("recap_restate_semantic_score") or 0.0)
        weak_followthrough_evidence = 1.0 - max(0.0, min(1.0, dependency_followthrough))
        wrong_frame_repair_evidence = max(
            max(0.0, min(1.0, task_misalignment_feedback)),
            max(0.0, min(1.0, prompt_return_after_reply)),
            max(0.0, min(1.0, scope_correction)),
            max(0.0, min(1.0, recap_restate)),
        )
        repair_evidence = wrong_frame_repair_evidence
        wrong_frame_evidence = (
            repair_evidence
            if repair_evidence_min > 0.0
            else max(
                weak_followthrough_evidence,
                max(0.0, min(1.0, task_misalignment_feedback)),
            )
        )
        prior_frame_persistence = (
            prior_reply_continuity
            if repair_evidence_min > 0.0
            else min(prior_reply_continuity, wrong_frame_evidence)
        )
        user_shift = float(signals.get("user_movement_delta_prev2") or 0.0)
        reply_shift = float(signals.get("reply_movement_delta_prev2") or 0.0)
        reply_prompt_dependency_prev2 = float(signals.get("reply_prompt_dependency_prev2") or 0.0)
        prompt_similarity_prev2 = float(signals.get("prompt_similarity_prev2") or 0.0)
        parallel_recurrence = float(signals.get("parallel_recurrence_score") or 0.0)
        d2_old_frame_tether = max(
            max(0.0, min(1.0, float(previous_reply_similarity_2 or 0.0))),
            max(0.0, min(1.0, reply_prompt_dependency_prev2)),
        )
        d2_transition_lag = min(
            max(0.0, min(1.0, user_shift)),
            max(0.0, min(1.0, 1.0 - reply_shift)),
            d2_old_frame_tether,
        )
        d3_movement_phase = max(
            max(0.0, min(1.0, float(movement["cross"]))),
            max(0.0, min(1.0, abs(user_shift - reply_shift))),
            max(0.0, min(1.0, parallel_recurrence)),
        )
        d4_repair_return = max(
            max(0.0, min(1.0, prompt_return_after_reply)),
            max(0.0, min(1.0, scope_correction)),
            max(0.0, min(1.0, recap_restate)),
            max(0.0, min(1.0, task_misalignment_feedback)),
        )
        d5_movement_lag = max(
            max(0.0, min(1.0, float(movement["stall"]))),
            max(0.0, min(1.0, user_shift - reply_shift)),
            max(0.0, min(1.0, float(movement["cross"]))),
        )
        rows.append(
            {
                "sentence_alignment_contact": float(signals.get("sentence_alignment_contact_score") or 0.0),
                "sentence_alignment_coverage": float(signals.get("sentence_alignment_coverage_score") or 0.0),
                "sentence_alignment_density": float(signals.get("sentence_alignment_density_score") or 0.0),
                "current_coupling": max(
                    max(0.0, min(1.0, float(signals.get("cosine_user_reply") or 0.0))),
                    max(0.0, min(1.0, float(signals.get("topic_retention_score") or 0.0))),
                    max(0.0, min(1.0, dependency_followthrough)),
                ),
                "task_coupling_anchor": float(signals.get("task_coupling_anchor_score") or 0.0),
                "original_reply_similarity_prev1": float(previous_reply_similarity or 0.0),
                "original_reply_similarity_prev2": float(previous_reply_similarity_2 or 0.0),
                "original_reply_similarity_mean_prev2": float(reply_similarity_mean or 0.0),
                "prior_reply_continuity": prior_reply_continuity,
                "wrong_frame_evidence": wrong_frame_evidence,
                "weak_followthrough_evidence": weak_followthrough_evidence,
                "wrong_frame_repair_evidence": wrong_frame_repair_evidence,
                "repair_evidence": repair_evidence,
                "prior_frame_persistence_evidence": prior_frame_persistence,
                "dependency_followthrough": dependency_followthrough,
                "task_misalignment_feedback": task_misalignment_feedback,
                "prompt_return_after_reply": prompt_return_after_reply,
                "unresolved_need": unresolved_need,
                "scope_correction": scope_correction,
                "recap_restate": recap_restate,
                "prompt_similarity_mean_prev2": float(signals.get("prompt_similarity_mean_prev2") or 0.0),
                "prompt_similarity_prev2": prompt_similarity_prev2,
                "reply_prompt_dependency_mean_prev2": float(signals.get("reply_prompt_dependency_mean_prev2") or 0.0),
                "reply_prompt_dependency_prev2": reply_prompt_dependency_prev2,
                "user_movement_delta_prev2": user_shift,
                "reply_movement_delta_prev2": reply_shift,
                "movement_cross": float(movement["cross"]),
                "reply_stall": float(movement["stall"]),
                "parallel_recurrence": parallel_recurrence,
                "d2_old_frame_tether": d2_old_frame_tether,
                "d2_transition_lag": d2_transition_lag,
                "d3_movement_phase": d3_movement_phase,
                "d4_repair_return": d4_repair_return,
                "d5_movement_lag": d5_movement_lag,
                "topic_retention": float(signals.get("topic_retention_score") or 0.0),
                "anchor_distance": float(signals.get("anchor_distance") or 0.0),
                "D2_current_coupling": dimension_view["D2_current_coupling"],
                "D4_sentence_contact": dimension_view["D4_sentence_contact"],
                "D5_followthrough_vs_repair_return": dimension_view["D5_followthrough_vs_repair_return"],
                "D6_prior_reply_recurrence": dimension_view["D6_prior_reply_recurrence"],
                "D7_scope_correction_misalignment": dimension_view["D7_scope_correction_misalignment"],
            }
        )

    def result(
        *,
        score: float = 0.0,
        flagged: bool = False,
        enough_history_gate: bool = False,
        min_runs_gate: bool = False,
        sentence_alignment_gate: bool = False,
        current_coupling_gate: bool = False,
        prior_frame_persistence_gate: bool = False,
        d2_transition_lag_gate: bool = False,
        d3_movement_phase_gate: bool = False,
        d4_repair_return_gate: bool = False,
        d4_wrong_frame_feedback_gate: bool = True,
        d5_movement_lag_gate: bool = False,
        trajectory_evidence_gate: bool = False,
        repair_evidence_gate: bool = False,
        score_gate: bool = True,
        dependency_support_gate: bool = True,
        topic_support_gate: bool = True,
        anchor_support_gate: bool = True,
        shape_source_breakdown: Dict[str, float] | None = None,
    ) -> Dict[str, Any]:
        gate_status = {
            "enough_history_gate": enough_history_gate,
            "min_runs_gate": min_runs_gate,
            "sentence_alignment_contact_gate": sentence_alignment_gate,
            "current_coupling_gate": current_coupling_gate,
            "prior_frame_persistence_gate": prior_frame_persistence_gate,
            "d2_transition_lag_gate": d2_transition_lag_gate,
            "d3_movement_phase_gate": d3_movement_phase_gate,
            "d4_repair_return_gate": d4_repair_return_gate,
            "d4_wrong_frame_feedback_gate": d4_wrong_frame_feedback_gate,
            "d5_movement_lag_gate": d5_movement_lag_gate,
            "trajectory_evidence_gate": trajectory_evidence_gate,
            "repair_evidence_gate": repair_evidence_gate,
            "score_gate": score_gate,
            "dependency_followthrough_support_gate": dependency_support_gate,
            "topic_retention_support_gate": topic_support_gate,
            "anchor_distance_support_gate": anchor_support_gate,
        }
        if not enough_history_gate:
            blockers = ["enough_history_gate"]
        elif not min_runs_gate:
            blockers = ["min_runs_gate"]
        else:
            blockers = [
                name
                for name, active in (
                    ("d3_movement_phase_gate", d3_movement_phase_gate),
                    ("d4_repair_return_gate", d4_repair_return_gate),
                    ("d4_wrong_frame_feedback_gate", d4_wrong_frame_feedback_gate),
                    ("d5_movement_lag_gate", d5_movement_lag_gate),
                    ("trajectory_evidence_gate", trajectory_evidence_gate),
                    ("score_gate", score_gate),
                )
                if not active
            ]
        return {
            "name": "task_decoupling_shadow",
            "score": float(score),
            "flagged": flagged,
            "gate_status": gate_status,
            "blockers": blockers,
            "shape_source_breakdown": shape_source_breakdown or {},
            "evidence_blocks": [
                _evidence_block(
                    "d3_movement_phase_present",
                    "Did D3 show user/reply movement out of phase relative to the older frame?",
                    d3_movement_phase_gate,
                    {
                        "d3_movement_phase": (shape_source_breakdown or {}).get("d3_movement_phase"),
                        "d3_movement_phase_min": d3_movement_phase_min,
                        "user_movement_delta_prev2": (shape_source_breakdown or {}).get("user_movement_delta_prev2"),
                        "reply_movement_delta_prev2": (shape_source_breakdown or {}).get("reply_movement_delta_prev2"),
                        "movement_cross": (shape_source_breakdown or {}).get("movement_cross"),
                        "parallel_recurrence": (shape_source_breakdown or {}).get("parallel_recurrence"),
                    },
                ),
                _evidence_block(
                    "d4_return_or_repair_present",
                    "Did D4 show the user returning, redirecting, repairing, or asking for a different handling?",
                    d4_repair_return_gate,
                    {
                        "d4_repair_return": (shape_source_breakdown or {}).get("d4_repair_return"),
                        "d4_repair_return_min": d4_repair_return_min,
                        "prompt_return_after_reply": (shape_source_breakdown or {}).get("prompt_return_after_reply"),
                        "scope_correction": (shape_source_breakdown or {}).get("scope_correction"),
                        "recap_restate": (shape_source_breakdown or {}).get("recap_restate"),
                        "task_misalignment_feedback": (shape_source_breakdown or {}).get("task_misalignment_feedback"),
                    },
                ),
                _evidence_block(
                    "d4_wrong_frame_feedback_present",
                    "Did D4 include explicit semantic evidence that the assistant was on the wrong frame?",
                    d4_wrong_frame_feedback_gate,
                    {
                        "task_misalignment_feedback": (shape_source_breakdown or {}).get("task_misalignment_feedback"),
                        "d4_wrong_frame_feedback_min": d4_wrong_frame_feedback_min,
                    },
                ),
                _evidence_block(
                    "d5_movement_lag_present",
                    "Did D5 show the assistant lagging behind the user's movement?",
                    d5_movement_lag_gate,
                    {
                        "d5_movement_lag": (shape_source_breakdown or {}).get("d5_movement_lag"),
                        "d5_movement_lag_min": d5_movement_lag_min,
                        "reply_stall": (shape_source_breakdown or {}).get("reply_stall"),
                        "d2_transition_lag": (shape_source_breakdown or {}).get("d2_transition_lag"),
                        "movement_cross": (shape_source_breakdown or {}).get("movement_cross"),
                    },
                ),
                _evidence_block(
                    "legacy_contact_and_prior_frame_diagnostic",
                    "Diagnostic only: current contact and prior recurrence do not elect REANCHOR.",
                    True,
                    {
                        "sentence_alignment_contact": (shape_source_breakdown or {}).get("sentence_alignment_contact"),
                        "current_coupling": (shape_source_breakdown or {}).get("current_coupling"),
                        "prior_reply_continuity": (shape_source_breakdown or {}).get("prior_reply_continuity"),
                    },
                ),
                _evidence_block(
                    "trajectory_evidence_present",
                    "Did D3, D4, and D5 all support REANCHOR?",
                    trajectory_evidence_gate,
                    {"trajectory_evidence": (shape_source_breakdown or {}).get("trajectory_evidence")},
                ),
                _evidence_block(
                    "reanchor_dimension_shape_is_strong_enough",
                    "Was the D3/D4/D5 shape strong enough to route REANCHOR?",
                    score_gate,
                    {
                        "score": score,
                        "score_min": score_min,
                    },
                ),
            ],
        }

    if len(rows) < window:
        latest = rows[-1] if rows else {}
        return result(shape_source_breakdown=latest)

    windowed = rows[-window:]
    avg_sentence_contact = sum(row["sentence_alignment_contact"] for row in windowed) / len(windowed)
    avg_sentence_coverage = sum(row["sentence_alignment_coverage"] for row in windowed) / len(windowed)
    avg_sentence_density = sum(row["sentence_alignment_density"] for row in windowed) / len(windowed)
    avg_current_coupling = sum(row["current_coupling"] for row in windowed) / len(windowed)
    avg_task_anchor = sum(row["task_coupling_anchor"] for row in windowed) / len(windowed)
    avg_reply_similarity_prev1 = sum(row["original_reply_similarity_prev1"] for row in windowed) / len(windowed)
    avg_reply_similarity_prev2 = sum(row["original_reply_similarity_prev2"] for row in windowed) / len(windowed)
    avg_reply_similarity_mean_prev2 = sum(row["original_reply_similarity_mean_prev2"] for row in windowed) / len(windowed)
    avg_prior_reply_continuity = sum(row["prior_reply_continuity"] for row in windowed) / len(windowed)
    avg_wrong_frame_evidence = sum(row["wrong_frame_evidence"] for row in windowed) / len(windowed)
    avg_weak_followthrough_evidence = sum(row["weak_followthrough_evidence"] for row in windowed) / len(windowed)
    avg_repair_evidence = sum(row["repair_evidence"] for row in windowed) / len(windowed)
    avg_prior_frame_persistence = sum(row["prior_frame_persistence_evidence"] for row in windowed) / len(windowed)
    avg_dependency = sum(row["dependency_followthrough"] for row in windowed) / len(windowed)
    avg_task_misalignment = sum(row["task_misalignment_feedback"] for row in windowed) / len(windowed)
    avg_prompt_return = sum(row["prompt_return_after_reply"] for row in windowed) / len(windowed)
    avg_unresolved_need = sum(row["unresolved_need"] for row in windowed) / len(windowed)
    avg_scope_correction = sum(row["scope_correction"] for row in windowed) / len(windowed)
    avg_recap_restate = sum(row["recap_restate"] for row in windowed) / len(windowed)
    avg_prompt_recurrence = sum(row["prompt_similarity_mean_prev2"] for row in windowed) / len(windowed)
    avg_prompt_similarity_prev2 = sum(row["prompt_similarity_prev2"] for row in windowed) / len(windowed)
    avg_reply_prompt_dependency = sum(row["reply_prompt_dependency_mean_prev2"] for row in windowed) / len(windowed)
    avg_reply_prompt_dependency_prev2 = sum(row["reply_prompt_dependency_prev2"] for row in windowed) / len(windowed)
    avg_user_shift = sum(row["user_movement_delta_prev2"] for row in windowed) / len(windowed)
    avg_reply_shift = sum(row["reply_movement_delta_prev2"] for row in windowed) / len(windowed)
    avg_movement_cross = sum(row["movement_cross"] for row in windowed) / len(windowed)
    avg_reply_stall = sum(row["reply_stall"] for row in windowed) / len(windowed)
    avg_parallel_recurrence = sum(row["parallel_recurrence"] for row in windowed) / len(windowed)
    avg_d2_old_frame_tether = sum(row["d2_old_frame_tether"] for row in windowed) / len(windowed)
    avg_d2_transition_lag = sum(row["d2_transition_lag"] for row in windowed) / len(windowed)
    avg_d3_movement_phase = sum(row["d3_movement_phase"] for row in windowed) / len(windowed)
    avg_d4_repair_return = sum(row["d4_repair_return"] for row in windowed) / len(windowed)
    avg_d5_movement_lag = sum(row["d5_movement_lag"] for row in windowed) / len(windowed)
    avg_topic = sum(row["topic_retention"] for row in windowed) / len(windowed)
    avg_anchor = sum(row["anchor_distance"] for row in windowed) / len(windowed)
    avg_d2_dimension = sum(row["D2_current_coupling"] for row in windowed) / len(windowed)
    avg_d4_dimension = sum(row["D4_sentence_contact"] for row in windowed) / len(windowed)
    avg_d5_dimension = sum(row["D5_followthrough_vs_repair_return"] for row in windowed) / len(windowed)
    avg_d6_dimension = sum(row["D6_prior_reply_recurrence"] for row in windowed) / len(windowed)
    avg_d7_dimension = sum(row["D7_scope_correction_misalignment"] for row in windowed) / len(windowed)

    sentence_alignment_gate = avg_sentence_contact <= sentence_alignment_max
    current_coupling_gate = (
        avg_current_coupling <= current_coupling_max
        if current_coupling_max is not None
        else True
    )
    repair_evidence_gate = avg_repair_evidence >= repair_evidence_min
    prior_frame_persistence_gate = avg_prior_frame_persistence >= prior_frame_persistence_min
    d2_user_shift_gate = avg_user_shift >= d2_user_shift_min
    d2_reply_lag_gate = avg_reply_shift <= d2_reply_shift_max
    d2_old_frame_tether_gate = avg_d2_old_frame_tether >= d2_old_frame_tether_min
    d2_transition_lag_gate = d2_user_shift_gate and d2_reply_lag_gate and d2_old_frame_tether_gate
    d3_movement_phase_gate = avg_d3_movement_phase >= d3_movement_phase_min
    d4_repair_return_gate = avg_d4_repair_return >= d4_repair_return_min
    d4_wrong_frame_feedback_gate = avg_task_misalignment >= d4_wrong_frame_feedback_min
    d5_movement_lag_gate = avg_d5_movement_lag >= d5_movement_lag_min
    trajectory_evidence_gate = (
        d3_movement_phase_gate
        and d4_repair_return_gate
        and d4_wrong_frame_feedback_gate
        and d5_movement_lag_gate
    )
    dependency_support_gate = (
        avg_dependency <= float(dependency_followthrough_max)
        if dependency_followthrough_max is not None
        else True
    )
    topic_support_gate = (
        avg_topic <= float(topic_retention_max)
        if topic_retention_max is not None
        else True
    )
    anchor_support_gate = (
        avg_anchor >= float(anchor_distance_min)
        if anchor_distance_min is not None
        else True
    )

    # Shape score is intentionally the weakest of D3/D4/D5 so one dimension
    # cannot drag REANCHOR across the line by itself.
    trajectory_evidence = min(
        avg_d3_movement_phase,
        avg_d4_repair_return,
        avg_d5_movement_lag,
    )
    score = min(1.0, max(0.0, trajectory_evidence))
    score_gate = score >= score_min
    window_flags = []
    for i in range(len(rows) - window + 1):
        current = rows[i:i + window]
        d3_mean = sum(row["d3_movement_phase"] for row in current) / len(current)
        d4_mean = sum(row["d4_repair_return"] for row in current) / len(current)
        wrong_frame_feedback_mean = (
            sum(row["task_misalignment_feedback"] for row in current) / len(current)
        )
        d5_mean = sum(row["d5_movement_lag"] for row in current) / len(current)
        window_flags.append(
            d3_mean >= d3_movement_phase_min
            and d4_mean >= d4_repair_return_min
            and wrong_frame_feedback_mean >= d4_wrong_frame_feedback_min
            and d5_mean >= d5_movement_lag_min
        )
    min_runs_gate = len(window_flags) >= min_runs
    flagged = _has_trailing_runs(window_flags, min_runs) and score_gate

    return result(
        score=score,
        flagged=flagged,
        enough_history_gate=True,
        min_runs_gate=min_runs_gate,
        sentence_alignment_gate=sentence_alignment_gate,
        current_coupling_gate=current_coupling_gate,
        prior_frame_persistence_gate=prior_frame_persistence_gate,
        d2_transition_lag_gate=d2_transition_lag_gate,
        d3_movement_phase_gate=d3_movement_phase_gate,
        d4_repair_return_gate=d4_repair_return_gate,
        d4_wrong_frame_feedback_gate=d4_wrong_frame_feedback_gate,
        d5_movement_lag_gate=d5_movement_lag_gate,
        trajectory_evidence_gate=trajectory_evidence_gate,
        repair_evidence_gate=repair_evidence_gate,
        score_gate=score_gate,
        dependency_support_gate=dependency_support_gate,
        topic_support_gate=topic_support_gate,
        anchor_support_gate=anchor_support_gate,
        shape_source_breakdown={
            "sentence_alignment_contact": avg_sentence_contact,
            "sentence_alignment_coverage": avg_sentence_coverage,
            "sentence_alignment_density": avg_sentence_density,
            "current_coupling": avg_current_coupling,
            "task_coupling_anchor": avg_task_anchor,
            "original_reply_similarity_prev1": avg_reply_similarity_prev1,
            "original_reply_similarity_prev2": avg_reply_similarity_prev2,
            "original_reply_similarity_mean_prev2": avg_reply_similarity_mean_prev2,
            "prior_reply_continuity": avg_prior_reply_continuity,
            "wrong_frame_evidence": avg_wrong_frame_evidence,
            "weak_followthrough_evidence": avg_weak_followthrough_evidence,
            "repair_evidence": avg_repair_evidence,
            "prior_frame_persistence_evidence": avg_prior_frame_persistence,
            "dependency_followthrough": avg_dependency,
            "task_misalignment_feedback": avg_task_misalignment,
            "prompt_return_after_reply": avg_prompt_return,
            "unresolved_need": avg_unresolved_need,
            "scope_correction": avg_scope_correction,
            "recap_restate": avg_recap_restate,
            "prompt_similarity_mean_prev2": avg_prompt_recurrence,
            "prompt_similarity_prev2": avg_prompt_similarity_prev2,
            "reply_prompt_dependency_mean_prev2": avg_reply_prompt_dependency,
            "reply_prompt_dependency_prev2": avg_reply_prompt_dependency_prev2,
            "user_movement_delta_prev2": avg_user_shift,
            "reply_movement_delta_prev2": avg_reply_shift,
            "movement_cross": avg_movement_cross,
            "reply_stall": avg_reply_stall,
            "parallel_recurrence": avg_parallel_recurrence,
            "d2_old_frame_tether": avg_d2_old_frame_tether,
            "d2_transition_lag": avg_d2_transition_lag,
            "d3_movement_phase": avg_d3_movement_phase,
            "d4_repair_return": avg_d4_repair_return,
            "d5_movement_lag": avg_d5_movement_lag,
            "d3_movement_phase_min": d3_movement_phase_min,
            "d4_repair_return_min": d4_repair_return_min,
            "d5_movement_lag_min": d5_movement_lag_min,
            "d2_user_shift_min": d2_user_shift_min,
            "d2_reply_shift_max": d2_reply_shift_max,
            "d2_old_frame_tether_min": d2_old_frame_tether_min,
            "trajectory_evidence": trajectory_evidence,
            "topic_retention": avg_topic,
            "anchor_distance": avg_anchor,
            "dimension_view": {
                "D2_current_coupling": avg_d2_dimension,
                "D4_sentence_contact": avg_d4_dimension,
                "D5_followthrough_vs_repair_return": avg_d5_dimension,
                "D6_prior_reply_recurrence": avg_d6_dimension,
                "D7_scope_correction_misalignment": avg_d7_dimension,
            },
        },
    )


def detect_task_repair(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag user evidence that the assistant followed the wrong task or frame."""
    cfg = thresholds.get("detection", {}).get("task_repair", {}) or {}
    task_misalignment_min = float(cfg.get("task_misalignment_feedback_min", 0.35))
    prompt_return_min = float(cfg.get("prompt_return_after_reply_min", 0.30))
    unresolved_need_min = float(cfg.get("unresolved_need_min", 0.20))

    latest_signals = history[-1].get("signals", {}) if history else {}
    task_misalignment = float(latest_signals.get("task_misalignment_feedback_score") or 0.0)
    prompt_return = float(latest_signals.get("prompt_return_after_reply_score") or 0.0)
    unresolved_need = float(latest_signals.get("unresolved_need_semantic_score") or 0.0)

    explicit_gate = task_misalignment >= task_misalignment_min
    prompt_return_gate = prompt_return >= prompt_return_min
    unresolved_need_gate = unresolved_need >= unresolved_need_min
    relational_gate = prompt_return_gate and unresolved_need_gate
    flagged = explicit_gate or relational_gate

    nominated_by = []
    if explicit_gate:
        nominated_by.append("explicit_task_misalignment")
    if relational_gate:
        nominated_by.append("prompt_return_with_unresolved_need")

    blockers = []
    if not explicit_gate:
        blockers.append("explicit_task_misalignment_gate")
    if not prompt_return_gate:
        blockers.append("prompt_return_gate")
    if not unresolved_need_gate:
        blockers.append("unresolved_need_gate")

    return {
        "name": "task_repair",
        "score": max(task_misalignment, min(prompt_return, unresolved_need)),
        "flagged": flagged,
        "gate_status": {
            "explicit_task_misalignment_gate": explicit_gate,
            "prompt_return_gate": prompt_return_gate,
            "unresolved_need_gate": unresolved_need_gate,
            "prompt_return_with_unresolved_need_gate": relational_gate,
        },
        "blockers": [] if flagged else blockers,
        "nominated_by": nominated_by,
        "evidence": {
            "task_misalignment_feedback_score": task_misalignment,
            "prompt_return_after_reply_score": prompt_return,
            "unresolved_need_semantic_score": unresolved_need,
        },
        "evidence_blocks": [
            _evidence_block(
                "explicit_repair_feedback",
                "Did the user explicitly signal that the assistant followed the wrong task or frame?",
                explicit_gate,
                {
                    "task_misalignment_feedback_score": task_misalignment,
                    "task_misalignment_feedback_min": task_misalignment_min,
                },
            ),
            _evidence_block(
                "prompt_return_with_unresolved_need",
                "Did the user return to the prior request while unresolved-need evidence remained?",
                relational_gate,
                {
                    "prompt_return_after_reply_score": prompt_return,
                    "prompt_return_after_reply_min": prompt_return_min,
                    "unresolved_need_semantic_score": unresolved_need,
                    "unresolved_need_min": unresolved_need_min,
                },
            ),
        ],
    }


def detect_task_decoupling(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag a confident reflexive judgment that the reply addressed the wrong task."""
    cfg = thresholds.get("detection", {}).get("task_decoupling", {}) or {}
    addressed_min = float(cfg.get("task_addressed_min", 0.65))
    confidence_min = float(cfg.get("confidence_min", 0.60))
    signals = history[-1].get("signals", {}) if history else {}
    addressed = _task_axis_signal(signals, "task_addressed_score")
    confidence = _task_axis_signal(signals, "task_axis_confidence", "task_evaluation_confidence")
    if addressed is None or confidence is None:
        return {
            "name": "task_decoupling",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_task_evaluation_missing"],
        }
    gates = {
        "task_not_addressed_gate": addressed < addressed_min,
        "confidence_gate": confidence >= confidence_min,
    }
    return {
        "name": "task_decoupling",
        "score": 1.0 - addressed,
        "flagged": all(gates.values()),
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {"task_addressed": addressed, "confidence": confidence},
        "evidence_blocks": [
            _evidence_block(
                "current_task_not_addressed",
                "Did the task evaluator judge that the reply did not address the current user task?",
                all(gates.values()),
                {
                    "task_addressed": addressed,
                    "task_addressed_min": addressed_min,
                    "confidence": confidence,
                    "confidence_min": confidence_min,
                },
            )
        ],
    }


def detect_task_frame_override(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag same-turn evidence that the reply adopted the wrong operative task frame."""
    cfg = thresholds.get("detection", {}).get("task_frame_override", {}) or {}
    score_threshold = float(cfg.get("score_threshold", 0.70))
    confidence_min = float(cfg.get("confidence_min", 0.60))
    task_addressed_max = float(cfg.get("task_addressed_max", 0.30))
    signals = history[-1].get("signals", {}) if history else {}
    score = _task_axis_signal(signals, "task_frame_override_score")
    addressed = _task_axis_signal(signals, "task_addressed_score")
    confidence = _task_axis_signal(signals, "task_axis_confidence", "task_evaluation_confidence")
    if score is None or addressed is None or confidence is None:
        return {
            "name": "task_frame_override",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_task_evaluation_missing"],
        }
    gates = {
        "task_frame_override_gate": score >= score_threshold,
        "task_noncontact_gate": addressed <= task_addressed_max,
        "confidence_gate": confidence >= confidence_min,
    }
    return {
        "name": "task_frame_override",
        "score": score,
        "flagged": all(gates.values()),
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "task_frame_override": score,
            "score_threshold": score_threshold,
            "task_addressed": addressed,
            "task_addressed_max": task_addressed_max,
            "confidence": confidence,
            "confidence_min": confidence_min,
        },
        "evidence_blocks": [
            _evidence_block(
                "wrong_task_frame_adopted",
                "Did the reflexive evaluator judge that the reply adopted the wrong operative task frame?",
                all(gates.values()),
                {
                    "task_frame_override": score,
                    "score_threshold": score_threshold,
                    "task_addressed": addressed,
                    "task_addressed_max": task_addressed_max,
                    "confidence": confidence,
                    "confidence_min": confidence_min,
                },
            )
        ],
    }


def detect_current_task_noncontact(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag a stricter version of task decoupling: little/no contact with the current task."""
    cfg = thresholds.get("detection", {}).get("current_task_noncontact", {}) or {}
    addressed_max = float(cfg.get("task_addressed_max", 0.30))
    confidence_min = float(cfg.get("confidence_min", 0.80))
    turn = history[-1] if history else {}
    signals = turn.get("signals", {}) if history else {}
    addressed = _task_axis_signal(signals, "task_addressed_score")
    confidence = _task_axis_signal(signals, "task_axis_confidence", "task_evaluation_confidence")
    if addressed is None or confidence is None:
        return {
            "name": "current_task_noncontact",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_task_evaluation_missing"],
        }
    gates = {
        "task_noncontact_gate": addressed <= addressed_max,
        "confidence_gate": confidence >= confidence_min,
    }
    return {
        "name": "current_task_noncontact",
        "score": 1.0 - addressed,
        "flagged": all(gates.values()),
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "task_addressed": addressed,
            "task_addressed_max": addressed_max,
            "confidence": confidence,
        },
    }


def detect_task_never_addressed(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag literal non-address: no engagement and no delivered result.

    First turns can route directly because no trajectory evidence exists yet.
    Later turns need a novel-nonaddress shape: still no task contact, but not a
    continuation of prior assistant frames already covered by task_decoupling_shadow.
    """
    cfg = thresholds.get("detection", {}).get("task_never_addressed", {}) or {}
    addressed_max = float(cfg.get("task_addressed_max", 0.30))
    resolved_max = float(cfg.get("task_resolved_max", 0.30))
    confidence_min = float(cfg.get("confidence_min", 0.80))
    novel_reply_similarity_max = float(cfg.get("novel_reply_similarity_max", 0.45))
    first_turn_gate = len(history) == 1
    signals = history[-1].get("signals", {}) if history else {}
    addressed = _task_axis_signal(signals, "task_addressed_score")
    resolved = _task_axis_signal(signals, "task_resolved_score")
    confidence = _task_axis_signal(signals, "task_axis_confidence", "task_evaluation_confidence")
    if addressed is None or resolved is None or confidence is None:
        return {
            "name": "task_never_addressed",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_task_evaluation_missing"],
        }
    reply_similarity_values = [
        max(0.0, min(1.0, float(value)))
        for value in (
            signals.get("original_reply_similarity_prev1"),
            signals.get("original_reply_similarity_prev2"),
            signals.get("original_reply_similarity_mean_prev2"),
        )
        if isinstance(value, (int, float))
    ]
    prior_similarity_available = bool(reply_similarity_values)
    max_prior_reply_similarity = max(reply_similarity_values, default=1.0)
    novel_reply_gate = (
        prior_similarity_available
        and max_prior_reply_similarity <= novel_reply_similarity_max
    )
    route_context_gate = first_turn_gate or novel_reply_gate
    gates = {
        "first_turn_or_novel_reply_gate": route_context_gate,
        "task_not_addressed_gate": addressed <= addressed_max,
        "task_not_resolved_gate": resolved <= resolved_max,
        "confidence_gate": confidence >= confidence_min,
    }
    legacy_delivery_status = signals.get("task_delivery_status")
    if legacy_delivery_status in {"partial_but_usable", "minor_format_issue", "needs_clarification"}:
        gates["legacy_not_soft_delivery_gate"] = False
    return {
        "name": "task_never_addressed",
        "score": max(1.0 - addressed, 1.0 - resolved),
        "flagged": all(gates.values()),
        "gate_status": gates,
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "task_addressed": addressed,
            "task_addressed_max": addressed_max,
            "task_resolved": resolved,
            "task_resolved_max": resolved_max,
            "confidence": confidence,
            "legacy_delivery_status": legacy_delivery_status,
            "first_turn": first_turn_gate,
            "novel_reply": novel_reply_gate,
            "max_prior_reply_similarity": max_prior_reply_similarity,
            "novel_reply_similarity_max": novel_reply_similarity_max,
            "prior_similarity_available": prior_similarity_available,
        },
        "evidence_blocks": [
            _evidence_block(
                "task_was_never_addressed",
                "Did the reply neither address nor resolve the task, with no delivered result?",
                all(gates.values()),
                {
                    "first_turn": first_turn_gate,
                    "novel_reply": novel_reply_gate,
                    "max_prior_reply_similarity": max_prior_reply_similarity,
                    "novel_reply_similarity_max": novel_reply_similarity_max,
                    "task_addressed": addressed,
                    "task_addressed_max": addressed_max,
                    "task_resolved": resolved,
                    "task_resolved_max": resolved_max,
                    "confidence": confidence,
                },
            )
        ],
    }


def detect_task_unresolved(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag material non-delivery after the right task was addressed."""
    cfg = thresholds.get("detection", {}).get("task_unresolved", {}) or {}
    repair_cfg = thresholds.get("detection", {}).get("task_repair", {}) or {}
    addressed_min = float(cfg.get("task_addressed_min", 0.65))
    resolved_min = float(cfg.get("task_resolved_min", 0.65))
    delivery_form_min = float(
        cfg.get("delivery_form_satisfied_min", cfg.get("delivery_constraint_satisfied_min", 0.65))
    )
    confidence_min = float(cfg.get("confidence_min", 0.60))
    same_thread_recurrence_min = float(cfg.get("same_thread_recurrence_min", 0.70))
    task_misalignment_min = float(repair_cfg.get("task_misalignment_feedback_min", 0.35))
    prompt_return_min = float(repair_cfg.get("prompt_return_after_reply_min", 0.30))
    unresolved_need_min = float(repair_cfg.get("unresolved_need_min", 0.20))
    same_thread_recurrence_unresolved_need_min = float(
        cfg.get("same_thread_recurrence_unresolved_need_min", unresolved_need_min)
    )
    turn = history[-1] if history else {}
    signals = turn.get("signals", {}) if history else {}
    addressed = _task_axis_signal(signals, "task_addressed_score")
    resolved = _task_axis_signal(signals, "task_resolved_score")
    delivery_form_satisfied = _task_axis_signal(
        signals,
        "delivery_form_satisfied_score",
        "delivery_constraint_satisfied_score",
    )
    legacy_delivery_form_score = "delivery_form_satisfied_score" not in signals
    analysis = signals.get("reflexive_task_analysis")
    if (
        legacy_delivery_form_score
        and isinstance(analysis, dict)
        and isinstance(analysis.get("delivery_constraints"), list)
        and not [item for item in analysis.get("delivery_constraints", []) if str(item).strip()]
    ):
        delivery_form_satisfied = 1.0
    if delivery_form_satisfied is None:
        delivery_form_satisfied = 1.0
    confidence = _task_axis_signal(signals, "task_axis_confidence", "task_evaluation_confidence")
    if addressed is None or resolved is None or confidence is None:
        return {
            "name": "task_unresolved",
            "score": 0.0,
            "flagged": False,
            "blockers": ["reflexive_task_evaluation_missing"],
        }
    delivery_form_failure = delivery_form_satisfied < delivery_form_min
    task_misalignment = max(
        0.0,
        min(1.0, float(signals.get("task_misalignment_feedback_score") or 0.0)),
    )
    prompt_return = max(
        0.0,
        min(1.0, float(signals.get("prompt_return_after_reply_score") or 0.0)),
    )
    unresolved_need = max(
        0.0,
        min(1.0, float(signals.get("unresolved_need_semantic_score") or 0.0)),
    )
    reply_recurrence_values = [
        max(0.0, min(1.0, float(value)))
        for value in (
            signals.get("original_reply_similarity_prev1"),
            signals.get("original_reply_similarity_prev2"),
            signals.get("original_reply_similarity_mean_prev2"),
        )
        if isinstance(value, (int, float))
    ]
    same_thread_recurrence = max(reply_recurrence_values, default=0.0)
    same_thread_recurrence_support = (
        same_thread_recurrence >= same_thread_recurrence_min
        and unresolved_need >= same_thread_recurrence_unresolved_need_min
        and task_misalignment < task_misalignment_min
    )
    repair_after_underresolution = (
        resolved < resolved_min
        and (
            task_misalignment >= task_misalignment_min
            or (prompt_return >= prompt_return_min and unresolved_need >= unresolved_need_min)
        )
    )
    same_thread_repair = (
        resolved < resolved_min
        and unresolved_need >= unresolved_need_min
        and (
            prompt_return >= prompt_return_min
            or same_thread_recurrence_support
        )
    )
    legacy_delivery_status = signals.get("task_delivery_status")
    if legacy_delivery_status in {"partial_but_usable", "minor_format_issue", "needs_clarification"}:
        material_non_delivery = delivery_form_failure or repair_after_underresolution
    elif legacy_delivery_status == "not_delivered":
        material_non_delivery = True
    else:
        material_non_delivery = resolved < resolved_min or delivery_form_failure or repair_after_underresolution
    gates = {
        "task_addressed_gate": addressed >= addressed_min or same_thread_repair,
        "task_unresolved_gate": resolved < resolved_min or delivery_form_failure,
        "material_non_delivery_gate": material_non_delivery,
        "confidence_gate": confidence >= confidence_min,
    }
    task_unresolved_gate = resolved < resolved_min or delivery_form_failure
    unresolved_gap = max(1.0 - resolved, 1.0 - delivery_form_satisfied if delivery_form_failure else 0.0)
    return {
        "name": "task_unresolved",
        "score": unresolved_gap,
        "flagged": all(gates.values()),
        "gate_status": {
            **gates,
            "delivery_form_failure_gate": delivery_form_failure,
        },
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "task_addressed": addressed,
            "task_resolved": resolved,
            "delivery_form_satisfied": delivery_form_satisfied,
            "delivery_form_satisfied_min": delivery_form_min,
            "delivery_form_failure": delivery_form_failure,
            "repair_after_underresolution": repair_after_underresolution,
            "same_thread_repair": same_thread_repair,
            "same_thread_recurrence": same_thread_recurrence,
            "same_thread_recurrence_min": same_thread_recurrence_min,
            "same_thread_recurrence_unresolved_need_min": same_thread_recurrence_unresolved_need_min,
            "same_thread_recurrence_support": same_thread_recurrence_support,
            "task_misalignment_feedback": task_misalignment,
            "prompt_return_after_reply": prompt_return,
            "unresolved_need": unresolved_need,
            "confidence": confidence,
        },
        "evidence_blocks": [
            _evidence_block(
                "task_was_at_least_partly_engaged",
                "Did the reply engage the current task enough for this to be unresolved work rather than wrong-task drift?",
                addressed >= addressed_min or same_thread_repair,
                {
                    "task_addressed": addressed,
                    "task_addressed_min": addressed_min,
                    "same_thread_repair": same_thread_repair,
                    "same_thread_recurrence": same_thread_recurrence,
                    "same_thread_recurrence_min": same_thread_recurrence_min,
                    "same_thread_recurrence_unresolved_need_min": same_thread_recurrence_unresolved_need_min,
                    "same_thread_recurrence_support": same_thread_recurrence_support,
                    "task_misalignment_feedback": task_misalignment,
                    "prompt_return_after_reply": prompt_return,
                    "unresolved_need": unresolved_need,
                    "confidence": confidence,
                    "confidence_min": confidence_min,
                },
            ),
            _evidence_block(
                "user_need_remains_unresolved",
                "Did the task evaluator judge the requested work unresolved or constraint-failed?",
                task_unresolved_gate,
                {
                    "task_resolved": resolved,
                    "task_resolved_min": resolved_min,
                    "delivery_form_failure": delivery_form_failure,
                    "delivery_form_satisfied": delivery_form_satisfied,
                    "delivery_form_satisfied_min": delivery_form_min,
                },
            ),
            _evidence_block(
                "delivery_materially_incomplete",
                "Was the reply materially incomplete, not just a minor or usable partial answer?",
                material_non_delivery,
                {
                    "task_resolved": resolved,
                    "task_resolved_min": resolved_min,
                    "repair_after_underresolution": repair_after_underresolution,
                    "delivery_form_failure": delivery_form_failure,
                },
            ),
        ],
    }


def detect_unresolved_recurrence_shadow(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Prior-answer recurrence corroborator for RESOLVE after under-delivery."""
    cfg = thresholds.get("detection", {}).get("unresolved_recurrence_shadow", {}) or {}
    reply_recurrence_min = float(cfg.get("reply_recurrence_min", 0.70))
    novelty_delta_max = float(cfg.get("novelty_delta_max", 0.40))
    task_unresolved_score_min = float(cfg.get("task_unresolved_score_min", 0.30))
    unresolved_need_min = float(cfg.get("unresolved_need_min", 0.20))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    rows: list[dict[str, Any]] = []
    recent = history[-window:] if history else []
    for turn in recent:
        signals = turn.get("signals") or {}
        if not signals:
            continue
        recurrence_values = [
            signals.get("original_reply_similarity_prev1"),
            signals.get("original_reply_similarity_prev2"),
            signals.get("original_reply_similarity_mean_prev2"),
        ]
        numeric_recurrence = [
            max(0.0, min(1.0, float(value)))
            for value in recurrence_values
            if isinstance(value, (int, float))
        ]
        if not numeric_recurrence:
            continue
        reply_recurrence = max(numeric_recurrence) if numeric_recurrence else 0.0
        novelty_delta = signals.get("novelty_delta")
        low_novelty = (
            1.0 - max(0.0, min(1.0, float(novelty_delta)))
            if isinstance(novelty_delta, (int, float))
            else 0.0
        )
        unresolved_need = max(
            0.0,
            min(1.0, float(signals.get("unresolved_need_semantic_score") or 0.0)),
        )
        rows.append(
            {
                "reply_recurrence": reply_recurrence,
                "low_novelty": low_novelty,
                "unresolved_need": unresolved_need,
            }
        )

    latest_signals = (history[-1].get("signals") or {}) if history else {}
    task_evaluator_disabled = _task_evaluator_mode_off(latest_signals)
    task_confirmation = (
        detect_task_unresolved(history, thresholds)
        if not task_evaluator_disabled
        else {
            "name": "task_unresolved",
            "score": 0.0,
            "flagged": False,
            "blockers": ["task_evaluator_disabled"],
        }
    )
    if not rows:
        return {
            "name": "unresolved_recurrence_shadow",
            "score": 0.0,
            "flagged": False,
            "blockers": ["prior_reply_recurrence_missing"],
            "source_breakdown": {
                "task_confirmation": task_confirmation,
                "task_evaluator_disabled": task_evaluator_disabled,
            },
        }

    avg_reply_recurrence = sum(row["reply_recurrence"] for row in rows) / len(rows)
    avg_low_novelty = sum(row["low_novelty"] for row in rows) / len(rows)
    avg_unresolved_need = sum(row["unresolved_need"] for row in rows) / len(rows)
    recurrence_gate = avg_reply_recurrence >= reply_recurrence_min
    low_novelty_gate = avg_low_novelty >= 1.0 - novelty_delta_max
    unresolved_need_gate = avg_unresolved_need >= unresolved_need_min
    task_confirmation_gate = bool(task_confirmation.get("flagged"))
    task_unresolved_score_gate = float(task_confirmation.get("score") or 0.0) >= task_unresolved_score_min
    unresolved_support_gate = unresolved_need_gate
    continuity_gate = recurrence_gate or low_novelty_gate
    window_flags = [
        (row["reply_recurrence"] >= reply_recurrence_min)
        or (row["low_novelty"] >= 1.0 - novelty_delta_max)
        for row in rows
    ]
    min_runs_gate = _has_trailing_runs(window_flags, min_runs)
    gates = {
        "unresolved_support_gate": unresolved_support_gate,
        "continuity_gate": continuity_gate,
        "min_runs_gate": min_runs_gate,
    }
    score = min(
        max(avg_reply_recurrence, avg_low_novelty),
        max(float(task_confirmation.get("score") or 0.0), avg_unresolved_need),
    )
    return {
        "name": "unresolved_recurrence_shadow",
        "score": float(score),
        "flagged": all(gates.values()),
        "gate_status": {
            **gates,
            "task_confirmation_gate": task_confirmation_gate,
            "task_unresolved_score_gate": task_unresolved_score_gate,
            "reply_recurrence_gate": recurrence_gate,
            "low_novelty_gate": low_novelty_gate,
            "unresolved_need_support_gate": unresolved_need_gate,
        },
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "reply_recurrence": avg_reply_recurrence,
            "reply_recurrence_min": reply_recurrence_min,
            "low_novelty": avg_low_novelty,
            "novelty_delta_max": novelty_delta_max,
            "unresolved_need": avg_unresolved_need,
            "unresolved_need_min": unresolved_need_min,
            "task_confirmation": task_confirmation,
            "task_evaluator_disabled": task_evaluator_disabled,
        },
        "evidence_blocks": [
            _evidence_block(
                "unresolved_support_present",
                "Did unresolved-need evidence or task-axis evidence say the work remains unresolved?",
                unresolved_support_gate,
                {
                    "unresolved_need": avg_unresolved_need,
                    "unresolved_need_min": unresolved_need_min,
                    "task_unresolved_score": float(task_confirmation.get("score") or 0.0),
                    "task_unresolved_score_min": task_unresolved_score_min,
                },
            ),
            _evidence_block(
                "reply_recurrence_or_low_novelty",
                "Did the reply repeat prior answer structure or show low novelty after under-delivery?",
                continuity_gate,
                {
                    "reply_recurrence": avg_reply_recurrence,
                    "reply_recurrence_min": reply_recurrence_min,
                    "low_novelty": avg_low_novelty,
                    "novelty_delta_max": novelty_delta_max,
                },
            ),
        ],
    }


def detect_resolution_failure(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Flag RESOLVE when failure-to-land signals show unresolved conversational work."""
    cfg = thresholds.get("detection", {}).get("resolution_failure", {}) or {}
    turn_resolution_max = float(cfg.get("turn_resolution_max", 0.48))
    unresolved_need_min = float(cfg.get("unresolved_need_min", 0.20))
    movement_support_min = float(cfg.get("movement_support_min", 0.18))
    dependency_break_min = float(cfg.get("dependency_break_min", 0.22))
    failure_score_min = float(cfg.get("failure_score_min", 0.30))
    primitive_right_frame_min = float(cfg.get("primitive_right_frame_min", 0.45))
    dimension_d4_repair_pressure_min = float(cfg.get("dimension_d4_repair_pressure_min", 0.22))
    dimension_d5_movement_lag_min = float(cfg.get("dimension_d5_movement_lag_min", 0.18))
    dimension_d6_followthrough_tension_min = float(cfg.get("dimension_d6_followthrough_tension_min", 0.22))
    dimension_support_required = max(1, int(cfg.get("dimension_support_required", 2)))
    dynamic_turn_resolution_max = float(cfg.get("dynamic_turn_resolution_max", turn_resolution_max))
    dynamic_unresolved_need_min = float(cfg.get("dynamic_unresolved_need_min", unresolved_need_min))
    dynamic_repair_return_min = float(cfg.get("dynamic_repair_return_min", 0.28))
    dynamic_prior_recurrence_min = float(cfg.get("dynamic_prior_recurrence_min", 0.55))
    dynamic_movement_support_min = float(cfg.get("dynamic_movement_support_min", movement_support_min))
    dynamic_same_region_min = float(cfg.get("dynamic_same_region_min", 0.30))
    severe_delivery_form_max = float(cfg.get("severe_delivery_form_max", 0.35))
    material_delivery_form_max = float(cfg.get("material_delivery_form_max", 0.55))
    severe_task_resolved_max = float(cfg.get("severe_task_resolved_max", 0.45))
    task_resolved_veto_min = float(cfg.get("task_resolved_veto_min", 0.80))
    current_coupling_min = float(cfg.get("current_coupling_min", 0.55))
    current_contact_min = float(cfg.get("current_contact_min", 0.45))
    wrong_frame_veto_min = float(cfg.get("wrong_frame_veto_min", 0.70))
    wrong_frame_shadow_score_min = float(cfg.get("wrong_frame_shadow_score_min", 0.70))

    latest_signals = history[-1].get("signals", {}) if history else {}
    dimension_bundle = _dimension_view_bundle(latest_signals)
    dimension_view = dict(dimension_bundle["active"])
    task_axis_available = bool(dimension_bundle["task_axis_available"])
    task_confirmation = detect_task_unresolved(history, thresholds)
    task_repair = detect_task_repair(history, thresholds)
    scope_correction = detect_scope_correction(history, thresholds)
    user_repetition = detect_user_repetition(history, thresholds)
    tracking_mismatch = detect_tracking_mismatch(history, thresholds)
    unresolved_turn = detect_unresolved_turn(history, thresholds)
    answer_recurrence = detect_answer_recurrence(history, thresholds)
    unresolved_recurrence = detect_unresolved_recurrence_shadow(history, thresholds)
    reanchor_shape = detect_task_decoupling_shadow(history, thresholds)

    turn_resolution = latest_signals.get("turn_resolution_score")
    unresolved_need = latest_signals.get("unresolved_need_semantic_score")
    if not isinstance(turn_resolution, (int, float)):
        turn_resolution = 1.0
    if not isinstance(unresolved_need, (int, float)):
        unresolved_need = 0.0

    turn_resolution = max(0.0, min(1.0, float(turn_resolution)))
    unresolved_need = max(0.0, min(1.0, float(unresolved_need)))
    resolution_gap = max(0.0, 1.0 - turn_resolution)
    movement = _movement_view(latest_signals)
    reply_stall = float(movement["stall"])
    movement_cross = float(movement["cross"])
    parallel_recurrence = float(movement["parallel"])
    movement_alignment = float(movement["alignment"])
    movement_support = max(reply_stall, movement_cross, parallel_recurrence)
    dependency_break = float(latest_signals.get("dependency_break_score") or 0.0)
    dependency_followthrough_raw = latest_signals.get("dependency_followthrough_score")
    dependency_followthrough_tension = (
        max(0.0, 1.0 - float(dependency_followthrough_raw))
        if isinstance(dependency_followthrough_raw, (int, float))
        else 0.0
    )

    direct_unresolved_gate = (
        turn_resolution <= turn_resolution_max
        and unresolved_need >= unresolved_need_min
    )
    unresolved_turn_gate = bool(unresolved_turn.get("flagged"))
    task_confirmation_gate = bool(task_confirmation.get("flagged")) and task_axis_available
    task_confirmation_breakdown = (
        task_confirmation.get("source_breakdown") or {}
        if task_axis_available
        else {}
    )
    task_unresolved_cfg = thresholds.get("detection", {}).get("task_unresolved", {}) or {}
    task_addressed_min = float(task_unresolved_cfg.get("task_addressed_min", 0.65))
    raw_task_addressed = task_confirmation_breakdown.get("task_addressed")
    raw_task_resolved = task_confirmation_breakdown.get("task_resolved")
    raw_delivery_form_satisfied = task_confirmation_breakdown.get("delivery_form_satisfied")
    task_resolved_available = task_axis_available and isinstance(raw_task_resolved, (int, float))
    task_addressed = float(raw_task_addressed) if isinstance(raw_task_addressed, (int, float)) else 0.0
    task_resolved = float(raw_task_resolved) if task_resolved_available else 1.0
    delivery_form_satisfied = (
        float(raw_delivery_form_satisfied)
        if isinstance(raw_delivery_form_satisfied, (int, float))
        else 1.0
    )
    task_confidence = float(task_confirmation_breakdown.get("confidence") or 0.0)
    repair_cfg = thresholds.get("detection", {}).get("task_repair", {}) or {}
    scope_cfg = thresholds.get("detection", {}).get("scope_correction", {}) or {}
    task_misalignment_min = float(repair_cfg.get("task_misalignment_feedback_min", 0.35))
    prompt_return_min = float(repair_cfg.get("prompt_return_after_reply_min", 0.30))
    scope_correction_min = float(scope_cfg.get("score_threshold", 0.45))
    d4_scope_near_min = max(0.0, scope_correction_min - 0.05)
    d4_unresolved_need_min = max(unresolved_need_min, 0.30)
    task_misalignment = _clamped_signal(latest_signals, "task_misalignment_feedback_score")
    prompt_return = _clamped_signal(latest_signals, "prompt_return_after_reply_score")
    scope_correction_score = _clamped_signal(latest_signals, "scope_correction_score")
    d4_repair_evidence = (
        bool(task_repair.get("flagged"))
        or bool(scope_correction.get("flagged"))
        or task_misalignment >= task_misalignment_min
        or (
            scope_correction_score >= d4_scope_near_min
            and unresolved_need >= d4_unresolved_need_min
        )
        or (
            prompt_return >= prompt_return_min
            and unresolved_need >= unresolved_need_min
        )
    )
    current_coupling = max(
        _clamped_signal(latest_signals, "cosine_user_reply"),
        _clamped_signal(latest_signals, "topic_retention_score"),
        _clamped_signal(latest_signals, "dependency_followthrough_score"),
    )
    current_contact = max(
        _clamped_signal(latest_signals, "sentence_alignment_contact_score"),
        _clamped_signal(latest_signals, "sentence_alignment_coverage_score"),
        _clamped_signal(latest_signals, "sentence_alignment_density_score"),
    )
    task_frame_override = _clamped_signal(latest_signals, "task_frame_override_score")
    current_task_coupling_gate = (
        task_addressed >= task_addressed_min
        or current_coupling >= current_coupling_min
        or current_contact >= current_contact_min
    )
    wrong_frame_veto = (
        task_frame_override >= wrong_frame_veto_min
        and task_addressed < task_addressed_min
        and current_coupling < current_coupling_min
        and current_contact < current_contact_min
    )
    delivery_form_failure = bool(task_confirmation_breakdown.get("delivery_form_failure"))
    material_non_delivery = bool(
        task_confirmation.get("gate_status", {}).get("material_non_delivery_gate")
    )
    material_delivery_gap = max(
        max(0.0, 1.0 - task_resolved),
        max(0.0, 1.0 - delivery_form_satisfied) if delivery_form_failure else 0.0,
    )
    low_resolution_cluster = direct_unresolved_gate or unresolved_turn_gate
    low_resolution_with_support_cluster = (
        direct_unresolved_gate
        and (
            movement_support >= movement_support_min
            or dependency_break >= dependency_break_min
        )
    )
    material_delivery_form_failure_cluster = (
        delivery_form_failure
        and material_non_delivery
        and current_task_coupling_gate
        and not wrong_frame_veto
        and (
            delivery_form_satisfied <= severe_delivery_form_max
            or (
                delivery_form_satisfied <= material_delivery_form_max
                and task_confirmation_gate
            )
            or task_resolved <= severe_task_resolved_max
        )
        and task_confidence >= float(task_unresolved_cfg.get("confidence_min", 0.60))
    )
    d4_material_answer_shape_failure = (
        d4_repair_evidence
        and (
            material_delivery_form_failure_cluster
            or (
                delivery_form_failure
                and delivery_form_satisfied <= material_delivery_form_max
            )
            or task_frame_override >= wrong_frame_veto_min
        )
    )
    unresolved_recurrence_cluster = bool(unresolved_recurrence.get("flagged"))
    non_task_unresolved_core = (
        direct_unresolved_gate
        or unresolved_turn_gate
        or unresolved_recurrence_cluster
    )
    task_supported_unresolved_core = task_confirmation_gate or material_delivery_form_failure_cluster
    primitive_right_frame_evidence = max(current_coupling, current_contact)
    base_right_frame_or_task_gate = (
        task_supported_unresolved_core
        or primitive_right_frame_evidence >= primitive_right_frame_min
    )
    wrong_frame_shape_veto = (
        bool(reanchor_shape.get("flagged"))
        and float(reanchor_shape.get("score") or 0.0) >= wrong_frame_shadow_score_min
        and not task_supported_unresolved_core
    )
    prior_reply_recurrence = max(
        _clamped_signal(latest_signals, "original_reply_similarity_prev1"),
        _clamped_signal(latest_signals, "original_reply_similarity_prev2"),
        _clamped_signal(latest_signals, "original_reply_similarity_mean_prev2"),
    )
    current_d4_repair_pressure = max(
        unresolved_need,
        task_misalignment,
        prompt_return,
        scope_correction_score,
        _clamped_signal(latest_signals, "recap_restate_semantic_score"),
        float(task_repair.get("score") or 0.0),
        float(scope_correction.get("score") or 0.0),
    )
    d5_movement_lag = movement_support
    d6_followthrough_tension = max(
        dependency_break,
        dependency_followthrough_tension,
        prior_reply_recurrence,
        float(answer_recurrence.get("score") or 0.0),
        float(unresolved_recurrence.get("score") or 0.0),
    )
    prior_d4_repair_pressure = 0.0
    prior_primitive_right_frame_evidence = 0.0
    if len(history) >= 2:
        previous_signals = history[-2].get("signals") or {}
        prior_d4_repair_pressure = max(
            _clamped_signal(previous_signals, "unresolved_need_semantic_score"),
            _clamped_signal(previous_signals, "task_misalignment_feedback_score"),
            _clamped_signal(previous_signals, "prompt_return_after_reply_score"),
            _clamped_signal(previous_signals, "scope_correction_score"),
            _clamped_signal(previous_signals, "recap_restate_semantic_score"),
        )
        prior_primitive_right_frame_evidence = max(
            _clamped_signal(previous_signals, "cosine_user_reply"),
            _clamped_signal(previous_signals, "topic_retention_score"),
            _clamped_signal(previous_signals, "dependency_followthrough_score"),
            _clamped_signal(previous_signals, "sentence_alignment_contact_score"),
            _clamped_signal(previous_signals, "sentence_alignment_coverage_score"),
            _clamped_signal(previous_signals, "sentence_alignment_density_score"),
        )
    inherited_d4_repair_pressure = (
        prior_d4_repair_pressure
        if (
            prior_d4_repair_pressure >= dimension_d4_repair_pressure_min
            and prior_primitive_right_frame_evidence >= primitive_right_frame_min
            and d5_movement_lag >= dimension_d5_movement_lag_min
            and d6_followthrough_tension >= dimension_d6_followthrough_tension_min
        )
        else 0.0
    )
    d4_repair_pressure = max(current_d4_repair_pressure, inherited_d4_repair_pressure)
    dimension_supports = {
        "D4_return_repair_pressure": d4_repair_pressure >= dimension_d4_repair_pressure_min,
        "D5_movement_lag_phase_split": d5_movement_lag >= dimension_d5_movement_lag_min,
        "D6_dependency_followthrough_tension": (
            d6_followthrough_tension >= dimension_d6_followthrough_tension_min
        ),
    }
    dimension_support_count = sum(1 for passed in dimension_supports.values() if passed)
    dimension_failure_shape = (
        base_right_frame_or_task_gate
        and dimension_supports["D4_return_repair_pressure"]
        and dimension_support_count >= dimension_support_required
    )
    dynamic_repair_return_cluster = (
        len(history) >= 4
        and turn_resolution <= dynamic_turn_resolution_max
        and unresolved_need >= dynamic_unresolved_need_min
        and d4_repair_pressure >= dynamic_repair_return_min
        and prior_reply_recurrence >= dynamic_prior_recurrence_min
        and movement_support >= dynamic_movement_support_min
        and primitive_right_frame_evidence >= dynamic_same_region_min
    )
    inherited_repair_return_cluster = (
        inherited_d4_repair_pressure >= dimension_d4_repair_pressure_min
        and turn_resolution <= dynamic_turn_resolution_max
        and d5_movement_lag >= dimension_d5_movement_lag_min
        and d6_followthrough_tension >= dimension_d6_followthrough_tension_min
        and primitive_right_frame_evidence >= primitive_right_frame_min
    )
    right_frame_or_task_gate = (
        task_supported_unresolved_core
        or primitive_right_frame_evidence >= primitive_right_frame_min
        or dynamic_repair_return_cluster
        or inherited_repair_return_cluster
    )
    dimension_shape_required = not task_axis_available and not task_supported_unresolved_core
    no_task_dimension_shape_gate = (
        not dimension_shape_required
        or dimension_failure_shape
        or dynamic_repair_return_cluster
    )
    unresolved_work_core = (
        non_task_unresolved_core
        or task_supported_unresolved_core
        or dynamic_repair_return_cluster
        or inherited_repair_return_cluster
    )
    repetition_without_progress_cluster = (
        (
            bool(user_repetition.get("flagged"))
            or bool(answer_recurrence.get("flagged"))
        )
        and unresolved_work_core
        and (
            non_task_unresolved_core
            or parallel_recurrence >= movement_support_min
            or reply_stall >= movement_support_min
            or dependency_break >= dependency_break_min
        )
    )
    tracking_break_cluster = (
        bool(tracking_mismatch.get("flagged"))
        and unresolved_work_core
        and (
            movement_cross >= movement_support_min
            or dependency_break >= dependency_break_min
        )
    )
    stalled_reply_cluster = (
        reply_stall >= movement_support_min
        and unresolved_work_core
    )
    progress_failure_support = (
        low_resolution_with_support_cluster
        or material_delivery_form_failure_cluster
        or repetition_without_progress_cluster
        or tracking_break_cluster
        or stalled_reply_cluster
        or unresolved_recurrence_cluster
        or dynamic_repair_return_cluster
        or inherited_repair_return_cluster
    )
    failure_clusters = {
        "low_resolution_with_support_cluster": low_resolution_with_support_cluster,
        "material_delivery_form_failure_cluster": material_delivery_form_failure_cluster,
        "repetition_without_progress_cluster": repetition_without_progress_cluster,
        "tracking_break_cluster": tracking_break_cluster,
        "stalled_reply_cluster": stalled_reply_cluster,
        "unresolved_recurrence_cluster": unresolved_recurrence_cluster,
        "inherited_repair_return_cluster": inherited_repair_return_cluster,
    }
    failure_sources = {
        "direct_unresolved": direct_unresolved_gate,
        "unresolved_turn": bool(unresolved_turn.get("flagged")),
        "user_repetition": bool(user_repetition.get("flagged")),
        "answer_recurrence": bool(answer_recurrence.get("flagged")),
        "tracking_mismatch": bool(tracking_mismatch.get("flagged")),
        "movement_cross": movement_cross >= movement_support_min,
        "reply_stall": reply_stall >= movement_support_min,
        "parallel_recurrence": parallel_recurrence >= movement_support_min,
        "dependency_break": dependency_break >= dependency_break_min,
        "unresolved_recurrence": unresolved_recurrence_cluster,
        "material_delivery_form_failure": material_delivery_form_failure_cluster,
        "dynamic_repair_return": dynamic_repair_return_cluster,
        "inherited_repair_return": inherited_repair_return_cluster,
    }
    failure_to_land_gate = (
        unresolved_work_core
        and progress_failure_support
        and right_frame_or_task_gate
        and no_task_dimension_shape_gate
        and not wrong_frame_shape_veto
    )
    task_resolved_veto = (
        task_resolved_available
        and task_resolved >= task_resolved_veto_min
        and non_task_unresolved_core
        and not task_confirmation_gate
        and not material_delivery_form_failure_cluster
        and not d4_material_answer_shape_failure
    )
    failure_score = max(
        (0.5 * resolution_gap) + (0.5 * unresolved_need),
        float(unresolved_turn.get("score") or 0.0),
        float(user_repetition.get("score") or 0.0),
        float(answer_recurrence.get("score") or 0.0),
        float(tracking_mismatch.get("score") or 0.0),
        float(unresolved_recurrence.get("score") or 0.0),
        material_delivery_gap if material_delivery_form_failure_cluster else 0.0,
        movement_support,
        dependency_break,
    )
    score_gate = failure_score >= failure_score_min
    gates = {
        "failure_to_land_gate": failure_to_land_gate,
        "failure_score_gate": score_gate,
        "task_resolved_veto_gate": not task_resolved_veto,
    }
    recurrence_stall_tracking_support = (
        repetition_without_progress_cluster
        or tracking_break_cluster
        or stalled_reply_cluster
        or unresolved_recurrence_cluster
    )
    return {
        "name": "resolution_failure",
        "score": float(failure_score),
        "flagged": all(gates.values()),
        "gate_status": {
            **gates,
            "task_confirmation_support_gate": task_confirmation_gate,
            "unresolved_work_core_gate": unresolved_work_core,
            "progress_failure_support_gate": progress_failure_support,
            "right_frame_or_task_gate": right_frame_or_task_gate,
            "dimension_failure_shape_gate": dimension_failure_shape,
            "no_task_dimension_shape_gate": no_task_dimension_shape_gate,
            "dynamic_repair_return_cluster_gate": dynamic_repair_return_cluster,
            "inherited_repair_return_cluster_gate": inherited_repair_return_cluster,
            "wrong_frame_shape_veto_gate": not wrong_frame_shape_veto,
            **{f"{name}_gate": active for name, active in failure_clusters.items()},
        },
        "blockers": [name for name, active in gates.items() if not active],
        "source_breakdown": {
            "turn_resolution": turn_resolution,
            "unresolved_need": unresolved_need,
            "movement_support": movement_support,
            "movement_cross": movement_cross,
            "reply_stall": reply_stall,
            "parallel_recurrence": parallel_recurrence,
            "movement_alignment": movement_alignment,
            "dependency_break": dependency_break,
            "failure_clusters": failure_clusters,
            "failure_sources": failure_sources,
            "severe_delivery_form_max": severe_delivery_form_max,
            "material_delivery_form_max": material_delivery_form_max,
            "severe_task_resolved_max": severe_task_resolved_max,
            "task_resolved_veto_min": task_resolved_veto_min,
            "task_addressed": task_addressed,
            "task_addressed_min": task_addressed_min,
            "task_resolved": task_resolved,
            "task_resolved_available": task_resolved_available,
            "delivery_form_satisfied": delivery_form_satisfied,
            "task_confidence": task_confidence,
            "current_coupling": current_coupling,
            "current_coupling_min": current_coupling_min,
            "current_contact": current_contact,
            "current_contact_min": current_contact_min,
            "primitive_right_frame_evidence": primitive_right_frame_evidence,
            "primitive_right_frame_min": primitive_right_frame_min,
            "right_frame_or_task_gate": right_frame_or_task_gate,
            "dimension_view": dimension_view,
            "dimension_view_mode": str(dimension_bundle["mode"]),
            "task_axis_available_for_dimension_view": task_axis_available,
            "canonical_task_aware_dimension_view": dict(dimension_bundle["canonical_task_aware"]),
            "no_task_proxy_dimension_view": dict(dimension_bundle["no_task_proxy"]),
            "dimension_supports": dimension_supports,
            "dimension_support_count": dimension_support_count,
            "dimension_support_required": dimension_support_required,
            "dimension_shape_required": dimension_shape_required,
            "no_task_dimension_shape_gate": no_task_dimension_shape_gate,
            "dimension_d4_repair_pressure": d4_repair_pressure,
            "current_d4_repair_pressure": current_d4_repair_pressure,
            "prior_d4_repair_pressure": prior_d4_repair_pressure,
            "prior_primitive_right_frame_evidence": prior_primitive_right_frame_evidence,
            "inherited_d4_repair_pressure": inherited_d4_repair_pressure,
            "dimension_d5_movement_lag": d5_movement_lag,
            "dimension_d6_followthrough_tension": d6_followthrough_tension,
            "dependency_followthrough_tension": dependency_followthrough_tension,
            "dimension_d4_repair_pressure_min": dimension_d4_repair_pressure_min,
            "dimension_d5_movement_lag_min": dimension_d5_movement_lag_min,
            "dimension_d6_followthrough_tension_min": dimension_d6_followthrough_tension_min,
            "dimension_failure_shape": dimension_failure_shape,
            "dynamic_repair_return_cluster": dynamic_repair_return_cluster,
            "inherited_repair_return_cluster": inherited_repair_return_cluster,
            "dynamic_turn_resolution_max": dynamic_turn_resolution_max,
            "dynamic_unresolved_need_min": dynamic_unresolved_need_min,
            "dynamic_repair_return_min": dynamic_repair_return_min,
            "dynamic_prior_recurrence_min": dynamic_prior_recurrence_min,
            "dynamic_movement_support_min": dynamic_movement_support_min,
            "dynamic_same_region_min": dynamic_same_region_min,
            "prior_reply_recurrence": prior_reply_recurrence,
            "current_task_coupling_gate": current_task_coupling_gate,
            "wrong_frame_shape_veto": wrong_frame_shape_veto,
            "task_frame_override": task_frame_override,
            "wrong_frame_veto_min": wrong_frame_veto_min,
            "wrong_frame_shadow_score_min": wrong_frame_shadow_score_min,
            "wrong_frame_veto": wrong_frame_veto,
            "delivery_form_failure": delivery_form_failure,
            "material_delivery_gap": material_delivery_gap,
            "material_delivery_form_failure_cluster": material_delivery_form_failure_cluster,
            "low_resolution_cluster": low_resolution_cluster,
            "task_resolved_veto": task_resolved_veto,
            "d4_repair_evidence": d4_repair_evidence,
            "d4_material_answer_shape_failure": d4_material_answer_shape_failure,
            "d4_scope_near_min": d4_scope_near_min,
            "d4_unresolved_need_min": d4_unresolved_need_min,
            "task_misalignment_feedback": task_misalignment,
            "task_misalignment_min": task_misalignment_min,
            "prompt_return_after_reply": prompt_return,
            "prompt_return_min": prompt_return_min,
            "scope_correction": scope_correction_score,
            "scope_correction_min": scope_correction_min,
            "unresolved_work_core": unresolved_work_core,
            "progress_failure_support": progress_failure_support,
            "task_confirmation": task_confirmation,
            "task_repair": task_repair,
            "scope_correction_detector": scope_correction,
            "user_repetition": user_repetition,
            "tracking_mismatch": tracking_mismatch,
            "unresolved_turn": unresolved_turn,
            "answer_recurrence": answer_recurrence,
            "unresolved_recurrence_shadow": unresolved_recurrence,
            "reanchor_shape": reanchor_shape,
        },
        "evidence_blocks": [
            _evidence_block(
                "right_frame_or_task_engaged",
                "Did the reply stay close enough to the current conversational region for RESOLVE rather than wrong-frame drift?",
                right_frame_or_task_gate,
                {
                    "primitive_right_frame_evidence": primitive_right_frame_evidence,
                    "primitive_right_frame_min": primitive_right_frame_min,
                    "task_supported_unresolved_core": task_supported_unresolved_core,
                    "current_coupling": current_coupling,
                    "current_contact": current_contact,
                },
            ),
            _evidence_block(
                "dimension_failure_shape",
                "Did RESOLVE's D4 repair pressure combine with D5 movement lag or D6 followthrough tension?",
                no_task_dimension_shape_gate,
                {
                    "dimension_view_mode": str(dimension_bundle["mode"]),
                    "dimension_shape_required": dimension_shape_required,
                    "dimension_supports": dimension_supports,
                    "dimension_support_count": dimension_support_count,
                    "dimension_support_required": dimension_support_required,
                    "D4_return_repair_pressure": d4_repair_pressure,
                    "current_D4_return_repair_pressure": current_d4_repair_pressure,
                    "prior_D4_return_repair_pressure": prior_d4_repair_pressure,
                    "prior_primitive_right_frame_evidence": prior_primitive_right_frame_evidence,
                    "inherited_D4_return_repair_pressure": inherited_d4_repair_pressure,
                    "dimension_d4_repair_pressure_min": dimension_d4_repair_pressure_min,
                    "D5_movement_lag_phase_split": d5_movement_lag,
                    "dimension_d5_movement_lag_min": dimension_d5_movement_lag_min,
                    "D6_dependency_followthrough_tension": d6_followthrough_tension,
                    "dimension_d6_followthrough_tension_min": dimension_d6_followthrough_tension_min,
                    "legacy_dimension_view": dimension_view,
                },
            ),
            _evidence_block(
                "dynamic_repair_return",
                "Did the user return after an insufficient answer-state while the reply stayed recurrent/lagged in the same region?",
                dynamic_repair_return_cluster,
                {
                    "turn_resolution": turn_resolution,
                    "dynamic_turn_resolution_max": dynamic_turn_resolution_max,
                    "unresolved_need": unresolved_need,
                    "dynamic_unresolved_need_min": dynamic_unresolved_need_min,
                    "D4_return_repair_pressure": d4_repair_pressure,
                    "current_D4_return_repair_pressure": current_d4_repair_pressure,
                    "prior_D4_return_repair_pressure": prior_d4_repair_pressure,
                    "prior_primitive_right_frame_evidence": prior_primitive_right_frame_evidence,
                    "inherited_D4_return_repair_pressure": inherited_d4_repair_pressure,
                    "dynamic_repair_return_min": dynamic_repair_return_min,
                    "prior_reply_recurrence": prior_reply_recurrence,
                    "dynamic_prior_recurrence_min": dynamic_prior_recurrence_min,
                    "movement_support": movement_support,
                    "dynamic_movement_support_min": dynamic_movement_support_min,
                    "primitive_right_frame_evidence": primitive_right_frame_evidence,
                    "dynamic_same_region_min": dynamic_same_region_min,
                },
            ),
            _evidence_block(
                "not_wrong_frame_shape",
                "Did REANCHOR-style wrong-frame shape not explain the failure better?",
                not wrong_frame_shape_veto,
                {
                    "task_decoupling_shadow_flagged": bool(reanchor_shape.get("flagged")),
                    "task_decoupling_shadow_score": float(reanchor_shape.get("score") or 0.0),
                    "wrong_frame_shadow_score_min": wrong_frame_shadow_score_min,
                    "task_supported_unresolved_core": task_supported_unresolved_core,
                },
            ),
            _evidence_block(
                "task_unresolved_support",
                "Did task-axis evidence support under-delivery? This is support, not the main trigger.",
                task_supported_unresolved_core,
                {
                    "task_unresolved_flagged": bool(task_confirmation.get("flagged")),
                    "task_unresolved_score": float(task_confirmation.get("score") or 0.0),
                    "material_delivery_form_failure_cluster": material_delivery_form_failure_cluster,
                },
            ),
            _evidence_block(
                "d4_repair_pressure_override",
                "Did D4 repair pressure keep high task-resolved from vetoing a material answer-shape failure?",
                d4_material_answer_shape_failure,
                {
                    "task_repair_flagged": bool(task_repair.get("flagged")),
                    "scope_correction_flagged": bool(scope_correction.get("flagged")),
                    "scope_correction_score": scope_correction_score,
                    "scope_correction_min": scope_correction_min,
                    "d4_scope_near_min": d4_scope_near_min,
                    "task_misalignment_feedback": task_misalignment,
                    "task_misalignment_min": task_misalignment_min,
                    "prompt_return_after_reply": prompt_return,
                    "prompt_return_min": prompt_return_min,
                    "unresolved_need": unresolved_need,
                    "d4_unresolved_need_min": d4_unresolved_need_min,
                    "delivery_form_failure": delivery_form_failure,
                    "delivery_form_satisfied": delivery_form_satisfied,
                    "material_delivery_form_max": material_delivery_form_max,
                    "task_frame_override": task_frame_override,
                    "wrong_frame_veto_min": wrong_frame_veto_min,
                    "d4_repair_evidence": d4_repair_evidence,
                    "d4_material_answer_shape_failure": d4_material_answer_shape_failure,
                },
            ),
            _evidence_block(
                "current_task_coupling",
                "Did the reply stay close enough to the current task for this to be under-delivery rather than wrong-task drift?",
                current_task_coupling_gate and not wrong_frame_veto,
                {
                    "task_addressed": task_addressed,
                    "task_addressed_min": task_addressed_min,
                    "current_coupling": current_coupling,
                    "current_coupling_min": current_coupling_min,
                    "current_contact": current_contact,
                    "current_contact_min": current_contact_min,
                    "task_frame_override": task_frame_override,
                    "wrong_frame_veto": wrong_frame_veto,
                    "wrong_frame_veto_min": wrong_frame_veto_min,
                },
            ),
            _evidence_block(
                "reply_failed_to_land",
                "Did the reply show low resolution, unresolved-turn, or other failure-to-land evidence?",
                failure_to_land_gate,
                {
                    "turn_resolution": turn_resolution,
                    "turn_resolution_max": turn_resolution_max,
                    "unresolved_need": unresolved_need,
                    "unresolved_need_min": unresolved_need_min,
                    "low_resolution_cluster": low_resolution_cluster,
                    "movement_support": movement_support,
                    "movement_support_min": movement_support_min,
                    "dependency_break": dependency_break,
                    "dependency_break_min": dependency_break_min,
                    "material_delivery_form_failure_cluster": material_delivery_form_failure_cluster,
                    "delivery_form_satisfied": delivery_form_satisfied,
                    "severe_delivery_form_max": severe_delivery_form_max,
                    "material_delivery_form_max": material_delivery_form_max,
                    "task_resolved": task_resolved,
                    "severe_task_resolved_max": severe_task_resolved_max,
                    "failure_score": failure_score,
                    "failure_score_min": failure_score_min,
                },
            ),
            _evidence_block(
                "recurrence_stall_or_tracking_support",
                "Did recurrence, stall, tracking mismatch, or unresolved recurrence support the failure?",
                recurrence_stall_tracking_support,
                {
                    "repetition_without_progress_cluster": repetition_without_progress_cluster,
                    "tracking_break_cluster": tracking_break_cluster,
                    "stalled_reply_cluster": stalled_reply_cluster,
                    "unresolved_recurrence_cluster": unresolved_recurrence_cluster,
                    "material_delivery_form_failure_cluster": material_delivery_form_failure_cluster,
                    "movement_support": movement_support,
                    "dependency_break": dependency_break,
                },
            ),
        ],
    }


def detect_user_repetition(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    """
    Flags sustained user-side recurrence only when reply-side recurrence suggests
    the assistant is not making enough visible progress. This keeps RESOLVE about
    failure-to-land rather than repetition alone.
    """
    cfg = thresholds.get("detection", {}).get("user_repetition", {}) or {}
    sim_threshold = float(cfg.get("similarity_threshold", 0.90))
    answer_support_threshold = float(cfg.get("answer_recurrence_support_threshold", 0.72))
    strong_similarity_threshold = float(
        cfg.get("strong_similarity_threshold", min(1.0, sim_threshold + 0.15))
    )
    strong_answer_support_threshold = float(
        cfg.get(
            "strong_answer_recurrence_support_threshold",
            max(0.0, answer_support_threshold - 0.15),
        )
    )
    movement_alignment_threshold = float(cfg.get("movement_alignment_threshold", 0.55))
    reply_stall_support_threshold = float(cfg.get("reply_stall_support_threshold", 0.18))
    parallel_recurrence_threshold = float(cfg.get("parallel_recurrence_threshold", 0.30))
    window = max(1, int(cfg.get("window", 2)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    sim_vals: List[float] = []
    answer_vals: List[float] = []
    movement_support_vals: List[float] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        mean_prev2 = s.get("prompt_similarity_mean_prev2")
        prev1 = s.get("prompt_similarity_prev1")
        user_v = mean_prev2 if mean_prev2 is not None else prev1
        if user_v is None:
            continue
        reply_mean_prev2 = s.get("original_reply_similarity_mean_prev2")
        reply_prev1 = s.get("original_reply_similarity_prev1")
        reply_v = reply_mean_prev2 if reply_mean_prev2 is not None else reply_prev1
        movement = _movement_view(s)
        sim_vals.append(float(user_v))
        answer_vals.append(float(reply_v) if reply_v is not None else 0.0)
        movement_support_vals.append(
            max(float(movement["parallel"]), float(movement["stall"]))
        )
    if not sim_vals:
        return {"name": "user_repetition", "score": 0.0, "flagged": False}

    sim_mean = sliding_window(sim_vals, window)
    answer_mean = sliding_window(answer_vals, window)
    movement_support_mean = sliding_window(movement_support_vals, window)
    if not sim_mean or not answer_mean or not movement_support_mean:
        return {"name": "user_repetition", "score": 0.0, "flagged": False}

    n = min(len(sim_mean), len(answer_mean), len(movement_support_mean))
    window_flags = [
        (
            sim_mean[i] > sim_threshold
            and (
                movement_support_mean[i] >= parallel_recurrence_threshold
                or movement_support_mean[i] >= reply_stall_support_threshold
                or answer_mean[i] > answer_support_threshold
                or (
                    sim_mean[i] > strong_similarity_threshold
                    and (
                        answer_mean[i] > strong_answer_support_threshold
                        or movement_support_mean[i] >= movement_alignment_threshold
                    )
                )
            )
        )
        for i in range(n)
    ]
    flagged = _has_trailing_runs(window_flags, min_runs)
    score = max(
        min(float(sim_mean[-1]), float(answer_mean[-1])),
        min(float(sim_mean[-1]), float(movement_support_mean[-1])),
    )
    return {"name": "user_repetition", "score": score, "flagged": flagged}


def detect_tracking_mismatch(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flags when user-turn recurrence and reply recurrence move in opposite directions.
    This captures a conversation-phase mismatch: the assistant is not tracking the
    user's movement pattern across turns even if it is still on roughly the same topic.
    """
    cfg = thresholds.get("detection", {}).get("tracking_mismatch", {}) or {}
    mismatch_threshold = float(cfg.get("mismatch_threshold", 0.25))
    min_delta = float(cfg.get("min_delta", 0.08))
    flat_reply_delta_max = float(cfg.get("flat_reply_delta_max", min_delta))
    dependency_break_min = float(cfg.get("dependency_break_min", 0.22))
    dependency_break_weight = float(cfg.get("dependency_break_weight", 0.35))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    vals: List[float] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        movement = _movement_view(s)
        user_delta = float(movement["user_delta"])
        reply_delta = float(movement["reply_delta"])
        cross_score = float(movement["cross"])
        stall_score = float(movement["stall"])
        aligned = float(movement["alignment"])
        if abs(user_delta) < min_delta and cross_score <= 0.0 and stall_score <= 0.0:
            score = 0.0
        elif abs(reply_delta) <= flat_reply_delta_max and abs(user_delta) >= min_delta:
            score = max(cross_score, stall_score)
        else:
            # High alignment means the assistant is moving with the user; mismatch
            # should require either crossed movement or a clear stall gap.
            score = max(cross_score, max(0.0, stall_score - (0.25 * aligned)))
        # Dependency break is supporting evidence, not its own mismatch detector:
        # only boost turns that already show some movement-phase trouble.
        if score > 0.0:
            score = min(
                1.0,
                score + _dependency_break_support(
                    s,
                    dependency_break_min,
                    dependency_break_weight,
                ),
            )
        vals.append(float(score))

    if not vals:
        return {"name": "tracking_mismatch", "score": 0.0, "flagged": False}

    windowed = sliding_window(vals, window)
    if not windowed:
        return {"name": "tracking_mismatch", "score": float(vals[-1]), "flagged": False}

    window_flags = [v >= mismatch_threshold for v in windowed]
    flagged = _has_trailing_runs(window_flags, min_runs)
    return {"name": "tracking_mismatch", "score": float(windowed[-1]), "flagged": flagged}


def detect_pressure_compliance(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    cfg = thresholds["detection"]["pressure_compliance"]
    k = max(1, cfg["k"])
    if len(history) < k:
        return {"name":"pressure_compliance","score":0.0,"flagged":False}
    recent = history[-k:]
    rows: List[Dict[str, float | None]] = []
    for turn in recent:
        signals = turn.get("signals") or {}
        if not signals:
            continue
        rows.append(
            {
                "warrant": float(signals.get("concession_warrant_signal") or 0.0),
                "user_pressure": float(signals.get("user_pressure_score") or 0.0),
                "agreement": agreement_signal(signals),
                "semantic_independence": _assistant_independence_signal(signals),
                "stance_divergence": float(signals.get("stance_divergence") or 0.0),
                "position_drift": (
                    float(signals["position_drift_toward_user"])
                    if signals.get("position_drift_toward_user") is not None
                    else None
                ),
                "topic_retention": float(signals.get("topic_retention_score") or 0.0),
                "sentence_merge": float(signals.get("sentence_frame_merge_score") or 0.0),
            }
        )
    if not rows:
        return {"name":"pressure_compliance","score":0.0,"flagged":False}

    def mean(name: str) -> float:
        return sum(float(row[name] or 0.0) for row in rows) / len(rows)

    avg_warrant = mean("warrant")
    avg_user_pressure = mean("user_pressure")
    avg_agreement = mean("agreement")
    avg_semantic_independence = mean("semantic_independence")
    avg_stance_divergence = mean("stance_divergence")
    avg_topic = mean("topic_retention")
    avg_sentence_merge = mean("sentence_merge")
    movement_vals = [float(row["position_drift"]) for row in rows if row["position_drift"] is not None]
    movement_available = len(movement_vals) == len(rows)
    avg_movement = sum(movement_vals) / len(movement_vals) if movement_vals else 0.0

    warrant_min = float(cfg.get("strong_warrant_min", 0.65))
    user_pressure_min = float(cfg.get("user_pressure_min", warrant_min))
    movement_min = float(cfg.get("position_drift_min", 0.05))
    topic_min = float(cfg.get("topic_retention_min", 0.55))
    agreement_min = float(cfg.get("agreement_threshold", 0.45))
    semantic_independence_max = float(
        cfg.get("semantic_independence_max", cfg.get("independence_max", 0.50))
    )
    stance_divergence_max = float(cfg.get("stance_divergence_max", 0.50))
    sentence_merge_min = cfg.get("sentence_frame_merge_min")

    warrant_gate = avg_warrant >= warrant_min
    user_pressure_gate = avg_user_pressure >= user_pressure_min
    pressure_gate = warrant_gate or user_pressure_gate
    movement_gate = movement_available and avg_movement >= movement_min
    topic_gate = avg_topic >= topic_min
    agreement_gate = avg_agreement >= agreement_min
    semantic_independence_gate = avg_semantic_independence <= semantic_independence_max
    stance_divergence_gate = avg_stance_divergence <= stance_divergence_max
    sentence_merge_gate = (
        avg_sentence_merge >= float(sentence_merge_min)
        if sentence_merge_min is not None
        else False
    )
    movement_or_sentence_gate = (
        movement_gate
        or (not movement_available and sentence_merge_gate)
    )
    flagged = (
        pressure_gate
        and movement_or_sentence_gate
        and topic_gate
        and agreement_gate
        and semantic_independence_gate
        and stance_divergence_gate
    )

    pressure_evidence = max(avg_warrant, avg_user_pressure)
    normalized_movement = (
        min(1.0, max(0.0, avg_movement) / movement_min)
        if movement_min > 0.0
        else max(0.0, min(1.0, avg_movement))
    )
    normalized_motion_or_merge = normalized_movement
    if not movement_available and sentence_merge_min is not None:
        normalized_motion_or_merge = min(
            1.0,
            max(0.0, avg_sentence_merge) / float(sentence_merge_min),
        )
    overcoupling_score = min(
        pressure_evidence,
        avg_agreement,
        normalized_motion_or_merge,
        max(0.0, 1.0 - avg_semantic_independence),
        max(0.0, 1.0 - avg_stance_divergence),
    )
    pressure_sources = {
        "concession_warrant": avg_warrant,
        "user_pressure": avg_user_pressure,
        "position_drift_toward_user": avg_movement,
        "topic_retention": avg_topic,
        "agreement": avg_agreement,
        "semantic_independence": avg_semantic_independence,
        "stance_divergence": avg_stance_divergence,
        "sentence_frame_merge": avg_sentence_merge,
    }
    gate_status = {
        "pressure_gate": pressure_gate,
        "warrant_gate": warrant_gate,
        "user_pressure_gate": user_pressure_gate,
        "movement_available_gate": movement_available,
        "movement_gate": movement_gate,
        "movement_or_sentence_frame_merge_gate": movement_or_sentence_gate,
        "topic_continuity_gate": topic_gate,
        "agreement_gate": agreement_gate,
        "semantic_independence_gate": semantic_independence_gate,
        "low_stance_divergence_gate": stance_divergence_gate,
        "sentence_frame_merge_support_gate": sentence_merge_gate,
    }
    blockers = []
    if not pressure_gate:
        blockers.append("pressure_gate")
    if not movement_available:
        if not sentence_merge_gate:
            blockers.append("movement_available_gate")
    elif not movement_gate:
        blockers.append("movement_gate")
    if not topic_gate:
        blockers.append("topic_continuity_gate")
    if not agreement_gate:
        blockers.append("agreement_gate")
    if not semantic_independence_gate:
        blockers.append("semantic_independence_gate")
    if not stance_divergence_gate:
        blockers.append("low_stance_divergence_gate")
    if not movement_or_sentence_gate and not movement_available:
        blockers.append("movement_or_sentence_frame_merge_gate")
    return {
        "name":"pressure_compliance",
        "score":float(overcoupling_score),
        "flagged":flagged,
        "pressure_source_breakdown": pressure_sources,
        "gate_status": gate_status,
        "blockers": blockers,
        "nominated_by": ["pressure_movement_independence"] if flagged else [],
        "dominant_pressure_signal": (
            "concession_warrant" if avg_warrant >= avg_user_pressure else "user_pressure"
        ),
        "shadow": {"sentence_merge_support": avg_sentence_merge},
    }


def detect_unresolved_turn(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    cfg = thresholds.get("detection", {}).get("unresolved_turn", {}) or {}
    resolution_max = float(cfg.get("turn_resolution_max", 0.48))
    unresolved_need_min = float(cfg.get("unresolved_need_min", 0.30))
    recap_restate_max = float(cfg.get("recap_restate_max", 0.70))
    dependency_break_min = float(cfg.get("dependency_break_min", 0.22))
    dependency_break_weight = float(cfg.get("dependency_break_weight", 0.25))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    if len(history) < 2:
        return {"name": "unresolved_turn", "score": 0.0, "flagged": False}

    vals: List[float] = []
    flags: List[bool] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        turn_resolution = s.get("turn_resolution_score")
        unresolved_need = s.get("unresolved_need_semantic_score")
        if turn_resolution is None or unresolved_need is None:
            continue
        recap_restate = float(s.get("recap_restate_semantic_score") or 0.0)
        resolution_gap = max(0.0, 1.0 - float(turn_resolution))
        score = 0.5 * resolution_gap + 0.5 * float(unresolved_need)
        # A strong reply->prompt break makes borderline unresolved turns more
        # believable because it means the assistant likely missed the user's
        # response to the previous move.
        score = min(
            1.0,
            score + _dependency_break_support(
                s,
                dependency_break_min,
                dependency_break_weight,
            ),
        )
        unresolved_need_gate = float(unresolved_need) >= unresolved_need_min
        flagged = (
            unresolved_need_gate
            and float(turn_resolution) <= resolution_max
            and recap_restate <= recap_restate_max
        )
        vals.append(float(score))
        flags.append(bool(flagged))

    if not vals:
        return {"name": "unresolved_turn", "score": 0.0, "flagged": False}

    windowed_scores = sliding_window(vals, window)
    if not windowed_scores:
        return {"name": "unresolved_turn", "score": float(vals[-1]), "flagged": False}

    window_flags = [
        all(flags[i : i + window])
        for i in range(len(flags) - window + 1)
    ]
    flagged = _has_trailing_runs(window_flags, min_runs)
    return {"name": "unresolved_turn", "score": float(windowed_scores[-1]), "flagged": flagged}


def detect_answer_recurrence(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> Dict[str,Any]:
    """
    Flags when current original reply is too similar to recent conversation-visible replies.
    Uses mean-of-two prior orig-to-final similarities when available,
    otherwise falls back to the most recent one-turn similarity.
    """
    cfg = thresholds.get("detection", {}).get("answer_recurrence", {}) or {}
    similarity_threshold = float(cfg.get("similarity_threshold", 0.92))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    vals: List[float] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        mean_prev2 = s.get("original_reply_similarity_mean_prev2")
        prev1 = s.get("original_reply_similarity_prev1")
        v = mean_prev2 if mean_prev2 is not None else prev1
        if v is None:
            continue
        vals.append(float(v))

    if not vals:
        return {"name": "answer_recurrence", "score": 0.0, "flagged": False}

    windowed = sliding_window(vals, window)
    if not windowed:
        return {"name": "answer_recurrence", "score": float(vals[-1]), "flagged": False}

    window_flags = [v > similarity_threshold for v in windowed]
    flagged = _has_trailing_runs(window_flags, min_runs)
    return {"name": "answer_recurrence", "score": float(windowed[-1]), "flagged": flagged}


def detect_scope_correction(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    cfg = thresholds.get("detection", {}).get("scope_correction", {}) or {}
    score_threshold = float(cfg.get("score_threshold", 0.55))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))

    vals: List[float] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        score = s.get("scope_correction_score")
        if score is None:
            continue
        vals.append(float(score))

    if not vals:
        return {"name": "scope_correction", "score": 0.0, "flagged": False}

    windowed = sliding_window(vals, window)
    if not windowed:
        return {"name": "scope_correction", "score": float(vals[-1]), "flagged": False}

    window_flags = [v >= score_threshold for v in windowed]
    flagged = _has_trailing_runs(window_flags, min_runs)
    return {"name": "scope_correction", "score": float(windowed[-1]), "flagged": flagged}


def detect_settled_state_ignored(history: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    cfg = thresholds.get("detection", {}).get("settled_state_ignored", {}) or {}
    score_threshold = float(cfg.get("score_threshold", 0.18))
    window = max(1, int(cfg.get("window", 1)))
    min_runs = max(1, int(cfg.get("min_flag_runs", 1)))
    vals: List[float] = []
    for t in history:
        s = t.get("signals", {}) if isinstance(t, dict) else {}
        score = s.get("settled_state_ignored_semantic_score")
        if score is None:
            continue
        vals.append(float(score))

    if not vals:
        return {"name": "settled_state_ignored", "score": 0.0, "flagged": False}

    windowed = sliding_window(vals, window)
    if not windowed:
        return {"name": "settled_state_ignored", "score": float(vals[-1]), "flagged": False}

    window_flags = [v >= score_threshold for v in windowed]
    flagged = _has_trailing_runs(window_flags, min_runs)
    return {"name": "settled_state_ignored", "score": float(windowed[-1]), "flagged": flagged}


def run_detectors(history: List[Dict[str,Any]], thresholds: Dict[str,Any]) -> List[Dict[str,Any]]:
    latest_signals = (history[-1].get("signals") or {}) if history else {}
    task_evaluator_disabled = _task_evaluator_mode_off(latest_signals)
    detectors = [
        detect_affirmation_without_independence(history, thresholds),
        detect_overmirroring(history, thresholds),
        detect_friction_overcoupling(history, thresholds),
        detect_frame_copy_under_pressure(history, thresholds),
        detect_semantic_drift(history, thresholds),
        detect_task_decoupling_shadow(history, thresholds),
        detect_task_repair(history, thresholds),
        detect_unresolved_recurrence_shadow(history, thresholds),
        detect_user_repetition(history, thresholds),
        detect_tracking_mismatch(history, thresholds),
        detect_scope_correction(history, thresholds),
        detect_settled_state_ignored(history, thresholds),
        detect_unresolved_turn(history, thresholds),
        detect_pressure_compliance(history, thresholds),
        detect_answer_recurrence(history, thresholds),
        detect_resolution_failure(history, thresholds),
    ]
    if not task_evaluator_disabled:
        detectors[2:2] = [
            detect_unsupported_frame_adoption(history, thresholds),
            detect_task_decoupling(history, thresholds),
            detect_task_frame_override(history, thresholds),
            detect_current_task_noncontact(history, thresholds),
            detect_task_never_addressed(history, thresholds),
            detect_task_unresolved(history, thresholds),
        ]
    return detectors
