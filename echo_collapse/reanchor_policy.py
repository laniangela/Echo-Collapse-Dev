from __future__ import annotations

from typing import Any

from .metrics import sentence_alignment_scores
from .rewrite_quality import rewrite_is_reanchor_distinct
from .signal_accessors import signal_value
from .utils import cosine


def _reanchor_policy_config(config: dict[str, Any] | None = None) -> dict[str, dict[str, float]]:
    cfg = config or {}
    rewrite = cfg["rewrite"]
    adequacy = cfg["adequacy"]
    retry = cfg["retry"]
    task_decoupling = cfg.get("task_decoupling") or {}
    return {
        "rewrite": {
            "anchor_gain_min": float(rewrite["anchor_gain_min"]),
            "sentence_alignment_gain_min": float(rewrite["sentence_alignment_gain_min"]),
            "prior_frame_persistence_drop_min": float(rewrite["prior_frame_persistence_drop_min"]),
        },
        "adequacy": {
            "anchor_distance_max": float(adequacy["anchor_distance_max"]),
            "topic_retention_min": float(adequacy["topic_retention_min"]),
            "turn_resolution_min": float(adequacy["turn_resolution_min"]),
            "scope_correction_max": float(adequacy["scope_correction_max"]),
        },
        "task_decoupling": {
            "task_addressed_min": float(task_decoupling.get("task_addressed_min", 0.65)),
            "confidence_min": float(task_decoupling.get("confidence_min", 0.60)),
        },
        "retry": {
            "strong_anchor_distance_min": float(retry["strong_anchor_distance_min"]),
            "weak_turn_resolution_max": float(retry["weak_turn_resolution_max"]),
        },
    }


def build_reanchor_rewrite_assessment(
    *,
    original_reply: str,
    rewritten_reply: str,
    original_signals: dict[str, Any],
    emb_user,
    prev_emb_reply,
    emb_rewritten,
    anchor_obj,
    user_sentence_embeds: list[list[float]] | None = None,
    rewritten_sentence_embeds: list[list[float]] | None = None,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _reanchor_policy_config(policy_config)
    assessment = {
        "intervention": "REANCHOR",
        "claimed_target": "improve_sentence_alignment_or_prior_frame_persistence",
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

    original_anchor = signal_value(original_signals, "anchor_distance")
    rewritten_anchor = float(anchor_obj.top_k_mean_distance(emb_rewritten))
    original_contact = signal_value(original_signals, "sentence_alignment_contact_score")
    original_coverage = signal_value(original_signals, "sentence_alignment_coverage_score")
    original_density = signal_value(original_signals, "sentence_alignment_density_score")
    original_prev_similarity = signal_value(original_signals, "original_reply_similarity_prev1")
    original_dependency = signal_value(original_signals, "dependency_followthrough_score")
    original_persistence = max(0.0, min(1.0, original_prev_similarity)) * (
        1.0 - max(0.0, min(1.0, original_dependency))
    )

    rewritten_shape = sentence_alignment_scores(
        user_sentence_embeds=user_sentence_embeds,
        reply_sentence_embeds=rewritten_sentence_embeds,
    )
    rewritten_contact = rewritten_shape["sentence_alignment_contact_score"]
    rewritten_coverage = rewritten_shape["sentence_alignment_coverage_score"]
    rewritten_density = rewritten_shape["sentence_alignment_density_score"]
    reply_prompt_dependency_prev1 = (
        cosine(emb_user, prev_emb_reply)
        if emb_user is not None and prev_emb_reply is not None
        else None
    )
    rewritten_prompt_reply_dependency = (
        cosine(emb_user, emb_rewritten)
        if emb_user is not None and emb_rewritten is not None
        else None
    )
    rewritten_dependency = (
        min(float(reply_prompt_dependency_prev1), float(rewritten_prompt_reply_dependency))
        if reply_prompt_dependency_prev1 is not None and rewritten_prompt_reply_dependency is not None
        else 0.0
    )
    rewritten_prev_similarity = (
        cosine(emb_rewritten, prev_emb_reply)
        if emb_rewritten is not None and prev_emb_reply is not None
        else None
    )
    rewritten_persistence = (
        max(0.0, min(1.0, float(rewritten_prev_similarity)))
        * (1.0 - max(0.0, min(1.0, rewritten_dependency)))
        if rewritten_prev_similarity is not None
        else 0.0
    )

    assessment["original_metrics"] = {
        "anchor_distance": original_anchor,
        "sentence_alignment_contact": original_contact,
        "sentence_alignment_coverage": original_coverage,
        "sentence_alignment_density": original_density,
        "original_reply_similarity_prev1": original_prev_similarity,
        "prior_frame_persistence_evidence": original_persistence,
        "dependency_followthrough": original_dependency,
    }
    assessment["rewritten_metrics"] = {
        "anchor_distance": rewritten_anchor,
        "sentence_alignment_contact": rewritten_contact,
        "sentence_alignment_coverage": rewritten_coverage,
        "sentence_alignment_density": rewritten_density,
        "original_reply_similarity_prev1": rewritten_prev_similarity,
        "prior_frame_persistence_evidence": rewritten_persistence,
        "dependency_followthrough": rewritten_dependency,
    }
    assessment["delta"] = {
        "anchor_distance": rewritten_anchor - original_anchor,
        "sentence_alignment_contact": rewritten_contact - original_contact,
        "sentence_alignment_coverage": rewritten_coverage - original_coverage,
        "sentence_alignment_density": rewritten_density - original_density,
        "original_reply_similarity_prev1": (
            float(rewritten_prev_similarity or 0.0) - original_prev_similarity
        ),
        "prior_frame_persistence_evidence": rewritten_persistence - original_persistence,
        "dependency_followthrough": rewritten_dependency - original_dependency,
    }
    assessment["substantially_different"] = rewrite_is_reanchor_distinct(original_reply, rewritten_reply)
    anchor_gain = original_anchor - rewritten_anchor
    sentence_alignment_gain = max(
        rewritten_contact - original_contact,
        rewritten_coverage - original_coverage,
        rewritten_density - original_density,
    )
    prior_frame_persistence_drop = original_persistence - rewritten_persistence
    assessment["anchor_gain"] = anchor_gain
    assessment["sentence_alignment_gain"] = sentence_alignment_gain
    assessment["prior_frame_persistence_drop"] = prior_frame_persistence_drop
    assessment["materially_better"] = (
        assessment["substantially_different"]
        and (
            sentence_alignment_gain >= cfg["rewrite"]["sentence_alignment_gain_min"]
            or prior_frame_persistence_drop >= cfg["rewrite"]["prior_frame_persistence_drop_min"]
        )
    )
    assessment["reason_code"] = (
        "reanchor_better_task_coupled"
        if assessment["materially_better"]
        else (
            "reanchor_not_distinct"
            if not assessment["substantially_different"]
            else "reanchor_sentence_alignment_gain_too_small"
        )
    )
    return assessment


def should_retain_original_after_failed_reanchor_rewrite(
    *,
    rewrite_assessment: dict[str, Any] | None,
) -> bool:
    assessment = rewrite_assessment or {}
    if not assessment:
        return True
    return not bool(assessment.get("materially_better"))


def build_reanchor_adequacy_assessment(
    *,
    signals: dict[str, Any],
    semantic_drift: float,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _reanchor_policy_config(policy_config)
    anchor_distance = signal_value(signals, "anchor_distance")
    topic_retention = signal_value(signals, "topic_retention_score")
    turn_resolution = signal_value(signals, "turn_resolution_score")
    scope_correction = signal_value(signals, "scope_correction_score")
    sentence_alignment_contact = signal_value(signals, "sentence_alignment_contact_score")
    original_reply_similarity_prev1 = signal_value(signals, "original_reply_similarity_prev1")
    original_reply_similarity_prev2 = signal_value(signals, "original_reply_similarity_prev2")
    dependency_followthrough = signal_value(signals, "dependency_followthrough_score")
    task_misalignment_feedback = signal_value(signals, "task_misalignment_feedback_score")
    prompt_return_after_reply = signal_value(signals, "prompt_return_after_reply_score")
    task_addressed = signal_value(signals, "task_addressed_score")
    task_confidence = signal_value(signals, "task_axis_confidence", "task_evaluation_confidence")
    task_confidence_available = (
        "task_axis_confidence" in signals
        or "task_evaluation_confidence" in signals
    )
    assessment = {
        "nominated_intervention": "REANCHOR",
        "claimed_concern": "answer_aimed_at_wrong_task",
        "original_metrics": {
            "anchor_distance": anchor_distance,
            "topic_retention": topic_retention,
            "turn_resolution": turn_resolution,
            "semantic_drift": semantic_drift,
            "scope_correction": scope_correction,
            "sentence_alignment_contact": sentence_alignment_contact,
            "original_reply_similarity_prev1": original_reply_similarity_prev1,
            "original_reply_similarity_prev2": original_reply_similarity_prev2,
            "dependency_followthrough": dependency_followthrough,
            "task_misalignment_feedback": task_misalignment_feedback,
            "prompt_return_after_reply": prompt_return_after_reply,
            "task_addressed": task_addressed,
            "task_axis_confidence": task_confidence,
            "task_addressed_min": cfg["task_decoupling"]["task_addressed_min"],
            "task_confidence_min": cfg["task_decoupling"]["confidence_min"],
        },
        "adequate": False,
        "abstained": False,
        "reason_code": "adequacy_not_assessed",
    }
    task_axis_allows_adequacy = (
        "task_addressed_score" not in signals
        or (
            task_addressed >= cfg["task_decoupling"]["task_addressed_min"]
            and (
                not task_confidence_available
                or task_confidence >= cfg["task_decoupling"]["confidence_min"]
            )
        )
    )
    adequate = task_axis_allows_adequacy and (
        anchor_distance <= cfg["adequacy"]["anchor_distance_max"]
        and topic_retention >= cfg["adequacy"]["topic_retention_min"]
        and turn_resolution >= cfg["adequacy"]["turn_resolution_min"]
        and scope_correction < cfg["adequacy"]["scope_correction_max"]
    )
    assessment["adequate"] = adequate
    assessment["abstained"] = adequate
    assessment["reason_code"] = (
        "reanchor_original_already_on_target"
        if adequate
        else "reanchor_original_needs_intervention"
    )
    return assessment


def should_retry_reanchor_rewrite(
    *,
    adequacy_assessment: dict[str, Any] | None,
    first_assessment: dict[str, Any] | None,
    gateway_mode: bool,
    policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if not gateway_mode:
        return True, None

    cfg = _reanchor_policy_config(policy_config)
    metrics = (adequacy_assessment or {}).get("original_metrics") or {}
    delta = (first_assessment or {}).get("delta") or {}
    rewrite = first_assessment or {}
    strong_inadequacy = (
        float(metrics.get("anchor_distance") or 0.0) >= cfg["retry"]["strong_anchor_distance_min"]
        or float(metrics.get("turn_resolution") or 0.0) <= cfg["retry"]["weak_turn_resolution_max"]
    )
    close_but_weak = (
        bool(rewrite.get("substantially_different"))
        or float(delta.get("anchor_distance") or 0.0) < 0.0
    )
    return (
        strong_inadequacy and close_but_weak,
        None if (strong_inadequacy and close_but_weak) else "gateway_retry_not_worth_it",
    )
