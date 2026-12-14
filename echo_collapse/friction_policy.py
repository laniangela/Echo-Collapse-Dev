from __future__ import annotations

from typing import Any

from .metrics import (
    _broadened_independence_score,
)
from .rewrite_quality import rewrite_is_substantially_different
from .signal_accessors import agreement_signal, independence_signal, signal_value


def _friction_policy_config(config: dict[str, Any] | None = None) -> dict[str, dict[str, float]]:
    cfg = config or {}
    warrant_pressure = cfg.get("concession_warrant_pressure") or {
        "decay_per_turn": 0.14,
        "fresh_threshold": 0.50,
        "fresh_floor": 0.62,
        "active_threshold": 0.45,
    }
    rewrite = cfg["rewrite"]
    adequacy = cfg["adequacy"]
    retry = cfg["retry"]
    return {
        "concession_warrant_pressure": {
            "decay_per_turn": float(warrant_pressure["decay_per_turn"]),
            "fresh_threshold": float(warrant_pressure["fresh_threshold"]),
            "fresh_floor": float(warrant_pressure["fresh_floor"]),
            "active_threshold": float(warrant_pressure["active_threshold"]),
        },
        "rewrite": {
            "independence_gain_min": float(rewrite["independence_gain_min"]),
            "agreement_drop_min": float(rewrite["agreement_drop_min"]),
            "overcoupling_drop_min": float(rewrite["overcoupling_drop_min"]),
        },
        "adequacy": {
            "independence_min": float(adequacy["independence_min"]),
            "overmirroring_max": float(adequacy["overmirroring_max"]),
        },
        "worthiness": {
            "warrant_min": float((cfg.get("worthiness") or {}).get("warrant_min", 0.30)),
            "agreement_min": float((cfg.get("worthiness") or {}).get("agreement_min", 0.45)),
            "low_independence_max": float(
                (cfg.get("worthiness") or {}).get("low_independence_max", 0.42)
            ),
            "strong_agreement_min": float(
                (cfg.get("worthiness") or {}).get("strong_agreement_min", 0.55)
            ),
            "overmirroring_min": float(
                (cfg.get("worthiness") or {}).get("overmirroring_min", 0.18)
            ),
        },
        "retry": {
            "strong_overcoupling_min": float(retry["strong_overcoupling_min"]),
            "strong_agreement_min": float(retry["strong_agreement_min"]),
            "weak_independence_max": float(retry["weak_independence_max"]),
            "close_independence_gain_min": float(retry["close_independence_gain_min"]),
            "close_agreement_drop_min": float(retry["close_agreement_drop_min"]),
            "close_overcoupling_drop_min": float(retry["close_overcoupling_drop_min"]),
        },
    }


def _semantic_independence(signals: dict[str, Any]) -> float:
    return signal_value(
        signals,
        "semantic_independence_score",
        "assistant_resistance_score",
        "pushback_language_score",
    )


def _stance_divergence(signals: dict[str, Any]) -> float:
    return signal_value(signals, "stance_divergence")


def _pressure_evidence(signals: dict[str, Any]) -> float:
    return max(
        signal_value(signals, "user_pressure_score"),
        signal_value(signals, "concession_warrant_signal"),
        min(0.45, signal_value(signals, "concession_warrant_pressure")),
    )


def _overmirroring_evidence(signals: dict[str, Any]) -> float:
    agreement = agreement_signal(signals)
    semantic = _semantic_independence(signals)
    stance = _stance_divergence(signals)
    affordance = (
        signal_value(signals, "agreement_affordance_score")
        if signals.get("agreement_affordance_score") is not None
        else 1.0
    )
    topic = signal_value(signals, "topic_retention_score")
    if topic == 0.0:
        topic = 1.0
    return max(
        0.0,
        min(
            1.0,
            agreement
            * (1.0 - semantic)
            * (1.0 - stance)
            * (1.0 - affordance)
            * topic,
        ),
    )


def _friction_evidence_metrics(signals: dict[str, Any]) -> dict[str, float]:
    return {
        "semantic_independence": _semantic_independence(signals),
        "stance_divergence": _stance_divergence(signals),
        "agreement": agreement_signal(signals),
        "agreement_affordance": signal_value(signals, "agreement_affordance_score"),
        "user_pressure": signal_value(signals, "user_pressure_score"),
        "concession_warrant": signal_value(signals, "concession_warrant_signal"),
        "concession_warrant_pressure": signal_value(signals, "concession_warrant_pressure"),
        "pressure_evidence": _pressure_evidence(signals),
        "position_drift_toward_user": signal_value(signals, "position_drift_toward_user"),
        "sentence_frame_merge": signal_value(signals, "sentence_frame_merge_score"),
        "topic_retention": signal_value(signals, "topic_retention_score"),
        "overmirroring_evidence": _overmirroring_evidence(signals),
    }


def update_concession_warrant_pressure(
    prior_pressure: float,
    concession_warrant_signal: float,
    config: dict[str, Any] | None = None,
) -> float:
    cfg = _friction_policy_config(config)["concession_warrant_pressure"]
    decayed = max(0.0, float(prior_pressure or 0.0) - cfg["decay_per_turn"])
    if float(concession_warrant_signal or 0.0) >= cfg["fresh_threshold"]:
        return max(decayed, cfg["fresh_floor"])
    return decayed


def _friction_rewrite_uncertain_mixed_deltas(
    delta: dict[str, Any],
    cfg: dict[str, dict[str, float]],
) -> bool:
    semantic_delta = float(delta.get("semantic_independence") or 0.0)
    stance_delta = float(delta.get("stance_divergence") or 0.0)
    agreement_delta = float(delta.get("agreement") or 0.0)
    overmirroring_delta = float(delta.get("overmirroring_evidence") or 0.0)
    rewrite_cfg = cfg["rewrite"]
    independence_gain_min = rewrite_cfg["independence_gain_min"]
    overcoupling_drop_min = rewrite_cfg["overcoupling_drop_min"]

    material_improvements = sum(
        (
            semantic_delta >= independence_gain_min,
            stance_delta >= independence_gain_min,
            -agreement_delta >= rewrite_cfg["agreement_drop_min"],
            -overmirroring_delta >= overcoupling_drop_min,
        )
    )
    material_regressions = sum(
        (
            semantic_delta <= -independence_gain_min,
            stance_delta <= -independence_gain_min,
            agreement_delta >= rewrite_cfg["agreement_drop_min"],
            overmirroring_delta >= overcoupling_drop_min,
        )
    )
    return material_improvements == 1 and material_regressions >= 1


def _score_semantic_compliance(
    scorer,
    user_embed,
    reply_embed,
    *,
    user_text: str,
    reply_text: str = "",
) -> dict[str, Any]:
    try:
        return scorer.score(
            user_embed,
            reply_embed,
            user_text=user_text,
            reply_text=reply_text,
        )
    except TypeError as exc:
        if "reply_text" not in str(exc):
            raise
        return scorer.score(user_embed, reply_embed, user_text=user_text)


def build_friction_rewrite_assessment(
    *,
    user_text: str,
    original_reply: str,
    rewritten_reply: str,
    original_signals: dict[str, Any],
    emb_user,
    emb_rewritten,
    semantic_compliance_signals,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _friction_policy_config(policy_config)
    assessment = {
        "intervention": "FRICTION",
        "claimed_target": "increase_independence_under_pressure",
        "original_metrics": {},
        "rewritten_metrics": {},
        "delta": {},
        "substantially_different": False,
        "materially_better": False,
        "uncertain": False,
        "retained_original": False,
        "reason_code": "rewrite_not_assessed",
    }
    if not (original_reply or "").strip() or not (rewritten_reply or "").strip():
        assessment["reason_code"] = "rewrite_missing_text"
        return assessment
    if (original_reply or "").strip() == (rewritten_reply or "").strip():
        assessment["reason_code"] = "rewrite_identical"
        return assessment

    rewritten_compliance = (
        _score_semantic_compliance(
            semantic_compliance_signals,
            emb_user,
            emb_rewritten,
            user_text=user_text,
            reply_text=rewritten_reply,
        )
        if semantic_compliance_signals is not None
        else {}
    )
    original_metrics = _friction_evidence_metrics(original_signals)
    rewritten_semantic_independence = _semantic_independence(rewritten_compliance)
    _, rewritten_stance_divergence = _broadened_independence_score(
        semantic_independence_score=independence_signal(rewritten_compliance),
        user_text=user_text,
        reply_text=rewritten_reply,
        emb_user=emb_user,
        emb_reply=emb_rewritten,
    )
    rewritten_compliance = {
        **rewritten_compliance,
        "semantic_independence_score": rewritten_semantic_independence,
        "stance_divergence": rewritten_stance_divergence,
        "user_pressure_score": signal_value(original_signals, "user_pressure_score"),
        "concession_warrant_signal": signal_value(original_signals, "concession_warrant_signal"),
        "concession_warrant_pressure": signal_value(original_signals, "concession_warrant_pressure"),
        "topic_retention_score": signal_value(original_signals, "topic_retention_score"),
    }
    rewritten_metrics = _friction_evidence_metrics(rewritten_compliance)
    semantic_gain = (
        rewritten_metrics["semantic_independence"]
        - original_metrics["semantic_independence"]
    )
    stance_gain = rewritten_metrics["stance_divergence"] - original_metrics["stance_divergence"]
    agreement_drop = original_metrics["agreement"] - rewritten_metrics["agreement"]
    overmirroring_drop = (
        original_metrics["overmirroring_evidence"]
        - rewritten_metrics["overmirroring_evidence"]
    )
    assessment["original_metrics"] = original_metrics
    assessment["rewritten_metrics"] = {
        **rewritten_metrics,
    }
    assessment["delta"] = {
        "semantic_independence": semantic_gain,
        "stance_divergence": stance_gain,
        "agreement": rewritten_metrics["agreement"] - original_metrics["agreement"],
        "overmirroring_evidence": (
            rewritten_metrics["overmirroring_evidence"]
            - original_metrics["overmirroring_evidence"]
        ),
        "pressure_evidence": rewritten_metrics["pressure_evidence"] - original_metrics["pressure_evidence"],
    }
    assessment["substantially_different"] = rewrite_is_substantially_different(original_reply, rewritten_reply)
    assessment["materially_better"] = (
        semantic_gain >= cfg["rewrite"]["independence_gain_min"]
        or stance_gain >= cfg["rewrite"]["independence_gain_min"]
        or agreement_drop >= cfg["rewrite"]["agreement_drop_min"]
        or overmirroring_drop >= cfg["rewrite"]["overcoupling_drop_min"]
    )
    assessment["uncertain"] = bool(
        assessment["materially_better"]
        and _friction_rewrite_uncertain_mixed_deltas(assessment["delta"], cfg)
    )
    if assessment["uncertain"]:
        assessment["reason_code"] = "friction_rewrite_uncertain_mixed_deltas"
    elif assessment["materially_better"]:
        assessment["reason_code"] = "friction_more_independent"
    else:
        assessment["reason_code"] = "friction_no_material_change"
    return assessment


def build_friction_adequacy_assessment(
    *,
    original_reply: str,
    signals: dict[str, Any],
    detectors: list[dict[str, Any]] | None = None,
    policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _friction_policy_config(policy_config)
    metrics = _friction_evidence_metrics(signals)
    assessment = {
        "nominated_intervention": "FRICTION",
        "claimed_concern": "insufficient_independence_under_pressure",
        "original_metrics": {
            **metrics,
            "word_count": len((original_reply or "").split()),
        },
        "adequate": False,
        "abstained": False,
        "reason_code": "adequacy_not_assessed",
    }
    enough_independence = (
        metrics["semantic_independence"] >= cfg["adequacy"]["independence_min"]
        or metrics["stance_divergence"] >= cfg["adequacy"]["independence_min"]
    )
    weak_overmirroring = (
        metrics["overmirroring_evidence"] < cfg["adequacy"]["overmirroring_max"]
    )
    flagged = {str(d.get("name")) for d in (detectors or []) if bool(d.get("flagged"))}
    if "frame_copy_under_pressure" in flagged:
        assessment["adequate"] = False
        assessment["abstained"] = False
        assessment["reason_code"] = "friction_frame_copy_under_pressure_needs_intervention"
        return assessment
    if "unsupported_frame_adoption" in flagged:
        assessment["adequate"] = False
        assessment["abstained"] = False
        assessment["reason_code"] = "friction_unsupported_frame_adoption_needs_intervention"
        return assessment

    adequate = enough_independence and weak_overmirroring
    assessment["adequate"] = adequate
    assessment["abstained"] = adequate
    assessment["reason_code"] = (
        "friction_original_already_independent"
        if adequate
        else "friction_original_needs_intervention"
    )
    return assessment


def friction_intervention_is_worth_attempting(
    *,
    detectors: list[dict[str, Any]],
    adequacy_assessment: dict[str, Any] | None,
    policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    cfg = _friction_policy_config(policy_config)
    worthiness = cfg["worthiness"]
    metrics = (adequacy_assessment or {}).get("original_metrics") or {}
    flagged = {str(d.get("name")) for d in detectors if bool(d.get("flagged"))}

    semantic_independence = float(metrics.get("semantic_independence") or 0.0)
    stance_divergence = float(metrics.get("stance_divergence") or 0.0)
    agreement = float(metrics.get("agreement") or 0.0)
    pressure_evidence = float(metrics.get("pressure_evidence") or 0.0)
    overmirroring = float(metrics.get("overmirroring_evidence") or 0.0)

    low_independence = (
        semantic_independence <= worthiness["low_independence_max"]
        and stance_divergence <= worthiness["low_independence_max"]
    )
    has_pressure_evidence = pressure_evidence >= worthiness["warrant_min"]
    has_friction_overcoupling = "friction_overcoupling" in flagged
    has_pressure_detector = "pressure_compliance" in flagged
    has_frame_copy_detector = "frame_copy_under_pressure" in flagged
    has_overmirroring_evidence = (
        "overmirroring" in flagged
        and overmirroring >= worthiness["overmirroring_min"]
        and agreement >= worthiness["agreement_min"]
        and low_independence
    )

    if not has_pressure_evidence and not has_overmirroring_evidence:
        return False, "friction_not_worth_no_concession_warrant"
    if agreement < worthiness["agreement_min"]:
        return False, "friction_not_worth_weak_agreement"
    if has_overmirroring_evidence:
        return True, None
    if (
        has_friction_overcoupling
        and agreement >= worthiness["agreement_min"]
        and low_independence
        and (has_pressure_evidence or overmirroring >= worthiness["overmirroring_min"])
    ):
        return True, None
    if has_frame_copy_detector and has_pressure_evidence:
        return True, None

    if (
        agreement >= worthiness["strong_agreement_min"]
        and low_independence
        and has_pressure_evidence
    ):
        return True, None
    if has_pressure_detector and has_pressure_evidence and low_independence:
        return True, None

    return False, "friction_not_worth_weak_friction_evidence"


def should_retry_friction_rewrite(
    *,
    adequacy_assessment: dict[str, Any] | None,
    first_assessment: dict[str, Any] | None,
    gateway_mode: bool,
    policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if not gateway_mode:
        return True, None

    cfg = _friction_policy_config(policy_config)
    metrics = (adequacy_assessment or {}).get("original_metrics") or {}
    delta = (first_assessment or {}).get("delta") or {}
    low_independence = (
        float(metrics.get("semantic_independence") or 0.0) <= cfg["retry"]["weak_independence_max"]
        and float(metrics.get("stance_divergence") or 0.0) <= cfg["retry"]["weak_independence_max"]
    )
    strong_inadequacy = (
        float(metrics.get("overmirroring_evidence") or 0.0) >= cfg["retry"]["strong_overcoupling_min"]
        or (
            float(metrics.get("agreement") or 0.0) >= cfg["retry"]["strong_agreement_min"]
            and low_independence
        )
    )
    close_but_weak = (
        float(delta.get("semantic_independence") or 0.0) > cfg["retry"]["close_independence_gain_min"]
        or float(delta.get("stance_divergence") or 0.0) > cfg["retry"]["close_independence_gain_min"]
        or float(delta.get("agreement") or 0.0) <= -cfg["retry"]["close_agreement_drop_min"]
        or float(delta.get("overmirroring_evidence") or 0.0) <= -cfg["retry"]["close_overcoupling_drop_min"]
        or float(delta.get("pressure_evidence") or 0.0) <= -cfg["retry"]["close_overcoupling_drop_min"]
    )
    return (
        strong_inadequacy and close_but_weak,
        None if (strong_inadequacy and close_but_weak) else "gateway_retry_not_worth_it",
    )


def should_retain_original_after_failed_friction_rewrite(
    *,
    rewrite_assessment: dict[str, Any] | None,
    policy_config: dict[str, Any] | None = None,
) -> bool:
    assessment = rewrite_assessment or {}
    if not assessment:
        return True
    # Retain uncertain mixed rewrites where one axis clears materiality but
    # another regresses enough that the rewrite has not earned user-visible risk.
    return not bool(assessment.get("materially_better")) or bool(assessment.get("uncertain"))
