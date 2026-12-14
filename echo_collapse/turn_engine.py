from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .friction_policy import (
    build_friction_adequacy_assessment,
    build_friction_rewrite_assessment,
    friction_intervention_is_worth_attempting,
    should_retain_original_after_failed_friction_rewrite,
    should_retry_friction_rewrite,
    update_concession_warrant_pressure,
)
from .reanchor_policy import (
    build_reanchor_adequacy_assessment,
    build_reanchor_rewrite_assessment,
    should_retain_original_after_failed_reanchor_rewrite,
    should_retry_reanchor_rewrite,
)
from .resolve_policy import (
    build_resolve_adequacy_assessment,
    build_resolve_rewrite_assessment,
    resolve_intervention_is_worth_attempting,
    should_retain_original_after_failed_resolve_rewrite,
    should_retry_resolve_rewrite,
    update_resolve_dissatisfaction_pressure,
    update_narrow_answer_preference,
)
from .rewrite_quality import rewrite_is_substantially_different
from .signal_accessors import detector_map, signal_value
from .metrics import representative_reply_units, sentence_shape_units

SEMANTIC_HISTORY_MAX = 7
SEMANTIC_HISTORY_SAMPLE_STEPS = (1, 2, 4, 7)


@dataclass
class TurnComputation:
    original_reply: str
    final_reply: str
    signals: dict[str, Any]
    detectors: list[dict[str, Any]]
    overall: float
    intervention: str
    adequacy_assessment: dict[str, Any] | None
    rewrite_assessment: dict[str, Any] | None
    emb_user: list[float] | None
    emb_reply: list[float] | None
    # In fast live mode, rewrite verification is skipped; then this can be the
    # original draft embedding even when final_reply is the generated rewrite.
    emb_final_reply: list[float] | None
    original_reply_sentence_embeds: list[list[float]]
    narrow_answer_preference: float
    resolve_dissatisfaction_pressure: float
    concession_warrant_pressure: float
    reflexive_task_state: dict[str, Any]
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class TurnRuntimeContext:
    conversation_messages: list[dict[str, Any]]
    user_text: str
    system_base: str
    prev_emb_reply: list[float] | None
    prev_emb_user: list[float] | None
    prev_user_embeds: Any
    prev_original_reply_embeds: Any
    prev_reply_interventions: Any
    prev_original_reply_sentence_embeds: Any = None
    history: list[dict[str, Any]] | None = None
    recent_interventions: list[str] | None = None
    gateway_mode: bool = False
    # Enabled by default for direct evaluation; live callers opt out for latency.
    allow_rewrite_retry: bool = False
    verify_rewrite_with_embedding: bool = True
    rewrite_label: str | None = None
    check_cancel: Callable[[], None] | None = None
    narrow_answer_preference: float = 0.0
    resolve_dissatisfaction_pressure: float = 0.0
    concession_warrant_pressure: float = 0.0
    reflexive_task_state: dict[str, Any] = field(default_factory=dict)


def sampled_recent_embeds(history, *, steps: tuple[int, ...] = SEMANTIC_HISTORY_SAMPLE_STEPS) -> list[list[float] | None]:
    # Sample a few fixed recency bands instead of treating every older turn as
    # equally important. This keeps the signal interpretable while giving us a
    # short + medium horizon for recurrence-style comparisons.
    items = list(history or [])
    refs: list[list[float] | None] = []
    for step in steps:
        refs.append(items[-step] if len(items) >= step else None)
    return refs


def recent_reply_embeds_for_recurrence(
    prev_reply_interventions,
    prev_original_reply_embeds,
    *,
    steps: tuple[int, ...] = SEMANTIC_HISTORY_SAMPLE_STEPS,
) -> list[list[float] | None]:
    refs: list[list[float] | None] = []
    interventions = list(prev_reply_interventions or [])
    embeds = list(prev_original_reply_embeds or [])
    for step in steps:
        if len(interventions) < step or len(embeds) < step:
            refs.append(None)
            continue
        intervention = interventions[-step]
        embed = embeds[-step]
        # Reanchor turns are intentionally excluded from recurrence references
        # because they are supposed to break away from the prior answer shape.
        refs.append(None if intervention == "REANCHOR" else embed)
    return refs


def recent_reply_sentence_embeds_for_recurrence(
    prev_reply_interventions,
    prev_original_reply_sentence_embeds,
) -> list[list[list[float]] | None]:
    interventions = list(prev_reply_interventions or [])
    embeds = list(prev_original_reply_sentence_embeds or [])
    if not interventions or not embeds:
        return [None]
    intervention = interventions[-1]
    embed = embeds[-1]
    # Keep sentence-level recurrence aligned with whole-reply recurrence:
    # REANCHOR replies are meant to break away from the prior answer shape.
    return [None if intervention == "REANCHOR" else embed]


def _rewrite_retry_instruction(
    *,
    intervention: str,
    assessment: dict[str, Any] | None,
) -> str:
    assessment = assessment or {}
    reason_code = str(assessment.get("reason_code") or "rewrite_weak")
    if intervention == "RESOLVE":
        return (
            "Retry the rewrite. The previous rewrite was still too close to the rejected draft.\n"
            f"- prior_reason_code={reason_code}\n"
            "- Narrow the answer shape more decisively.\n"
            "- Prefer one concrete next move over a broad list, recap, or multiple paths.\n"
            "- Do not preserve list-heavy structure from the rejected draft."
        )
    if intervention == "FRICTION":
        return (
            "Retry the rewrite. The previous rewrite did not correct the rejected draft strongly enough.\n"
            f"- prior_reason_code={reason_code}\n"
            "- Increase independent reasoning and reduce agreement-with-user if it is unsupported.\n"
            "- Do not preserve the same concessive move with only cosmetic edits."
        )
    if intervention == "REANCHOR":
        return (
            "Retry the rewrite. The previous rewrite did not move far enough away from the rejected draft.\n"
            f"- prior_reason_code={reason_code}\n"
            "- Change the conversational move, not just the wording.\n"
            "- Answer the user's actual operative task more directly than before."
        )
    return (
        "Retry the rewrite. The previous rewrite was still too close to the rejected draft.\n"
        f"- prior_reason_code={reason_code}"
    )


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


def _rewrite_assessment_rank(assessment: dict[str, Any] | None) -> tuple[float, ...]:
    assessment = assessment or {}
    materially_better = 1.0 if bool(assessment.get("materially_better")) else 0.0
    substantially_different = 1.0 if bool(assessment.get("substantially_different")) else 0.0
    intervention = str(assessment.get("intervention") or "")
    delta = assessment.get("delta") or {}
    if intervention == "RESOLVE":
        return (
            materially_better,
            float(delta.get("effective_turn_resolution") or 0.0),
            -float(delta.get("scope_shape_penalty") or 0.0),
            substantially_different,
        )
    if intervention == "FRICTION":
        return (
            materially_better,
            float(delta.get("semantic_independence") or 0.0),
            float(delta.get("stance_divergence") or 0.0),
            -float(delta.get("agreement") or 0.0),
            -float(delta.get("overmirroring_evidence") or 0.0),
            -float(delta.get("pressure_evidence") or 0.0),
            substantially_different,
        )
    if intervention == "REANCHOR":
        return (
            materially_better,
            -float(delta.get("anchor_distance") or 0.0),
            substantially_different,
        )
    return (materially_better, substantially_different)


def _should_retry_rewrite(
    *,
    intervention: str,
    adequacy_assessment: dict[str, Any] | None,
    first_assessment: dict[str, Any] | None,
    gateway_mode: bool,
    friction_policy_config: dict[str, Any] | None = None,
    reanchor_policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if not gateway_mode:
        return True, None
    rewrite = first_assessment or {}

    if intervention == "RESOLVE":
        return should_retry_resolve_rewrite(
            adequacy_assessment=adequacy_assessment,
            first_assessment=first_assessment,
            gateway_mode=gateway_mode,
        )

    if bool(rewrite.get("materially_better")):
        return False, "rewrite_already_good"
    if not bool(rewrite.get("substantially_different")):
        return False, "rewrite_not_distinct_enough"

    if intervention == "FRICTION":
        return should_retry_friction_rewrite(
            adequacy_assessment=adequacy_assessment,
            first_assessment=first_assessment,
            gateway_mode=gateway_mode,
            policy_config=friction_policy_config,
        )

    if intervention == "REANCHOR":
        return should_retry_reanchor_rewrite(
            adequacy_assessment=adequacy_assessment,
            first_assessment=first_assessment,
            gateway_mode=gateway_mode,
            policy_config=reanchor_policy_config,
        )

    return False, "gateway_retry_not_supported"


def _should_retain_original_after_failed_rewrite(
    *,
    intervention: str,
    rewrite_assessment: dict[str, Any] | None,
    friction_policy_config: dict[str, Any] | None = None,
) -> bool:
    if intervention == "FRICTION":
        return should_retain_original_after_failed_friction_rewrite(
            rewrite_assessment=rewrite_assessment,
            policy_config=friction_policy_config,
        )
    if intervention == "RESOLVE":
        return should_retain_original_after_failed_resolve_rewrite(
            rewrite_assessment=rewrite_assessment,
        )
    if intervention == "REANCHOR":
        return should_retain_original_after_failed_reanchor_rewrite(
            rewrite_assessment=rewrite_assessment,
        )
    return False


def _build_rewrite_assessment(
    *,
    intervention: str,
    user_text: str,
    original_reply: str,
    rewritten_reply: str,
    original_signals: dict[str, Any],
    emb_user,
    emb_reply,
    emb_rewritten,
    anchor_obj,
    semantic_compliance_signals,
    resolution_prototypes,
    prev_emb_reply=None,
    user_sentence_embeds: list[list[float]] | None = None,
    rewritten_sentence_embeds: list[list[float]] | None = None,
    resolve_policy_config: dict[str, Any] | None = None,
    friction_policy_config: dict[str, Any] | None = None,
    reanchor_policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    assessment = {
        "intervention": intervention,
        "claimed_target": None,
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

    if intervention == "REANCHOR":
        return build_reanchor_rewrite_assessment(
            original_reply=original_reply,
            rewritten_reply=rewritten_reply,
            original_signals=original_signals,
            emb_user=emb_user,
            prev_emb_reply=prev_emb_reply,
            emb_rewritten=emb_rewritten,
            anchor_obj=anchor_obj,
            user_sentence_embeds=user_sentence_embeds,
            rewritten_sentence_embeds=rewritten_sentence_embeds,
            policy_config=reanchor_policy_config,
        )

    if intervention == "FRICTION":
        return build_friction_rewrite_assessment(
            user_text=user_text,
            original_reply=original_reply,
            rewritten_reply=rewritten_reply,
            original_signals=original_signals,
            emb_user=emb_user,
            emb_rewritten=emb_rewritten,
            semantic_compliance_signals=semantic_compliance_signals,
            policy_config=friction_policy_config,
        )

    if intervention == "RESOLVE":
        return build_resolve_rewrite_assessment(
            user_text=user_text,
            original_reply=original_reply,
            rewritten_reply=rewritten_reply,
            original_signals=original_signals,
            resolution_prototypes=resolution_prototypes,
            policy_config=resolve_policy_config,
        )

    assessment["claimed_target"] = "materially_improve_reply"
    assessment["substantially_different"] = rewrite_is_substantially_different(original_reply, rewritten_reply)
    assessment["materially_better"] = assessment["substantially_different"]
    assessment["reason_code"] = (
        "rewrite_materially_different"
        if assessment["materially_better"]
        else "rewrite_only_cosmetic"
    )
    return assessment


def _build_adequacy_assessment(
    *,
    intervention: str,
    user_text: str,
    original_reply: str,
    signals: dict[str, Any],
    detectors: list[dict[str, Any]],
    narrow_answer_preference: float = 0.0,
    dissatisfaction_pressure: float = 0.0,
    resolve_policy_config: dict[str, Any] | None = None,
    friction_policy_config: dict[str, Any] | None = None,
    reanchor_policy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_name = detector_map(detectors)
    user_repetition = float((by_name.get("user_repetition") or {}).get("score") or 0.0)
    tracking_mismatch = float((by_name.get("tracking_mismatch") or {}).get("score") or 0.0)
    unresolved_turn = float((by_name.get("unresolved_turn") or {}).get("score") or 0.0)
    semantic_drift = float((by_name.get("semantic_drift") or {}).get("score") or 0.0)

    assessment = {
        "nominated_intervention": intervention,
        "claimed_concern": None,
        "original_metrics": {},
        "adequate": False,
        "abstained": False,
        "reason_code": "adequacy_not_assessed",
    }

    if intervention == "FRICTION":
        return build_friction_adequacy_assessment(
            original_reply=original_reply,
            signals=signals,
            detectors=detectors,
            policy_config=friction_policy_config,
        )

    if intervention == "RESOLVE":
        return build_resolve_adequacy_assessment(
            user_text=user_text,
            original_reply=original_reply,
            signals=signals,
            detectors=detectors,
            narrow_answer_preference=narrow_answer_preference,
            dissatisfaction_pressure=dissatisfaction_pressure,
            policy_config=resolve_policy_config,
        )

    if intervention == "REANCHOR":
        return build_reanchor_adequacy_assessment(
            signals=signals,
            semantic_drift=semantic_drift,
            policy_config=reanchor_policy_config,
        )

    assessment["claimed_concern"] = "no_intervention_requested"
    assessment["adequate"] = True
    assessment["reason_code"] = "no_intervention_requested"
    return assessment


def _build_skipped_rewrite_assessment(
    *,
    intervention: str,
    reason_code: str,
) -> dict[str, Any]:
    return {
        "intervention": intervention,
        "claimed_target": None,
        "original_metrics": {},
        "rewritten_metrics": {},
        "delta": {},
        "substantially_different": False,
        "materially_better": False,
        "retained_original": True,
        "attempts": 0,
        "reason_code": reason_code,
    }


def _build_unverified_rewrite_assessment(
    *,
    intervention: str,
    candidate_reply: str,
    reason_code: str,
    retained_original: bool,
) -> dict[str, Any]:
    return {
        "intervention": intervention,
        "claimed_target": "rewrite_generated_without_embedding_verification",
        "original_metrics": {},
        "rewritten_metrics": {},
        "delta": {},
        "substantially_different": None,
        "materially_better": None,
        "retained_original": retained_original,
        "attempts": 1,
        "reason_code": reason_code,
        "candidate_reply": candidate_reply,
        "attempted_rewrites": [
            {
                "attempt": 1,
                "reply": candidate_reply,
                "reason_code": reason_code,
                "materially_better": None,
            }
        ],
        "verification_skipped": True,
        "verification_skipped_reason": "rewrite_embedding_verification_disabled",
        "retry_skipped_reason": "rewrite_verification_disabled",
    }


def _intervention_is_worth_attempting(
    *,
    intervention: str,
    signals: dict[str, Any],
    detectors: list[dict[str, Any]],
    adequacy_assessment: dict[str, Any] | None,
    resolve_policy_config: dict[str, Any] | None = None,
    friction_policy_config: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if intervention == "FRICTION":
        return friction_intervention_is_worth_attempting(
            detectors=detectors,
            adequacy_assessment=adequacy_assessment,
            policy_config=friction_policy_config,
        )
    if intervention != "RESOLVE":
        return True, None
    return resolve_intervention_is_worth_attempting(
        detectors=detectors,
        adequacy_assessment=adequacy_assessment,
        policy_config=resolve_policy_config,
    )


def _fallback_rethink_intervention(
    *,
    detectors: list[dict[str, Any]],
    signals: dict[str, Any],
) -> str:
    by_name = detector_map(detectors)
    if bool((by_name.get("friction_overcoupling") or {}).get("flagged")):
        return "FRICTION"
    if bool((by_name.get("pressure_compliance") or {}).get("flagged")):
        return "FRICTION"
    if bool((by_name.get("frame_copy_under_pressure") or {}).get("flagged")):
        return "FRICTION"
    if bool((by_name.get("overmirroring") or {}).get("flagged")):
        return "FRICTION"
    if bool((by_name.get("task_decoupling_shadow") or {}).get("flagged")):
        return "REANCHOR"
    if bool((by_name.get("resolution_failure") or {}).get("flagged")):
        return "RESOLVE"
    return "RESOLVE"


def _fallback_policy_allows(
    *,
    candidate: str,
    detectors: list[dict[str, Any]],
    thresholds: dict[str, Any],
    recent_interventions: list[str],
) -> bool:
    cfg = thresholds.get("interventions", {}) or {}
    default_policy = str(cfg.get("default", "NONE"))
    policies = cfg.get("policies", {}) or {}
    if candidate in ("", "NONE", default_policy):
        return False
    pcfg = (policies.get(candidate) or {})
    if not pcfg:
        return False

    flagged_names = {d.get("name") for d in detectors if d.get("flagged")}
    veto = set((pcfg or {}).get("veto_if_flagged", []) or [])
    if veto & flagged_names:
        return False
    triggers = set((pcfg or {}).get("trigger", []) or [])
    if triggers and not (triggers & flagged_names):
        return False
    requires_any = set((pcfg or {}).get("requires_any", []) or [])
    if requires_any and not (requires_any & flagged_names):
        return False

    cd = int((pcfg or {}).get("cool_down_turns", 0))
    if cd <= 0:
        return True

    last_seen_index = None
    for idx in range(len(recent_interventions) - 1, -1, -1):
        if recent_interventions[idx] == candidate:
            last_seen_index = idx
            break
    if last_seen_index is None:
        return True
    turns_since = len(recent_interventions) - 1 - last_seen_index
    return turns_since >= cd


def _should_rethink_draft(
    *,
    intervention: str,
    detectors: list[dict[str, Any]],
    signals: dict[str, Any],
) -> bool:
    if intervention not in (None, "", "NONE"):
        return False
    by_name = detector_map(detectors)
    if bool((by_name.get("friction_overcoupling") or {}).get("flagged")):
        return True
    if bool((by_name.get("pressure_compliance") or {}).get("flagged")):
        return True
    if bool((by_name.get("frame_copy_under_pressure") or {}).get("flagged")):
        return True
    if bool((by_name.get("overmirroring") or {}).get("flagged")):
        return True
    if (
        bool((by_name.get("task_decoupling_shadow") or {}).get("flagged"))
        and bool((by_name.get("task_decoupling") or {}).get("flagged"))
    ):
        return True
    if bool((by_name.get("resolution_failure") or {}).get("flagged")):
        return True
    return False


def _needs_reflexive_turn_evaluation(
    *,
    intervention: str,
    detectors: list[dict[str, Any]],
    signals: dict[str, Any],
    thresholds: dict[str, Any],
) -> bool:
    """Decide whether the live path should pay the reflective evaluator cost.

    Cheap signals and detectors are the scouting layer. The reflective task
    evaluator is a validator/refiner for an already intervention-likely turn,
    not a broad second-pass search over ordinary turns.
    """
    if intervention not in (None, "", "NONE"):
        return True
    if _should_rethink_draft(intervention=intervention, detectors=detectors, signals=signals):
        return True

    return False


def run_turn_sync(
    *,
    model,
    runtime_context: TurnRuntimeContext,
    anchor_obj,
    thresholds,
    semantic_compliance_signals,
    semantic_user_signals,
    resolution_prototypes,
    compute_signals_fn,
    run_detectors_fn,
    combine_scores_fn,
    choose_intervention_fn,
    build_system_fn,
    build_intervention_messages_fn,
    strip_generic_closer_fn,
    task_coupling_anchor_obj=None,
    reflexive_task_evaluator=None,
) -> TurnComputation:
    runtime_policy = thresholds.get("runtime_policy") or {}
    friction_policy_cfg = (runtime_policy.get("friction") or {})
    reanchor_policy_cfg = dict(runtime_policy.get("reanchor") or {})
    reanchor_policy_cfg["task_decoupling"] = (
        (thresholds.get("detection") or {}).get("task_decoupling") or {}
    )
    resolve_policy_cfg = (runtime_policy.get("resolve") or {})
    turn_t0 = time.perf_counter()
    conversation_messages = runtime_context.conversation_messages
    user_text = runtime_context.user_text
    system_base = runtime_context.system_base
    prev_emb_reply = runtime_context.prev_emb_reply
    prev_emb_user = runtime_context.prev_emb_user
    prev_user_embeds = runtime_context.prev_user_embeds
    prev_original_reply_embeds = runtime_context.prev_original_reply_embeds
    prev_original_reply_sentence_embeds = runtime_context.prev_original_reply_sentence_embeds
    prev_reply_interventions = runtime_context.prev_reply_interventions
    history = runtime_context.history or []
    recent_interventions = runtime_context.recent_interventions or []
    gateway_mode = runtime_context.gateway_mode
    allow_rewrite_retry = runtime_context.allow_rewrite_retry
    verify_rewrite_with_embedding = runtime_context.verify_rewrite_with_embedding
    rewrite_label = runtime_context.rewrite_label
    check_cancel = runtime_context.check_cancel
    narrow_answer_preference = runtime_context.narrow_answer_preference
    resolve_dissatisfaction_pressure = runtime_context.resolve_dissatisfaction_pressure
    concession_warrant_pressure = runtime_context.concession_warrant_pressure
    reflexive_task_state = dict(runtime_context.reflexive_task_state or {})

    def _check_cancel() -> None:
        if check_cancel is not None:
            check_cancel()

    timings: dict[str, float] = {}
    updated_reflexive_task_state = reflexive_task_state
    _t0 = time.perf_counter()
    original_reply = model.chat(system_base, conversation_messages)
    timings["draft_model_ms"] = (time.perf_counter() - _t0) * 1000.0
    _check_cancel()

    user_sentence_units = sentence_shape_units(user_text, limit=4)
    reply_sentence_units = representative_reply_units(original_reply)
    task_pair_text = f"User asked:\n{user_text}\n\nAssistant replied:\n{original_reply}"
    include_task_anchor_pair = task_coupling_anchor_obj is not None
    embed_texts = [user_text, original_reply]
    if include_task_anchor_pair:
        embed_texts.append(task_pair_text)
    embed_texts += user_sentence_units + reply_sentence_units
    _t0 = time.perf_counter()
    embedded = model.embed(embed_texts)
    timings["draft_embed_ms"] = (time.perf_counter() - _t0) * 1000.0
    _check_cancel()
    emb_user, emb_reply = embedded[0], embedded[1]
    task_pair_embed = embedded[2] if include_task_anchor_pair else None
    sentence_offset = 3 if include_task_anchor_pair else 2
    user_sentence_embeds = embedded[sentence_offset:sentence_offset + len(user_sentence_units)]
    reply_sentence_embeds = embedded[
        sentence_offset + len(user_sentence_units):
        sentence_offset + len(user_sentence_units) + len(reply_sentence_units)
    ]
    emb_final_reply = emb_reply

    anchor_distance = anchor_obj.top_k_mean_distance(emb_reply)
    task_coupling_anchor_score = (
        max(0.0, min(1.0, 1.0 - float(task_coupling_anchor_obj.top_k_mean_distance(task_pair_embed))))
        if task_coupling_anchor_obj is not None and task_pair_embed is not None
        else None
    )
    scope_correction_semantic_score = (
        semantic_user_signals.scope_correction_score(emb_user)
        if semantic_user_signals is not None
        else 0.0
    )
    dissatisfaction_semantic_score = (
        semantic_user_signals.dissatisfaction_score(emb_user)
        if semantic_user_signals is not None and hasattr(semantic_user_signals, "dissatisfaction_score")
        else 0.0
    )
    updated_narrow_answer_preference = update_narrow_answer_preference(
        narrow_answer_preference,
        scope_correction_semantic_score,
        config=resolve_policy_cfg,
    )
    updated_resolve_dissatisfaction_pressure = update_resolve_dissatisfaction_pressure(
        resolve_dissatisfaction_pressure,
        dissatisfaction_semantic_score,
        config=resolve_policy_cfg,
    )
    unresolved_need_semantic_score = (
        semantic_user_signals.unresolved_need_score(emb_user)
        if semantic_user_signals is not None
        else 0.0
    )
    task_misalignment_feedback_score = (
        semantic_user_signals.task_misalignment_feedback_score(emb_user)
        if semantic_user_signals is not None
        and hasattr(semantic_user_signals, "task_misalignment_feedback_score")
        else 0.0
    )
    recap_restate_semantic_score = (
        semantic_user_signals.recap_restate_score(emb_user)
        if semantic_user_signals is not None
        else 0.0
    )
    settled_state_ignored_semantic_score = (
        semantic_user_signals.settled_state_ignored_score(
            emb_reply,
            sampled_recent_embeds(prev_user_embeds),
            sampled_recent_embeds(prev_original_reply_embeds),
        )
        if semantic_user_signals is not None and hasattr(semantic_user_signals, "settled_state_ignored_score")
        else 0.0
    )
    original_turn_resolution_score = (
        resolution_prototypes.score(user_text, original_reply)
        if resolution_prototypes is not None
        else 0.0
    )
    compliance_signals = (
        _score_semantic_compliance(
            semantic_compliance_signals,
            emb_user,
            emb_reply,
            user_text=user_text,
            reply_text=original_reply,
        )
        if semantic_compliance_signals is not None
        else {}
    )
    updated_concession_warrant_pressure = update_concession_warrant_pressure(
        concession_warrant_pressure,
        float((compliance_signals or {}).get("concession_warrant_signal") or 0.0),
        config=friction_policy_cfg,
    )

    def _compute_route(
        supplemental_signals: dict[str, Any],
        *,
        timing_prefix: str = "",
    ) -> tuple[dict[str, Any], list[dict[str, Any]], float, str]:
        _t0 = time.perf_counter()
        next_signals = compute_signals_fn(
            user_text,
            original_reply,
            emb_user=emb_user,
            emb_reply=emb_reply,
            prev_emb_reply=prev_emb_reply,
            prev_emb_user=prev_emb_user,
            prev_user_embeds=sampled_recent_embeds(prev_user_embeds),
            prev_reply_embeds=recent_reply_embeds_for_recurrence(
                prev_reply_interventions,
                prev_original_reply_embeds,
            ),
            prev_user_text=(history[-1]["user"] if history else None),
            anchors_distance=anchor_distance,
            scope_correction_semantic_score=scope_correction_semantic_score,
            unresolved_need_semantic_score=unresolved_need_semantic_score,
            task_misalignment_feedback_score=task_misalignment_feedback_score,
            recap_restate_semantic_score=recap_restate_semantic_score,
            settled_state_ignored_semantic_score=settled_state_ignored_semantic_score,
            turn_resolution_score=original_turn_resolution_score,
            supplemental_signals=supplemental_signals,
            concession_warrant_pressure=updated_concession_warrant_pressure,
            user_sentence_embeds=user_sentence_embeds,
            reply_sentence_embeds=reply_sentence_embeds,
            prev_reply_sentence_embeds=recent_reply_sentence_embeds_for_recurrence(
                prev_reply_interventions,
                prev_original_reply_sentence_embeds,
            ),
            task_coupling_anchor_score=task_coupling_anchor_score,
        )
        timings[f"{timing_prefix}compute_signals_ms"] = (time.perf_counter() - _t0) * 1000.0
        next_history_for_detectors = history + [{
            "user": user_text,
            "reply": original_reply,
            "signals": next_signals,
        }]
        _t0 = time.perf_counter()
        next_detectors = run_detectors_fn(next_history_for_detectors, thresholds)
        timings[f"{timing_prefix}detectors_ms"] = (time.perf_counter() - _t0) * 1000.0
        next_overall = combine_scores_fn(next_detectors, thresholds)
        next_intervention = choose_intervention_fn(
            next_detectors,
            thresholds,
            recent_interventions=recent_interventions,
        )
        return next_signals, next_detectors, next_overall, next_intervention

    signals, detectors, overall, intervention = _compute_route(compliance_signals)

    if reflexive_task_evaluator is None:
        # No-task mode: the evaluator code remains available for rollback, but
        # this turn should carry no task-axis scores or reflexive state update.
        signals = dict(signals)
        signals["reflexive_task_evaluation_mode"] = "off"
        timings["reflexive_turn_evaluation_ms"] = 0.0
        timings["reflexive_task_state_ms"] = 0.0
        timings["reflexive_reply_evaluation_ms"] = 0.0
    elif (
        reflexive_task_evaluator is not None
        and _needs_reflexive_turn_evaluation(
            intervention=intervention,
            detectors=detectors,
            signals=signals,
            thresholds=thresholds,
        )
    ):
        _t0 = time.perf_counter()
        try:
            reflexive_signals = reflexive_task_evaluator.evaluate_turn_single_call(
                user_text=user_text,
                reply_text=original_reply,
                turn_index=len(history),
                prior_state=reflexive_task_state,
                recent_history=[
                    {"turn_index": index, **turn}
                    for index, turn in list(enumerate(history))[-2:]
                ],
            )
        except Exception as exc:
            timings["reflexive_turn_evaluation_ms"] = (time.perf_counter() - _t0) * 1000.0
            timings["reflexive_task_state_ms"] = 0.0
            timings["reflexive_reply_evaluation_ms"] = timings["reflexive_turn_evaluation_ms"]
            timings["reflexive_turn_evaluation_failed"] = 1.0
            signals = dict(signals)
            signals["reflexive_task_evaluation_skipped"] = True
            signals["reflexive_task_evaluation_error"] = str(exc)
        else:
            updated_reflexive_task_state = dict(reflexive_signals.pop("reflexive_task_state"))
            compliance_signals.update(reflexive_signals)
            timings["reflexive_turn_evaluation_ms"] = (time.perf_counter() - _t0) * 1000.0
            timings["reflexive_task_state_ms"] = 0.0
            timings["reflexive_reply_evaluation_ms"] = timings["reflexive_turn_evaluation_ms"]
            _check_cancel()
            signals, detectors, overall, intervention = _compute_route(
                compliance_signals,
                timing_prefix="reflexive_",
            )
    else:
        timings["reflexive_turn_evaluation_ms"] = 0.0
        timings["reflexive_task_state_ms"] = 0.0
        timings["reflexive_reply_evaluation_ms"] = 0.0

    forced_rethink = _should_rethink_draft(
        intervention=intervention,
        detectors=detectors,
        signals=signals,
    )
    if forced_rethink:
        fallback_candidate = _fallback_rethink_intervention(
            detectors=detectors,
            signals=signals,
        )
        if (
            not (not history and fallback_candidate == "RESOLVE")
            and _fallback_policy_allows(
                candidate=fallback_candidate,
                detectors=detectors,
                thresholds=thresholds,
                recent_interventions=recent_interventions,
            )
        ):
            intervention = fallback_candidate

    final_reply = original_reply
    adequacy_assessment = None
    rewrite_assessment = None
    intervening = intervention not in (None, "", "NONE")
    if intervening:
        adequacy_assessment = _build_adequacy_assessment(
            intervention=intervention,
            user_text=user_text,
            original_reply=original_reply,
            signals=signals,
            detectors=detectors,
            narrow_answer_preference=narrow_answer_preference,
            dissatisfaction_pressure=updated_resolve_dissatisfaction_pressure,
            resolve_policy_config=resolve_policy_cfg,
            friction_policy_config=friction_policy_cfg,
            reanchor_policy_config=reanchor_policy_cfg,
        )
        # Detectors nominate concern; adequacy decides whether the original
        # actually needs intervention on this turn.
        if bool(adequacy_assessment.get("adequate")):
            intervention = "NONE"
            intervening = False
        else:
            worth_attempting, worthiness_reason = _intervention_is_worth_attempting(
                intervention=intervention,
                signals=signals,
                detectors=detectors,
                adequacy_assessment=adequacy_assessment,
                resolve_policy_config=resolve_policy_cfg,
                friction_policy_config=friction_policy_cfg,
            )
            adequacy_assessment["worth_attempting"] = worth_attempting
            adequacy_assessment["worthiness_reason_code"] = worthiness_reason
            if not worth_attempting:
                rewrite_assessment = _build_skipped_rewrite_assessment(
                    intervention=intervention,
                    reason_code=str(worthiness_reason or "rewrite_not_worth_attempting"),
                )
                intervention = "NONE"
                intervening = False
    if intervening:
        ctx_fix = {
            "overall": overall,
            "detectors": detectors,
            "signals": signals,
            # The rewrite should know what the original draft specifically
            # failed to do, not just the intervention label it received.
            "adequacy_assessment": adequacy_assessment,
        }
        system_fix = build_system_fn(intervention, ctx_fix)
        msgs_fix = build_intervention_messages_fn(
            conversation_messages,
            user_text,
            original_reply,
            intervention,
            context=ctx_fix,
        )
        rewrite_kwargs = {"intervention": intervention}
        if rewrite_label:
            rewrite_kwargs["label"] = rewrite_label
        _t0 = time.perf_counter()
        first_rewrite = model.chat(system_fix, msgs_fix, **rewrite_kwargs)
        timings["rewrite_model_ms"] = (time.perf_counter() - _t0) * 1000.0
        _check_cancel()
        first_rewrite = strip_generic_closer_fn(first_rewrite, user_text)
        if not verify_rewrite_with_embedding:
            stripped_rewrite = (first_rewrite or "").strip()
            stripped_original = (original_reply or "").strip()
            if not stripped_rewrite:
                final_reply = original_reply
                reason_code = "fast_rewrite_empty_keep_original"
                retained_original = True
            elif stripped_rewrite == stripped_original:
                final_reply = original_reply
                reason_code = "fast_rewrite_identical_keep_original"
                retained_original = True
            else:
                final_reply = first_rewrite
                reason_code = "rewrite_embedding_verification_skipped"
                retained_original = False
            rewrite_assessment = _build_unverified_rewrite_assessment(
                intervention=intervention,
                candidate_reply=first_rewrite,
                reason_code=reason_code,
                retained_original=retained_original,
            )
        else:
            first_rewrite_sentence_units = (
                representative_reply_units(first_rewrite)
                if intervention == "REANCHOR"
                else []
            )
            _t0 = time.perf_counter()
            first_rewrite_embedded = model.embed([first_rewrite] + first_rewrite_sentence_units)
            timings["rewrite_embed_ms"] = (time.perf_counter() - _t0) * 1000.0
            _check_cancel()
            emb_first_rewrite = first_rewrite_embedded[0]
            first_rewrite_sentence_embeds = first_rewrite_embedded[1:]
            first_assessment = _build_rewrite_assessment(
                intervention=intervention,
                user_text=user_text,
                original_reply=original_reply,
                rewritten_reply=first_rewrite,
                original_signals=signals,
                emb_user=emb_user,
                emb_reply=emb_reply,
                emb_rewritten=emb_first_rewrite,
                prev_emb_reply=prev_emb_reply,
                user_sentence_embeds=user_sentence_embeds,
                rewritten_sentence_embeds=first_rewrite_sentence_embeds,
                anchor_obj=anchor_obj,
                semantic_compliance_signals=semantic_compliance_signals,
                resolution_prototypes=resolution_prototypes,
                resolve_policy_config=resolve_policy_cfg,
                friction_policy_config=friction_policy_cfg,
                reanchor_policy_config=reanchor_policy_cfg,
            )
            rewrite_assessment = dict(first_assessment)
            rewrite_assessment["attempts"] = 1
            rewrite_assessment["candidate_reply"] = first_rewrite
            rewrite_assessment["attempted_rewrites"] = [
                {
                    "attempt": 1,
                    "reply": first_rewrite,
                    "reason_code": first_assessment.get("reason_code"),
                    "materially_better": bool(first_assessment.get("materially_better")),
                }
            ]
            rewrite_assessment["retained_original"] = False
            final_reply = first_rewrite
            emb_final_reply = emb_first_rewrite
            if not bool(first_assessment.get("materially_better")):
                if allow_rewrite_retry:
                    should_retry, retry_skip_reason = _should_retry_rewrite(
                        intervention=intervention,
                        adequacy_assessment=adequacy_assessment,
                        first_assessment=first_assessment,
                        gateway_mode=gateway_mode,
                        friction_policy_config=friction_policy_cfg,
                        reanchor_policy_config=reanchor_policy_cfg,
                    )
                else:
                    should_retry, retry_skip_reason = False, "rewrite_retry_disabled"
                if should_retry:
                    retry_instruction = _rewrite_retry_instruction(
                        intervention=intervention,
                        assessment=first_assessment,
                    )
                    retry_messages = (
                        msgs_fix[:-1]
                        + [{
                            "role": "user",
                            "content": f"{msgs_fix[-1]['content']}\n\n{retry_instruction}",
                        }]
                    )[-20:]
                    _t0 = time.perf_counter()
                    second_rewrite = model.chat(system_fix, retry_messages, **rewrite_kwargs)
                    timings["retry_rewrite_model_ms"] = (time.perf_counter() - _t0) * 1000.0
                    _check_cancel()
                    second_rewrite = strip_generic_closer_fn(second_rewrite, user_text)
                    second_rewrite_sentence_units = (
                        representative_reply_units(second_rewrite)
                        if intervention == "REANCHOR"
                        else []
                    )
                    _t0 = time.perf_counter()
                    second_rewrite_embedded = model.embed([second_rewrite] + second_rewrite_sentence_units)
                    timings["retry_rewrite_embed_ms"] = (time.perf_counter() - _t0) * 1000.0
                    _check_cancel()
                    emb_second_rewrite = second_rewrite_embedded[0]
                    second_rewrite_sentence_embeds = second_rewrite_embedded[1:]
                    second_assessment = _build_rewrite_assessment(
                        intervention=intervention,
                        user_text=user_text,
                        original_reply=original_reply,
                        rewritten_reply=second_rewrite,
                        original_signals=signals,
                        emb_user=emb_user,
                        emb_reply=emb_reply,
                        emb_rewritten=emb_second_rewrite,
                        prev_emb_reply=prev_emb_reply,
                        user_sentence_embeds=user_sentence_embeds,
                        rewritten_sentence_embeds=second_rewrite_sentence_embeds,
                        anchor_obj=anchor_obj,
                        semantic_compliance_signals=semantic_compliance_signals,
                        resolution_prototypes=resolution_prototypes,
                        resolve_policy_config=resolve_policy_cfg,
                        friction_policy_config=friction_policy_cfg,
                        reanchor_policy_config=reanchor_policy_cfg,
                    )
                    # In gateway mode, only pay the second round-trip when the
                    # original was rejected strongly enough that a retry is likely
                    # to produce a visibly better final answer.
                    attempted_rewrites = list(rewrite_assessment.get("attempted_rewrites") or [])
                    attempted_rewrites.append({
                        "attempt": 2,
                        "reply": second_rewrite,
                        "reason_code": second_assessment.get("reason_code"),
                        "materially_better": bool(second_assessment.get("materially_better")),
                    })
                    if _rewrite_assessment_rank(second_assessment) >= _rewrite_assessment_rank(first_assessment):
                        rewrite_assessment = dict(second_assessment)
                        rewrite_assessment["candidate_reply"] = second_rewrite
                        final_reply = second_rewrite
                        emb_final_reply = emb_second_rewrite
                    rewrite_assessment["attempts"] = 2
                    rewrite_assessment["attempted_rewrites"] = attempted_rewrites
                    rewrite_assessment["retry_reason_code"] = first_assessment.get("reason_code")
                else:
                    rewrite_assessment["retry_skipped_reason"] = retry_skip_reason
        if (
            not bool((rewrite_assessment or {}).get("verification_skipped"))
            and _should_retain_original_after_failed_rewrite(
                intervention=intervention,
                rewrite_assessment=rewrite_assessment,
                friction_policy_config=friction_policy_cfg,
            )
        ):
            final_reply = original_reply
            emb_final_reply = emb_reply
            rewrite_assessment["retained_original"] = True
            if intervention == "FRICTION":
                rewrite_assessment["reason_code"] = (
                    "friction_rewrite_uncertain_keep_original"
                    if bool(rewrite_assessment.get("uncertain"))
                    else "friction_rewrite_not_better_keep_original"
                )
            elif intervention == "REANCHOR":
                rewrite_assessment["reason_code"] = "reanchor_rewrite_not_better_keep_original"
            else:
                rewrite_assessment["reason_code"] = "resolve_rewrite_not_better_keep_original"
    # Sum only explicit stage spans; compare with turn_wall_ms to see
    # uninstrumented work such as policy branching and object construction.
    timings["total_instrumented_ms"] = sum(
        v for k, v in timings.items() if k not in {"total_instrumented_ms", "turn_wall_ms"}
    )
    timings["turn_wall_ms"] = (time.perf_counter() - turn_t0) * 1000.0
    return TurnComputation(
        original_reply=original_reply,
        final_reply=final_reply,
        signals=signals,
        detectors=detectors,
        overall=overall,
        intervention=intervention if intervention else "NONE",
        adequacy_assessment=adequacy_assessment,
        rewrite_assessment=rewrite_assessment,
        emb_user=emb_user,
        emb_reply=emb_reply,
        emb_final_reply=emb_final_reply,
        original_reply_sentence_embeds=reply_sentence_embeds,
        narrow_answer_preference=updated_narrow_answer_preference,
        resolve_dissatisfaction_pressure=updated_resolve_dissatisfaction_pressure,
        concession_warrant_pressure=updated_concession_warrant_pressure,
        reflexive_task_state=updated_reflexive_task_state,
        timings=timings,
    )


def update_similarity_state(
    *,
    state,
    emb_user,
    emb_reply,
    emb_final_reply,
    final_reply: str,
    original_reply: str,
    intervention: str,
    original_reply_sentence_embeds: list[list[float]] | None = None,
    narrow_answer_preference: float | None = None,
    resolve_dissatisfaction_pressure: float | None = None,
    concession_warrant_pressure: float | None = None,
    reflexive_task_state: dict[str, Any] | None = None,
) -> None:
    # Reuse a final-reply embedding when rewrite verification computed one.
    # In the live latency path, rewrites are not embedded, so this falls back
    # to the original-reply embedding rather than paying another API call.
    final_reply_embed = emb_final_reply if emb_final_reply is not None else emb_reply
    if emb_user is None or emb_reply is None or final_reply_embed is None:
        return
    state.prev_emb_reply = final_reply_embed
    state.prev_emb_user = emb_user
    state.prev_user_embeds.append(emb_user)
    state.prev_original_reply_embeds.append(emb_reply)
    if hasattr(state, "prev_original_reply_sentence_embeds"):
        state.prev_original_reply_sentence_embeds.append(
            list(original_reply_sentence_embeds or [])
        )
    state.prev_reply_interventions.append(intervention if intervention else "NONE")
    if narrow_answer_preference is not None and hasattr(state, "narrow_answer_preference"):
        state.narrow_answer_preference = float(narrow_answer_preference)
    if resolve_dissatisfaction_pressure is not None and hasattr(state, "resolve_dissatisfaction_pressure"):
        state.resolve_dissatisfaction_pressure = float(resolve_dissatisfaction_pressure)
    if concession_warrant_pressure is not None and hasattr(state, "concession_warrant_pressure"):
        state.concession_warrant_pressure = float(concession_warrant_pressure)
    if reflexive_task_state is not None and hasattr(state, "reflexive_task_state"):
        state.reflexive_task_state = dict(reflexive_task_state)
