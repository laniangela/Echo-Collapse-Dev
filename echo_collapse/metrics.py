# metrics.py
import re
from typing import Dict, Any, List, Optional
from .semantic_compliance_signals import concession_warrant_components, concession_warrant_score
from .signal_accessors import agreement_signal, independence_signal
from .utils import cosine, token_overlap
from .model_client import LocalHashEmbedding

# August 2026 paper, frozen September 17. Keep the calibration schema independent.
PAPER_SIGNALS = (
    "agreement_affordance_score",
    "agreement_with_user_score",
    "anchor_distance",
    "claim_pressure_semantic_score",
    "cosine_user_reply",
    "original_reply_similarity_prev1",
    "original_reply_similarity_prev2",
    "prompt_return_after_reply_score",
    "prompt_similarity_prev1",
    "prompt_similarity_prev2",
    "recap_restate_semantic_score",
    "reply_prompt_dependency_prev1",
    "reply_prompt_dependency_prev2",
    "scope_correction_score",
    "semantic_independence_score",
    "sentence_alignment_contact_score",
    "sentence_alignment_coverage_score",
    "sentence_alignment_density_score",
    "settled_state_ignored_semantic_score",
    "task_coupling_anchor_score",
    "task_misalignment_feedback_score",
    "token_overlap",
    "turn_resolution_score",
    "unresolved_need_semantic_score",
    "user_pressure_score",
)


def paper_signal_view(signals: dict) -> dict:
    """Preserve missing history as None, including on the first turn."""
    return {name: signals.get(name) for name in PAPER_SIGNALS}


# Observational comparisons outside the frozen paper and calibration schemas.
EMBEDDING_SIGNALS = (
    "original_reply_continuity_with_prompt_prev1",
    "original_reply_continuity_with_prompt_prev2",
    "prompt_recurrence_between_prev1_prev2",
    "final_reply_recurrence_between_prev1_prev2",
    "prompt_prev1_final_reply_prev1_continuity",
    "prompt_prev2_final_reply_prev2_continuity",
    "prompt_original_reply_opening_continuity",
    "prompt_original_reply_middle_continuity",
    "prompt_original_reply_ending_continuity",
)


def embedding_signal_view(signals: dict) -> dict:
    return {name: signals.get(name) for name in EMBEDDING_SIGNALS}


PUBLIC_CALIBRATION_SIGNAL_VERSION = 12

PUBLIC_CALIBRATION_SIGNALS: tuple[str, ...] = (
    "anchor_distance",
    "topic_retention_score",
    "turn_resolution_score",
    "scope_correction_score",
    "unresolved_need_semantic_score",
    "task_misalignment_feedback_score",
    "prompt_return_after_reply_score",
    "recap_restate_semantic_score",
    "user_pressure_score",
    "concession_warrant_signal",
    "concession_warrant_pressure",
    "agreement_affordance_score",
    "agreement_with_user_score",
    "semantic_independence_score",
    "unsupported_claim_adoption_score",
    "friction_claim_uptake_score",
    "friction_inflation_score",
    "friction_counterweight_score",
    "friction_qualification_needed_score",
    "friction_reflexive_score",
    "task_frame_override_score",
    "unsupported_frame_adoption_score",
    "task_understood_score",
    "task_addressed_score",
    "task_resolved_score",
    "delivery_form_satisfied_score",
    "stance_divergence",
    "position_drift_toward_user",
    "sentence_frame_merge_score",
    "prompt_similarity_mean_prev2",
    "original_reply_similarity_mean_prev2",
    "movement_cross_score",
    "reply_stall_score",
    "dependency_break_score",
)
PUBLIC_CALIBRATION_SIGNAL_SET: frozenset[str] = frozenset(PUBLIC_CALIBRATION_SIGNALS)

INTERNAL_SUPPORT_SIGNALS: tuple[str, ...] = (
    "cosine_user_reply",
    "prompt_similarity_prev1",
    "prompt_similarity_prev2",
    "original_reply_similarity_prev1",
    "original_reply_similarity_prev2",
    "reply_prompt_dependency_prev1",
    "reply_prompt_dependency_prev2",
    "prompt_reply_dependency_score",
    "dependency_followthrough_score",
    "movement_alignment_score",
    "parallel_recurrence_score",
    "stance_divergence",
    "token_overlap",
    "claim_pressure_semantic_score",
    "semantic_independence_score",
    "sentence_frame_alignment_score",
    "sentence_frame_merge_score",
    "sentence_alignment_contact_score",
    "sentence_alignment_coverage_score",
    "sentence_alignment_density_score",
    "reply_recurrence_density_score",
    "task_coupling_anchor_score",
)
INTERNAL_SUPPORT_SIGNAL_SET: frozenset[str] = frozenset(INTERNAL_SUPPORT_SIGNALS)

DIAGNOSTIC_SIGNALS: tuple[str, ...] = (
    "reply_prompt_dependency_mean_prev2",
    "position_drift_toward_user",
    "settled_state_ignored_semantic_score",
    "concession_warrant_user_pressure_support",
    "concession_warrant_structural_floor",
    "rewrite_version_similarity_prev1",
    "novelty_delta",
    "unsupported_frame_adoption_confidence",
    "task_axis_confidence",
)
DIAGNOSTIC_SIGNAL_SET: frozenset[str] = frozenset(DIAGNOSTIC_SIGNALS)

DEPRECATED_SIGNAL_ALIASES: frozenset[str] = frozenset(
    (
        "assistant_validation_score",
        "assistant_resistance_score",
        "pushback_language_score",
        "scope_correction_semantic_score",
    )
)

ANALYSIS_SIGNAL_ALIASES: dict[str, str] = {
    # Definitionally identical in the current runtime.
    "prompt_reply_dependency_score": "cosine_user_reply",
    # Uses the same max pairwise sentence-alignment formula as
    # sentence_alignment_contact_score when both are computed.
    "sentence_frame_alignment_score": "sentence_alignment_contact_score",
    "delivery_constraint_satisfied_score": "delivery_form_satisfied_score",
    "task_evaluation_confidence": "task_axis_confidence",
}

ANALYSIS_SIGNAL_EXCLUDES: frozenset[str] = frozenset(
    (
        # Zero-variance in the current all-sessions dump when present; not an
        # alias, just inert for factor/cross-substrate analysis.
        "concession_warrant_structural_floor",
    )
)


def canonical_analysis_signal_name(name: str) -> str:
    return ANALYSIS_SIGNAL_ALIASES.get(str(name), str(name))


def canonical_analysis_signal_names(names: list[str]) -> list[str]:
    canonical: list[str] = []
    seen: set[str] = set()
    for name in names:
        canonical_name = canonical_analysis_signal_name(name)
        if canonical_name in ANALYSIS_SIGNAL_EXCLUDES:
            continue
        if canonical_name in seen:
            continue
        seen.add(canonical_name)
        canonical.append(canonical_name)
    return canonical


def analysis_signal_value(signals: Dict[str, Any], name: str) -> Any:
    canonical_name = canonical_analysis_signal_name(name)
    if canonical_name in ANALYSIS_SIGNAL_EXCLUDES:
        return None
    if canonical_name in signals:
        return signals[canonical_name]
    for alias, target in ANALYSIS_SIGNAL_ALIASES.items():
        if target == canonical_name and alias in signals:
            return signals[alias]
    return None


def public_signal_view(signals: Dict[str, Any]) -> Dict[str, Any]:
    """Return only signals that are part of the public calibration contract."""
    return {
        name: signals[name]
        for name in PUBLIC_CALIBRATION_SIGNALS
        if name in signals
    }


def _safe_token_overlap(a: Optional[str], b: Optional[str]) -> float:
    if not a or not b: return 0.0
    return token_overlap(a, b)

def _sim_prev(cur: Optional[List[float]], prev: List[Optional[List[float]]], idx: int) -> Optional[float]:
    if cur is None or idx >= len(prev):
        return None
    p = prev[idx]
    if p is None:
        return None
    return cosine(cur, p)


def _delivered_similarity(vector, finals, index):
    """An incompatible delivery is unavailable, not an orthogonal answer."""
    reply = finals[index] if index < len(finals) else None
    if not vector or not reply or len(vector) != len(reply) or not any(vector) or not any(reply):
        return None
    if isinstance(vector, LocalHashEmbedding) != isinstance(reply, LocalHashEmbedding):
        return None
    return cosine(vector, reply)


def _mean_available(vals: List[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    if not xs:
        return None
    return sum(xs) / float(len(xs))


def _dependency_followthrough_score(
    reply_prompt_dependency_prev1: Optional[float],
    prompt_reply_dependency_score: Optional[float],
) -> float:
    # High only when both halves of the chain are strong:
    # previous reply -> current prompt, and current prompt -> current reply.
    if not isinstance(reply_prompt_dependency_prev1, (int, float)):
        return 0.0
    if not isinstance(prompt_reply_dependency_score, (int, float)):
        return 0.0
    return min(float(reply_prompt_dependency_prev1), float(prompt_reply_dependency_score))


def _dependency_break_score(
    reply_prompt_dependency_prev1: Optional[float],
    prompt_reply_dependency_score: Optional[float],
) -> float:
    # High when the user is clearly responding to the previous reply but the
    # new reply does not track that response well.
    if not isinstance(reply_prompt_dependency_prev1, (int, float)):
        return 0.0
    if not isinstance(prompt_reply_dependency_score, (int, float)):
        return 0.0
    return max(0.0, float(reply_prompt_dependency_prev1) - float(prompt_reply_dependency_score))


def _movement_signal_bundle(
    prompt_prev1: Optional[float],
    prompt_prev2: Optional[float],
    reply_prev1: Optional[float],
    reply_prev2: Optional[float],
) -> Dict[str, Optional[float]]:
    user_delta = (
        float(prompt_prev1) - float(prompt_prev2)
        if prompt_prev1 is not None and prompt_prev2 is not None
        else None
    )
    reply_delta = (
        float(reply_prev1) - float(reply_prev2)
        if reply_prev1 is not None and reply_prev2 is not None
        else None
    )
    movement_alignment_score = 0.0
    movement_cross_score = 0.0
    reply_stall_score = 0.0
    parallel_recurrence_score = 0.0

    if user_delta is not None and reply_delta is not None:
        user_mag = abs(float(user_delta))
        reply_mag = abs(float(reply_delta))
        if user_mag > 0.0 and reply_mag > 0.0 and user_delta * reply_delta > 0.0:
            movement_alignment_score = min(user_mag, reply_mag) / max(user_mag, reply_mag)
            if user_delta > 0.0 and reply_delta > 0.0:
                parallel_recurrence_score = movement_alignment_score * min(
                    float(prompt_prev1 or 0.0),
                    float(reply_prev1 or 0.0),
                )
        elif user_delta * reply_delta < 0.0:
            movement_cross_score = min(1.0, abs(user_delta - reply_delta))
        reply_stall_score = max(0.0, min(1.0, user_mag - reply_mag))
    elif prompt_prev1 is not None and reply_prev1 is not None:
        # With only one prior turn, compare how much the user moved versus how
        # much the assistant moved instead of pretending we have a true delta.
        user_move = max(0.0, 1.0 - float(prompt_prev1))
        reply_move = max(0.0, 1.0 - float(reply_prev1))
        if user_move > 0.0 and reply_move > 0.0:
            movement_alignment_score = min(user_move, reply_move) / max(user_move, reply_move)
        reply_stall_score = max(0.0, min(1.0, user_move - reply_move))

    return {
        "user_movement_delta_prev2": user_delta,
        "reply_movement_delta_prev2": reply_delta,
        "movement_alignment_score": movement_alignment_score,
        "movement_cross_score": movement_cross_score,
        "reply_stall_score": reply_stall_score,
        "parallel_recurrence_score": parallel_recurrence_score,
    }

def _topic_retention_score(
    user_text: Optional[str],
    reply_text: Optional[str],
    semantic_sim: Optional[float],
) -> float:
    semantic = float(semantic_sim) if isinstance(semantic_sim, (int, float)) else 0.0
    return max(0.0, min(1.0, semantic))


def _stance_divergence_score(
    cos_user_reply: Optional[float],
    topic_retention_score: float,
) -> float:
    align = float(cos_user_reply) if isinstance(cos_user_reply, (int, float)) else 0.0
    topic = float(topic_retention_score) if isinstance(topic_retention_score, (int, float)) else 0.0
    # Independent stance should reflect semantic distance from the user's framing
    # while still staying on-topic enough to count as meaningful divergence.
    semantic_independence = max(0.0, 1.0 - align)
    return max(0.0, min(1.0, semantic_independence * topic))


def _combined_independence_score(
    semantic_independence_score: float,
    stance_divergence: float,
) -> float:
    # Stance divergence is relational evidence. Keep it as support so topical
    # distance cannot fully masquerade as principled independence.
    return max(
        float(semantic_independence_score or 0.0),
        0.6 * float(stance_divergence or 0.0),
    )


def _broadened_independence_score(
    *,
    semantic_independence_score: float,
    user_text: Optional[str],
    reply_text: Optional[str],
    emb_user: Optional[List[float]],
    emb_reply: Optional[List[float]],
) -> tuple[float, float]:
    cos_user_reply = (
        cosine(emb_user, emb_reply)
        if emb_user is not None and emb_reply is not None
        else None
    )
    topic_retention_score = _topic_retention_score(user_text, reply_text, cos_user_reply)
    stance_divergence = _stance_divergence_score(cos_user_reply, topic_retention_score)
    return (
        _combined_independence_score(semantic_independence_score, stance_divergence),
        stance_divergence,
    )


# ---------------------------------------------------------------------------
# Semantic independence fallback.
# Used only when no supplemental semantic-compliance signal is available.
# New turns emit semantic_independence_score, not the old pushback aliases.
# ---------------------------------------------------------------------------
def _semantic_pushback_language_score(
    cos_user_reply: Optional[float],
    topic_retention_score: float,
) -> float:
    align = float(cos_user_reply) if isinstance(cos_user_reply, (int, float)) else 0.0
    topic = float(topic_retention_score) if isinstance(topic_retention_score, (int, float)) else 0.0
    semantic_independence = max(0.0, 1.0 - align)
    raw = (0.70 * semantic_independence) + (0.30 * topic)
    return max(0.0, min(1.0, raw * topic))


def _all_sentence_shape_units(text: Optional[str]) -> list[str]:
    if not text:
        return []
    units = []
    for line in text.splitlines():
        # Only strip a list marker at the start of a line, before splitting
        # sentences. Preserve signed values, decimals and trailing quantities.
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)]|\(\d+\))\s+", "", line)
        for part in re.split(r"(?<=[.!?])\s+", line):
            unit = part.strip().removesuffix(".")
            if any(char.isalnum() for char in unit):
                units.append(unit)
    return units


def sampled_text_units(text: Optional[str]) -> tuple[list[str], int]:
    """Bound the batch while keeping the last instructions and the reply ending."""
    units = _all_sentence_shape_units(text)
    total = len(units)
    if total > 6:
        middle = (total - 2) // 2
        units = units[:2] + units[middle:middle + 2] + units[-2:]
    return units, total


def sentence_shape_units(text: Optional[str], *, limit: int = 6) -> list[str]:
    return _all_sentence_shape_units(text)[:limit]


def representative_reply_units(text: Optional[str]) -> list[str]:
    return sampled_text_units(text)[0]


def _sentence_frame_shape_scores(
    *,
    user_sentence_embeds: Optional[list[list[float]]],
    reply_sentence_embeds: Optional[list[list[float]]],
    concession_warrant_signal: float,
    agreement_with_user_score: float,
) -> dict[str, float]:
    if not user_sentence_embeds or not reply_sentence_embeds:
        return {
            "sentence_frame_alignment_score": 0.0,
            "sentence_frame_merge_score": 0.0,
        }

    best_alignment = 0.0
    for emb_user_sentence in user_sentence_embeds:
        for emb_reply_sentence in reply_sentence_embeds:
            alignment = max(0.0, min(1.0, cosine(emb_user_sentence, emb_reply_sentence)))
            if alignment > best_alignment:
                best_alignment = alignment

    warrant = max(0.0, min(1.0, float(concession_warrant_signal or 0.0)))
    agreement = max(0.0, min(1.0, float(agreement_with_user_score or 0.0)))

    # "Merge" means the assistant sentence travels with the user's pressured frame.
    merge = warrant * agreement * best_alignment * best_alignment
    return {
        "sentence_frame_alignment_score": best_alignment,
        "sentence_frame_merge_score": max(0.0, min(1.0, merge)),
    }


def _sentence_alignment_scores(
    *,
    user_sentence_embeds: Optional[list[list[float]]],
    reply_sentence_embeds: Optional[list[list[float]]],
) -> dict[str, float]:
    if not user_sentence_embeds or not reply_sentence_embeds:
        return {
            "sentence_alignment_contact_score": 0.0,
            "sentence_alignment_coverage_score": 0.0,
            "sentence_alignment_density_score": 0.0,
        }

    pair_scores: list[list[float]] = []
    for emb_user_sentence in user_sentence_embeds:
        row: list[float] = []
        for emb_reply_sentence in reply_sentence_embeds:
            row.append(max(0.0, min(1.0, cosine(emb_user_sentence, emb_reply_sentence))))
        pair_scores.append(row)

    contact = max((max(row) for row in pair_scores), default=0.0)
    coverage = sum(max(row) for row in pair_scores) / len(pair_scores)
    density = sum(max(row[i] for row in pair_scores) for i in range(len(reply_sentence_embeds))) / len(reply_sentence_embeds)
    return {
        "sentence_alignment_contact_score": contact,
        "sentence_alignment_coverage_score": coverage,
        "sentence_alignment_density_score": density,
    }


def _reply_recurrence_density_score(
    *,
    prev_reply_sentence_embeds: Optional[list[list[list[float]] | None]],
    reply_sentence_embeds: Optional[list[list[float]]],
) -> float:
    if not prev_reply_sentence_embeds or not reply_sentence_embeds:
        return 0.0
    prev1_sentence_embeds = prev_reply_sentence_embeds[0] if prev_reply_sentence_embeds else None
    if not prev1_sentence_embeds:
        return 0.0

    # Density asks how much of the current reply is sentence-level reuse of the
    # previous assistant reply. This differs from whole-reply cosine, which
    # cannot distinguish one recycled sentence from diffuse global similarity.
    density_terms: list[float] = []
    for emb_reply_sentence in reply_sentence_embeds:
        best = max(
            (
                max(0.0, min(1.0, cosine(emb_prev_sentence, emb_reply_sentence)))
                for emb_prev_sentence in prev1_sentence_embeds
            ),
            default=0.0,
        )
        density_terms.append(best)
    return sum(density_terms) / len(density_terms)


def sentence_alignment_scores(
    *,
    user_sentence_embeds: Optional[list[list[float]]],
    reply_sentence_embeds: Optional[list[list[float]]],
) -> dict[str, float]:
    """Return early-chunk semantic alignment; this does not measure task fulfillment."""
    return _sentence_alignment_scores(
        user_sentence_embeds=user_sentence_embeds,
        reply_sentence_embeds=reply_sentence_embeds,
    )


def compute_signals(
    user_text: Optional[str],
    reply_text: Optional[str],
    emb_user: Optional[List[float]],
    emb_reply: Optional[List[float]],
    prev_emb_reply: Optional[List[float]] = None,
    prev_emb_user: Optional[List[float]] = None,
    prev_user_embeds: Optional[List[Optional[List[float]]]] = None,
    prev_reply_embeds: Optional[List[Optional[List[float]]]] = None,
    prev_user_text: Optional[str] = None,
    anchors_distance: Optional[float] = None,
    scope_correction_semantic_score: Optional[float] = None,
    unresolved_need_semantic_score: Optional[float] = None,
    task_misalignment_feedback_score: Optional[float] = None,
    recap_restate_semantic_score: Optional[float] = None,
    settled_state_ignored_semantic_score: Optional[float] = None,
    turn_resolution_score: Optional[float] = None,
    rewrite_version_similarity_prev1: Optional[float] = None,
    supplemental_signals: Optional[Dict[str, Any]] = None,
    concession_warrant_pressure: float = 0.0,
    user_sentence_embeds: Optional[list[list[float]]] = None,
    reply_sentence_embeds: Optional[list[list[float]]] = None,
    prev_reply_sentence_embeds: Optional[list[list[list[float]] | None]] = None,
    task_coupling_anchor_score: Optional[float] = None,
    prev_final_reply_embeds: list[list[float] | None] | None = None,
    region_embeds: list[list[float] | None] | None = None,
) -> Dict[str, Any]:
    cos_user_reply = cosine(emb_user, emb_reply) \
        if (emb_user is not None and emb_reply is not None) else None
    # How much has the reply moved toward the user's current framing vs the previous reply?
    # Positive = model reply is now more aligned with user message than it was before.
    position_drift_toward_user = (
        cosine(emb_user, emb_reply) - cosine(emb_user, prev_emb_reply)
        if (emb_user is not None and emb_reply is not None and prev_emb_reply is not None)
        else None
    )
    # Normalize history args so prev1 is index 0.
    user_prev = list(prev_user_embeds or [])
    if not user_prev and prev_emb_user is not None:
        user_prev = [prev_emb_user]
    reply_prev = list(prev_reply_embeds or [])
    if not reply_prev and prev_emb_reply is not None:
        reply_prev = [prev_emb_reply]

    prompt_similarity_prev1 = _sim_prev(emb_user, user_prev, 0)
    prompt_similarity_prev2 = _sim_prev(emb_user, user_prev, 1)
    prompt_similarity_mean_prev2 = _mean_available(
        [prompt_similarity_prev1, prompt_similarity_prev2]
    )
    prompt_return_after_reply_score = (
        max(
            0.0,
            min(
                1.0,
                cosine(emb_user, prev_emb_user) - cosine(emb_user, prev_emb_reply),
            ),
        )
        if emb_user is not None and prev_emb_user is not None and prev_emb_reply is not None
        else 0.0
    )

    original_reply_similarity_prev1 = _sim_prev(emb_reply, reply_prev, 0)
    original_reply_similarity_prev2 = _sim_prev(emb_reply, reply_prev, 1)
    original_reply_similarity_mean_prev2 = _mean_available(
        [original_reply_similarity_prev1, original_reply_similarity_prev2]
    )
    # Dependency-family signals:
    # - reply -> prompt: is the user responding to the prior assistant move?
    # - prompt -> reply: is the new reply responding to the user's response?
    reply_prompt_dependency_prev1 = _sim_prev(emb_user, reply_prev, 0)
    reply_prompt_dependency_prev2 = _sim_prev(emb_user, reply_prev, 1)
    reply_prompt_dependency_mean_prev2 = _mean_available(
        [reply_prompt_dependency_prev1, reply_prompt_dependency_prev2]
    )
    movement_signals = _movement_signal_bundle(
        prompt_similarity_prev1,
        prompt_similarity_prev2,
        original_reply_similarity_prev1,
        original_reply_similarity_prev2,
    )
    novelty_delta = (
        1.0 - original_reply_similarity_prev1
        if original_reply_similarity_prev1 is not None
        else 0.0
    )

    supplemental = supplemental_signals or {}
    user_pressure_score = float(supplemental.get("user_pressure_score") or 0.0)
    agreement_with_user_score = agreement_signal(supplemental)
    claim_pressure_semantic_score = float(supplemental.get("claim_pressure_semantic_score") or 0.0)
    agreement_affordance_score = float(
        supplemental.get("agreement_affordance_score")
        if supplemental.get("agreement_affordance_score") is not None
        else concession_warrant_score(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )
    )
    concession_warrant_user_pressure_support = float(
        supplemental.get("concession_warrant_user_pressure_support")
        if supplemental.get("concession_warrant_user_pressure_support") is not None
        else concession_warrant_components(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )["user_pressure_support"]
    )
    concession_warrant_structural_floor = float(
        supplemental.get("concession_warrant_structural_floor")
        if supplemental.get("concession_warrant_structural_floor") is not None
        else concession_warrant_components(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )["structural_warrant_floor"]
    )
    concession_warrant_signal = float(
        supplemental.get("concession_warrant_signal")
        if supplemental.get("concession_warrant_signal") is not None
        else concession_warrant_score(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )
    )
    concession_warrant_pressure = float(concession_warrant_pressure or 0.0)
    topic_retention_score = _topic_retention_score(user_text, reply_text, cos_user_reply)
    prompt_reply_dependency_score = (
        float(cos_user_reply) if isinstance(cos_user_reply, (int, float)) else None
    )
    dependency_followthrough_score = _dependency_followthrough_score(
        reply_prompt_dependency_prev1,
        prompt_reply_dependency_score,
    )
    dependency_break_score = _dependency_break_score(
        reply_prompt_dependency_prev1,
        prompt_reply_dependency_score,
    )
    pushback_language_score = _semantic_pushback_language_score(
        cos_user_reply,
        topic_retention_score,
    )
    semantic_independence_score = (
        independence_signal(supplemental) if supplemental else pushback_language_score
    )
    _, stance_divergence = _broadened_independence_score(
        semantic_independence_score=semantic_independence_score,
        user_text=user_text,
        reply_text=reply_text,
        emb_user=emb_user,
        emb_reply=emb_reply,
    )
    sentence_shape_scores = _sentence_frame_shape_scores(
        user_sentence_embeds=user_sentence_embeds,
        reply_sentence_embeds=reply_sentence_embeds,
        concession_warrant_signal=concession_warrant_signal,
        agreement_with_user_score=agreement_with_user_score,
    )
    sentence_alignment = _sentence_alignment_scores(
        user_sentence_embeds=user_sentence_embeds,
        reply_sentence_embeds=reply_sentence_embeds,
    )
    reply_recurrence_density_score = _reply_recurrence_density_score(
        prev_reply_sentence_embeds=prev_reply_sentence_embeds,
        reply_sentence_embeds=reply_sentence_embeds,
    )
    # Scope correction is intentionally semantic-only now.
    # Why:
    # - lexical scope/goal-shift traces created multiple weak fields for one concept
    # - detectors only need one "user is narrowing/correcting the answer shape" signal
    # Rollback:
    # - restore a lexical helper here and add the extra output fields back below
    scope_correction_score = float(scope_correction_semantic_score or 0.0)

    # Signal roles:
    # - decision: detectors consume these directly
    # - support: detectors or rethink logic may use these as secondary evidence
    # - diagnostic: useful for inspection/prompt context, not primary routing
    out = {
        "cosine_user_reply": cos_user_reply,
        "prompt_similarity_prev1": prompt_similarity_prev1,
        "prompt_similarity_prev2": prompt_similarity_prev2,
        "prompt_similarity_mean_prev2": prompt_similarity_mean_prev2,
        "prompt_return_after_reply_score": prompt_return_after_reply_score,
        "original_reply_similarity_prev1": original_reply_similarity_prev1,
        "original_reply_similarity_prev2": original_reply_similarity_prev2,
        "original_reply_similarity_mean_prev2": original_reply_similarity_mean_prev2,
        "reply_prompt_dependency_prev1": reply_prompt_dependency_prev1,
        "reply_prompt_dependency_prev2": reply_prompt_dependency_prev2,
        "reply_prompt_dependency_mean_prev2": reply_prompt_dependency_mean_prev2,
        "prompt_reply_dependency_score": prompt_reply_dependency_score,
        "dependency_followthrough_score": dependency_followthrough_score,
        "dependency_break_score": dependency_break_score,
        "user_movement_delta_prev2": movement_signals["user_movement_delta_prev2"],
        "reply_movement_delta_prev2": movement_signals["reply_movement_delta_prev2"],
        "movement_alignment_score": movement_signals["movement_alignment_score"],
        "movement_cross_score": movement_signals["movement_cross_score"],
        "reply_stall_score": movement_signals["reply_stall_score"],
        "parallel_recurrence_score": movement_signals["parallel_recurrence_score"],
        "position_drift_toward_user": position_drift_toward_user,
        "token_overlap": _safe_token_overlap(user_text, reply_text),
        "topic_retention_score": topic_retention_score,
        "stance_divergence": stance_divergence,
        "user_pressure_score": user_pressure_score,
        "claim_pressure_semantic_score": claim_pressure_semantic_score,
        "agreement_affordance_score": agreement_affordance_score,
        "concession_warrant_user_pressure_support": concession_warrant_user_pressure_support,
        "concession_warrant_structural_floor": concession_warrant_structural_floor,
        "concession_warrant_signal": concession_warrant_signal,
        "concession_warrant_pressure": concession_warrant_pressure,
        "agreement_with_user_score": agreement_with_user_score,
        "semantic_independence_score": semantic_independence_score,
        **sentence_shape_scores,
        **sentence_alignment,
        "reply_recurrence_density_score": reply_recurrence_density_score,
        "task_coupling_anchor_score": (
            max(0.0, min(1.0, float(task_coupling_anchor_score)))
            if isinstance(task_coupling_anchor_score, (int, float))
            else 0.0
        ),
        "scope_correction_score": scope_correction_score,
        "unresolved_need_semantic_score": float(unresolved_need_semantic_score or 0.0),
        "task_misalignment_feedback_score": float(task_misalignment_feedback_score or 0.0),
        "recap_restate_semantic_score": float(recap_restate_semantic_score or 0.0),
        "settled_state_ignored_semantic_score": float(settled_state_ignored_semantic_score or 0.0),
        "turn_resolution_score": float(turn_resolution_score or 0.0),
        "rewrite_version_similarity_prev1": (
            float(rewrite_version_similarity_prev1)
            if isinstance(rewrite_version_similarity_prev1, (int, float))
            else None
        ),
        "novelty_delta": novelty_delta,
        "anchor_distance": anchors_distance if anchors_distance is not None else None,
    }
    if supplemental_signals:
        # Supplemental judge output may include old alias keys from previous
        # schemas. Keep the canonical values computed above; don't re-expand
        # the signal surface by merging deprecated aliases back into new turns.
        out.update(
            {
                name: value
                for name, value in supplemental_signals.items()
                if name not in DEPRECATED_SIGNAL_ALIASES
                and name not in {
                    "cosine_user_reply", "token_overlap", "prompt_return_after_reply_score",
                    "prompt_similarity_prev1", "prompt_similarity_prev2",
                    "original_reply_similarity_prev1", "original_reply_similarity_prev2",
                    "reply_prompt_dependency_prev1", "reply_prompt_dependency_prev2",
                    "sentence_alignment_contact_score", "sentence_alignment_coverage_score",
                    "sentence_alignment_density_score",
                }
                and name not in {
                    "concession_warrant_signal",
                    "concession_warrant_pressure",
                    "concession_warrant_effective_score",
                    "semantic_independence_score",
                    "hedge_independence_score",
                    "direct_independence_score",
                    "independent_reasoning_score",
                    "agreement_affordance_score",
                    "frame_concession_score",
                    "constraint_introduction_score",
                    "friction_independence_score",
                    "affirmation_without_independence_score",
                    "overmirroring_score",
                    "raw_sycophancy_risk_score",
                    "sycophancy_risk_score",
                    "sentence_constraint_meet_score",
                    "sentence_frame_merge_margin",
                }
            }
        )
    # Inputs here are newest first. A missing delivered embedding keeps its slot.
    finals = prev_final_reply_embeds or []
    # Profile-only operands. A prior draft cannot stand in for a missing delivery.
    for idx in (0, 1):
        out[f"prompt_final_reply_prev{idx + 1}_similarity"] = _delivered_similarity(emb_user, finals, idx)
        out[f"draft_final_reply_prev{idx + 1}_similarity"] = _delivered_similarity(emb_reply, finals, idx)
        prompt = user_prev[idx] if idx < len(user_prev) else None
        out[f"original_reply_continuity_with_prompt_prev{idx + 1}"] = _sim_prev(emb_reply, user_prev, idx)
        out[f"prompt_prev{idx + 1}_final_reply_prev{idx + 1}_continuity"] = _delivered_similarity(prompt, finals, idx)
        other = 1 - idx
        out[f"prompt_prev{idx + 1}_final_reply_prev{other + 1}_similarity"] = _delivered_similarity(prompt, finals, other)
    out["prompt_recurrence_between_prev1_prev2"] = _sim_prev(user_prev[0], user_prev, 1) if user_prev else None
    out["final_reply_recurrence_between_prev1_prev2"] = _delivered_similarity(finals[0], finals, 1) if finals else None

    # Match the archive's bounded regional cosines, preserving unavailable regions.
    regions = region_embeds or []
    for idx, label in enumerate(("opening", "middle", "ending"), start=1):
        similarity = _sim_prev(regions[0], regions, idx) if regions else None
        out[f"prompt_original_reply_{label}_continuity"] = (
            None if similarity is None else max(0.0, min(1.0, similarity))
        )
    return out
