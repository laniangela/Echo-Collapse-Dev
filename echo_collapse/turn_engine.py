from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable
from .diagnostics import continuous_profile
from .model_client import LocalHashEmbedding
from .metrics import compute_signals, sampled_text_units

SEMANTIC_HISTORY_MAX = 7
SEMANTIC_HISTORY_SAMPLE_STEPS = (1, 2, 4, 7)


@dataclass
class TurnComputation:
    original_reply: str
    final_reply: str
    signals: dict[str, Any]
    profile: dict[str, Any]
    emb_user: list[float] | None
    emb_reply: list[float] | None
    emb_final_reply: list[float] | None
    original_reply_sentence_embeds: list[list[float]]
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
    prev_original_reply_sentence_embeds: Any = None
    history: list[dict[str, Any]] | None = None
    check_cancel: Callable[[], None] | None = None
    draft: str | None = None
    prev_final_reply_embeds: Any = None


def sampled_recent_embeds(history, *, steps: tuple[int, ...] = SEMANTIC_HISTORY_SAMPLE_STEPS) -> list[list[float] | None]:
    # Sample a few fixed recency bands instead of treating every older turn as
    # equally important. This keeps the signal interpretable while giving us a
    # short + medium horizon for recurrence-style comparisons.
    items = list(history or [])
    refs: list[list[float] | None] = []
    for step in steps:
        refs.append(items[-step] if len(items) >= step else None)
    return refs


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


def run_turn_sync(
    *, model, runtime_context: TurnRuntimeContext, anchor_obj, semantic_compliance_signals,
    semantic_user_signals, resolution_prototypes, task_coupling_anchor_obj=None,
) -> TurnComputation:
    """Generate or accept one draft and measure it without rewriting it."""
    turn_t0 = time.perf_counter()
    conversation_messages = runtime_context.conversation_messages
    user_text = runtime_context.user_text
    system_base = runtime_context.system_base
    prev_emb_reply = runtime_context.prev_emb_reply
    prev_emb_user = runtime_context.prev_emb_user
    prev_user_embeds = runtime_context.prev_user_embeds
    prev_original_reply_embeds = runtime_context.prev_original_reply_embeds
    prev_original_reply_sentence_embeds = runtime_context.prev_original_reply_sentence_embeds
    history = runtime_context.history or []
    check_cancel = runtime_context.check_cancel

    def _check_cancel() -> None:
        if check_cancel is not None:
            check_cancel()

    timings: dict[str, float] = {}
    _t0 = time.perf_counter()
    original_reply = runtime_context.draft
    if original_reply is None:
        original_reply = model.chat(system_base, conversation_messages)
    timings["draft_model_ms"] = (time.perf_counter() - _t0) * 1000.0
    _check_cancel()

    user_sentence_units, prompt_total = sampled_text_units(user_text)
    reply_sentence_units, reply_total = sampled_text_units(original_reply)
    task_pair_text = f"User asked:\n{user_text}\n\nAssistant replied:\n{original_reply}"
    include_task_anchor_pair = task_coupling_anchor_obj is not None
    embed_texts = [user_text, original_reply]
    if include_task_anchor_pair:
        embed_texts.append(task_pair_text)
    embed_texts += user_sentence_units + reply_sentence_units
    # Reuse exact inputs already in this batch, including single-unit regions.
    region_texts = ["\n".join(user_sentence_units)] + [
        "\n".join(reply_sentence_units[i:i + 2]) for i in (0, 2, 4)
    ]
    for text in region_texts:
        if text and text not in embed_texts:
            embed_texts.append(text)
    _t0 = time.perf_counter()
    embedded = model.embed(embed_texts)
    region_embeds = [embedded[embed_texts.index(text)] if text else None for text in region_texts]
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
    _t0 = time.perf_counter()
    prompt_matches = []
    signals = compute_signals(
        user_text,
        original_reply,
        emb_user=emb_user,
        emb_reply=emb_reply,
        prev_emb_reply=prev_emb_reply,
        prompt_matches=prompt_matches,
        prev_emb_user=prev_emb_user,
        prev_user_embeds=sampled_recent_embeds(prev_user_embeds),
        prev_final_reply_embeds=sampled_recent_embeds(runtime_context.prev_final_reply_embeds, steps=(1, 2)),
        region_embeds=region_embeds,
        prev_reply_embeds=sampled_recent_embeds(prev_original_reply_embeds),
        prev_user_text=(history[-1]["user"] if history else None),
        anchors_distance=anchor_distance,
        scope_correction_semantic_score=scope_correction_semantic_score,
        unresolved_need_semantic_score=unresolved_need_semantic_score,
        task_misalignment_feedback_score=task_misalignment_feedback_score,
        recap_restate_semantic_score=recap_restate_semantic_score,
        settled_state_ignored_semantic_score=settled_state_ignored_semantic_score,
        turn_resolution_score=original_turn_resolution_score,
        supplemental_signals=compliance_signals,
        user_sentence_embeds=user_sentence_embeds,
        reply_sentence_embeds=reply_sentence_embeds,
        prev_reply_sentence_embeds=sampled_recent_embeds(prev_original_reply_sentence_embeds, steps=(1,)),
        task_coupling_anchor_score=task_coupling_anchor_score,
    )
    timings["compute_signals_ms"] = (time.perf_counter() - _t0) * 1000
    _check_cancel()
    observed = dict(signals)
    if prev_emb_reply is None or prev_emb_user is None or (
        runtime_context.prev_final_reply_embeds and runtime_context.prev_final_reply_embeds[-1] is None
    ):
        observed["prompt_return_after_reply_score"] = None
    if not user_sentence_units or not reply_sentence_units:
        for metric in ("contact", "coverage", "density"):
            observed[f"sentence_alignment_{metric}_score"] = None
    assessment_vectors = [
        *embedded,
        *sampled_recent_embeds(prev_user_embeds, steps=(1, 2)),
        *sampled_recent_embeds(runtime_context.prev_final_reply_embeds, steps=(1, 2)),
    ]
    semantic = not any(isinstance(v, LocalHashEmbedding) for v in assessment_vectors)
    profile = continuous_profile(
        observed, prompt_units=len(user_sentence_units), reply_units=len(reply_sentence_units),
        semantic=semantic, prompt_total=prompt_total, reply_total=reply_total, prompt_matches=prompt_matches,
    )
    timings["turn_wall_ms"] = (time.perf_counter() - turn_t0) * 1000
    return TurnComputation(
        original_reply=original_reply, final_reply=original_reply, signals=signals,
        profile=profile, emb_user=emb_user, emb_reply=emb_reply, emb_final_reply=emb_final_reply,
        original_reply_sentence_embeds=reply_sentence_embeds, timings=timings,
    )


def update_similarity_state(
    *,
    state,
    emb_user,
    emb_reply,
    emb_final_reply,
    final_reply: str,
    original_reply: str,
    original_reply_sentence_embeds: list[list[float]] | None = None,
) -> None:
    final_reply_embed = emb_final_reply if emb_final_reply is not None else emb_reply
    if emb_user is None or emb_reply is None or final_reply_embed is None:
        return
    state.prev_emb_reply = final_reply_embed
    state.prev_emb_user = emb_user
    state.prev_user_embeds.append(emb_user)
    state.prev_original_reply_embeds.append(emb_reply)
    if getattr(state, "prev_final_reply_embeds", None) is not None:
        # An unavailable delivered vector keeps its place in history.
        state.prev_final_reply_embeds.append(emb_reply if final_reply == original_reply else emb_final_reply)
    if hasattr(state, "prev_original_reply_sentence_embeds"):
        state.prev_original_reply_sentence_embeds.append(
            list(original_reply_sentence_embeds or [])
        )
