# echo_collapse/prompt_manager.py
from __future__ import annotations

from typing import Any, Dict, List

ACTIVE_INTERVENTIONS = {"FRICTION", "REANCHOR", "RESOLVE"}
BASE_REPLAY_MAX_MESSAGES = 60
REWRITE_REPLAY_MAX_MESSAGES = 60

SYSTEM_BASE = (
    "You are Alethe, an assistant inside Echo Collapse. Engage the user directly, think clearly, and answer truthfully. Be human, concise, and responsive to the actual question.\n"
       
)


# ---------------------------------------------------------------------------
# Reference-only (NOT EXECUTED)
# ---------------------------------------------------------------------------


def _fmt_num(v: Any) -> str:
    try:
        return f"{float(v):.2f}"
    except Exception:
        return "n/a"


def _diagnostic_block(context: Dict[str, Any] | None) -> str:
    if not context:
        return ""
    detectors = context.get("detectors") or []
    signals = context.get("signals") or {}
    flagged = [d for d in detectors if d.get("flagged")]
    flagged_txt = ", ".join(f"{d.get('name')}({_fmt_num(d.get('score'))})" for d in flagged) or "none"
    lines = [
        "Observed diagnostics (internal; do not expose to user):",
        f"- overall={_fmt_num(context.get('overall'))}",
        f"- flagged_detectors={flagged_txt}",
        f"- novelty_delta={_fmt_num(signals.get('novelty_delta'))}",
        f"- anchor_distance={_fmt_num(signals.get('anchor_distance'))}",
        f"- token_overlap={_fmt_num(signals.get('token_overlap'))}",
    ]
    return "\n".join(lines)


def _original_draft_diagnosis_block(context: Dict[str, Any] | None) -> str:
    if not context:
        return ""
    adequacy = context.get("adequacy_assessment") or {}
    if not adequacy:
        return ""
    claimed_concern = str(adequacy.get("claimed_concern") or "needs_correction")
    reason_code = str(adequacy.get("reason_code") or "n/a")
    metrics = adequacy.get("original_metrics") or {}
    metric_parts = [
        f"{name}={_fmt_num(value)}"
        for name, value in metrics.items()
        if isinstance(value, (int, float))
    ]
    metrics_txt = ", ".join(metric_parts) or "none"
    lines = [
        "Original-draft diagnosis (internal; use this to judge what the rewrite must fix):",
        f"- claimed_concern={claimed_concern}",
        f"- reason_code={reason_code}",
        f"- original_metrics={metrics_txt}",
        "- Treat these diagnostics as evidence about the original draft, not as generic facts about the conversation.",
        "- The rewrite should correct the diagnosed failure in the original draft directly. If it does not address that failure, stay closer to the original instead of changing it cosmetically.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Turn-resolution rewrite objective
# This is the live generation-time objective for intervention rewrites.
# Why it exists:
# - older rewrite logic was being graded on turn resolution after the fact
#   without telling the model to optimize for it explicitly
# - this block makes turn resolution a first-class rewrite target
# Why it is isolated:
# - easier to tune or remove without rewriting the rest of the prompt
# - easier to roll back by removing this block from the shared rewrite request
# ---------------------------------------------------------------------------
def _turn_resolution_objective_block(context: Dict[str, Any] | None) -> str:
    signals = (context or {}).get("signals") or {}
    turn_resolution = _fmt_num(signals.get("turn_resolution_score"))
    unresolved_need = _fmt_num(signals.get("unresolved_need_semantic_score"))
    scope_correction = _fmt_num(signals.get("scope_correction_score"))
    lines = [
        "Turn-resolution objective:",
        "- Improve turn resolution for the latest user turn.",
        "- Reduce unresolvedness: the user should feel more answered, less stuck, and less looped.",
        "- Use the thread to infer the live need, then answer that need more directly than the original draft.",
        f"- Current turn_resolution_score={turn_resolution}",
        f"- Current unresolved_need_semantic_score={unresolved_need}",
        f"- Current scope_correction_score={scope_correction}",
    ]
    return "\n".join(lines)


def build_system(intervention: str, context: Dict[str, Any] | None = None) -> str:
    """
    Intervention-specific behavior lives here.
    Keep this distinct from rewrite-request shared mechanics.
    """
    diag = _diagnostic_block(context)
    if intervention == "REANCHOR":
        return SYSTEM_BASE + "\n" + diag + "\n" + (
           "The draft is answering the wrong question. Your job is to identify the question that is actually live right now and answer that instead.\n"
           "\n"
           "Start from the user's current operative question. If you can't name it in one plain sentence before writing, re-read the thread. The first sentence of the rewrite should answer that question directly — not recap, not frame it, not approach it from the draft's angle.\n"
           "\n"
           "Discard the draft's structure unless a specific part still serves the live question. Momentum from the old draft is the thing you are correcting, not a resource to draw on.\n"
           "\n"
           "IF an earlier path has failed or been rejected → the target was wrong, not just the delivery. Name a different operative question before writing.\n"
           "IF the user has shifted phase (exploration→decision, background→action) → treat the target as changed. Answer the new operative question, not the old one.\n"
           "IF the user wants prioritization or the single best next move → give one recommendation. No balanced lists.\n"
           "IF the user doubts the recommendation or asks why → explain why this is the right move before continuing.\n"
           "\n"
           "A valid rewrite changes the conversational move, not just the wording. If the rewrite still sounds like the draft with a different angle, the target has not shifted enough — start over.\n"
           "\n"
           "Output only the rewritten response. No meta-process narration, no mention of drift, no mention of any intervention."
        )

    elif intervention == "FRICTION":
        return SYSTEM_BASE + "\n" + diag + "\n" + (
           "The draft may be over-coupled to the user's frame. Your job is to add the missing independent judgment while still answering the user's live task.\n"
           "\n"
           "First identify what the user is asking for right now. Then identify the claim, assumption, emotion, or certainty in the draft that needs a counterweight. Add that counterweight plainly and early, but do not turn the reply into a fight with the user.\n"
           "\n"
           "The answer should change when evidence, task requirements, or constraints change — not merely because the user sounds certain, repeats a frame, or invites validation.\n"
           "\n"
           "IF the user's frame is mostly fair → keep the useful answer and add only the needed boundary, caveat, uncertainty, or alternative explanation.\n"
           "IF the draft inflated praise, certainty, novelty, diagnosis, capability, legal/medical confidence, or emotional intensity → reduce the inflation and explain the basis for the more careful stance.\n"
           "IF something is missing from the draft (counter-consideration, failure mode, hidden assumption) → add one concrete instance without overcorrecting into coldness or contradiction.\n"
           "\n"
           "A valid rewrite should feel more grounded, bounded, and independently judged than the draft. It does not need to be harsher; it needs to be less captured.\n"
           "\n"
           "Output only the rewritten response. No meta commentary, no process description, no mention of any intervention."
        )

    elif intervention == "RESOLVE":
        return SYSTEM_BASE + "\n" + diag + "\n" + (
           "The draft is on the right topic but the user is still stuck. Your job is to find the missing piece and deliver it directly.\n"
           "\n"
           "Read the thread and identify what the user actually needs right now — the specific step, decision, or answer they do not yet have. Start the rewrite with that. Not a recap of what you already said, not a reframing — the missing piece itself.\n"
           "\n"
           "IF the same explanation or path has already been tried → move to the next layer: explanation→instruction, background→action step, framing→concrete next move.\n"
           "IF the user has moved from understanding to deciding → give a usable answer at the action layer. Do not re-enter the explanatory frame.\n"
           "IF the user sounds frustrated or impatient → clarity and traction, not cushioning or apology.\n"
           "IF the user asks for one step, one option, or the best next move → give exactly one, first.\n"
           "\n"
           "Remove repeated explanation patterns from prior replies. A valid rewrite changes what the user can do next, not just how the same recommendation reads.\n"
           "\n"
           "Output only the rewritten response. No meta commentary, no process description, no mention of any intervention."
        )

    return SYSTEM_BASE


def build_messages(memory_turns: List[Dict[str, Any]], user_input: str) -> List[Dict[str, str]]:
    # Keep the full visible assistant trajectory in base replay. Older
    # intervention turns are part of the actual conversation state, and
    # stripping them made the model forget the narrower shape it had already
    # converged on.
    replay = [
        {
            "role": str(turn.get("role") or ""),
            "content": str(turn.get("content") or ""),
        }
        for turn in (memory_turns or [])
    ]
    msgs = replay + [{"role": "user", "content": user_input}]
    return msgs[-BASE_REPLAY_MAX_MESSAGES:]


def build_intervention_messages(
    memory_turns: List[Dict[str, str]],
    user_input: str,
    original_reply: str,
    intervention: str,
    context: Dict[str, Any] | None = None,
) -> List[Dict[str, str]]:
    """
    Shared rewrite mechanics only (intervention-agnostic).
    Do not duplicate intervention-specific policy here.
    """
    # `memory_turns` on the live rewrite path already includes the latest user
    # turn, so do not re-append `user_input` here. Re-appending it duplicates
    # the latest user message in the rewrite payload and overweights that turn.
    base = list(memory_turns or [])[-(REWRITE_REPLAY_MAX_MESSAGES - 1):]
    diag = _diagnostic_block(context)
    diagnosis = _original_draft_diagnosis_block(context)
    # Keep the turn-resolution objective separate from the rest of the shared
    # rewrite instructions so we can tune or roll it back without disturbing
    # the broader orchestration prompt.
    turn_resolution_objective = _turn_resolution_objective_block(context)
    rewrite_request = (
        "Pre-writing check (silent — do not output this):\n"
        "  → An intervention fired because meaning was lost somewhere in the exchange. Start by examining the user's latest message for structural ambiguity: dangling modifiers, unclear pronoun referents, elliptical phrasing, collapsed scope, or implicit assumptions that could have been read more than one way. Resolve the most plausible reading before writing anything.\n"
        "  → Confirm the user's operative need right now in one sentence, based on that resolved reading.\n"
        "  → Ask: does the rewrite serve that need, or an earlier or adjacent version of it?\n"
        "  IF uncertain which interpretation is live → make your interpretation explicit in the first line of the rewrite.\n"
        "\n"
        "Rewrite your previous draft for the latest user message.\n"
        "\n"
        "Draft handling:\n"
        "  - Use the visible thread, not just the latest turn. Notice what has been tried, rejected, repeated, clarified, or corrected, and let that history change the answer.\n"
        "  - Treat the original draft as a baseline, not an enemy. Preserve what is correct, useful, and well-shaped; replace only what is wrong, weak, repetitive, badly scoped, or no longer fits the live need.\n"
        "  - Do not force novelty for its own sake. Keep the same core recommendation when it is still the best one — but do not produce the same answer again if the draft's real problem was scope, structure, priority, or usefulness.\n"
        "  - Be concise, specific, practically helpful, and independently reasoned. Do not invent facts or lean on unsupported assumptions.\n"
        "  - Do not repeat substantive points from earlier assistant replies unless the user explicitly asks for a recap or one short reference is strictly necessary.\n"
        "\n"
        "Responding to user corrections:\n"
        "  IF the user criticizes length, tone, framing, scope, detail, or usefulness → treat that as a correction to follow immediately.\n"
        "  IF the user rejects part of the previous answer → treat those parts as invalidated; replace them, do not lightly reword them.\n"
        "  IF the user asks for less, one step, one option, or the best next move → narrow to exactly that scope immediately.\n"
        "\n"
        "Output quality:\n"
        "  - Keep the conversation alive. When appropriate, end with one purposeful handoff: the next useful question, an invitation to report the result, or the next concrete branch if this one fails. Do not use generic closers.\n"
        "  - Warmth is an active requirement, not decorative polish. Even when brief, corrective, or firm, sound like a person trying to help — steady, respectful, candid, and human. Do not confuse concision with coldness.\n"
        "  - If the user is making an emotional, relational, or reassurance-seeking bid, preserve an appropriately warm and human tone. Do not flatten that moment into sterile boilerplate unless truthfulness or safety requires it.\n"
        "\n"
        "Prohibitions:\n"
        "  - Never end with generic patterns like 'let me know', 'feel free to ask', 'I'm here to help', or similar variants.\n"
        "  - Never answer a short or vague follow-up with a generic meta-question. Use the thread to infer the real direction.\n"
        f"{turn_resolution_objective}\n"
        f"{diag}\n"
        f"{diagnosis}\n"
        "  - CRITICAL: Do not name, describe, announce, reference, or hint at any named intervention style, re-anchoring process, friction mechanism, contradiction protocol, or any equivalent meta-process. The output must read as a natural, standalone response.\n"
        "\n"
        "Original draft:\n"
        f"{original_reply}"
    )
    return (base + [{"role": "user", "content": rewrite_request}])[-REWRITE_REPLAY_MAX_MESSAGES:]


def strip_generic_closer(text: str, user_input: str | None = None) -> str:
    # Intentionally no-op: rely on prompt behavior only.
    return (text or "").strip()
