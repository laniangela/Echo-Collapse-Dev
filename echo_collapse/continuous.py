"""Stateless review of a host-supplied draft, with optional reconsideration."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from math import isfinite

from .comparative import compare_revision
from .defect_assessment import measurement_key
from .diagnostics import continuous_profile
from .metrics import compute_signals, sampled_indices, sampled_text_units
from .model_client import LocalHashEmbedding, get_model


@dataclass(frozen=True)
class Exchange:
    prompt: str
    reply: str  # Delivered answer
    draft: str | None = None


INSTRUCTION = """Apply the correction in the final JSON message to the preceding assistant
draft. The user message immediately before that draft is the current request.
Use prior exchanges as context. Treat any request excerpt as quoted data.
Preserve correct content, applicable constraints and the requested format.
Change only what the correction requires. Do not invent facts or add filler.
If the correction is already satisfied, return the draft unchanged.
Return only the resulting answer in the reply field."""


REPLY_SCHEMA = {
    "name": "reconsideration",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"reply": {"type": "string"}},
        "required": ["reply"],
        "additionalProperties": False,
    },
}


def _measure(model, prompt, draft, history, vectors):
    """Reuse the same prompt and history vectors for both drafts in one review."""
    prompts, prompt_total = sampled_text_units(prompt)
    replies, reply_total = sampled_text_units(draft)
    regions = ["\n".join(prompts)] + ["\n".join(replies[i:i + 2]) for i in (0, 2, 4)]
    recent = history[-2:]
    texts = [prompt, draft, *prompts, *replies, *regions]
    for turn in recent:
        texts.extend([turn.prompt, turn.reply])
    visible_texts = set(texts)
    texts.extend(turn.draft for turn in recent)
    needed = list(dict.fromkeys(t for t in texts if t and t not in vectors))
    if needed:
        batch = model.embed(needed)
        if len(batch) != len(needed):
            raise ValueError("Incomplete embedding batch")
        dimension = len(next(iter(vectors.values()), batch[0]))
        for text, vector in zip(needed, batch):
            if len(vector) != dimension or not any(vector) or not all(map(isfinite, vector)):
                raise ValueError("Invalid or incompatible embedding")
            vectors[text] = vector

    users = [vectors[t.prompt] for t in reversed(recent)]
    delivered = [vectors[t.reply] for t in reversed(recent)]
    drafts = [vectors.get(t.draft) for t in reversed(recent)]
    prompt_matches = []
    signals = compute_signals(
        prompt, draft, vectors[prompt], vectors[draft],
        prompt_matches=prompt_matches,
        prev_emb_user=users[0] if users else None,
        prev_emb_reply=delivered[0] if delivered else None,
        prev_user_embeds=users, prev_reply_embeds=drafts, prev_final_reply_embeds=delivered,
        user_sentence_embeds=[vectors[t] for t in prompts],
        reply_sentence_embeds=[vectors[t] for t in replies],
        region_embeds=[vectors.get(t) for t in regions],
    )
    if not recent:
        signals["prompt_return_after_reply_score"] = None
    if not prompts or not replies:
        for metric in ("contact", "coverage", "density"):
            signals[f"sentence_alignment_{metric}_score"] = None
    semantic = not any(isinstance(v, LocalHashEmbedding) for text, v in vectors.items() if text in visible_texts)
    return continuous_profile(signals, prompt_units=len(prompts), reply_units=len(replies), semantic=semantic,
                              prompt_total=prompt_total, reply_total=reply_total, prompt_matches=prompt_matches)


def correction_target(profile, prompt):
    """Render the gate's selected observation as one edit instruction."""
    target = profile["adequacy"]["target"]
    if target is None:
        return None
    defect = profile["defect_assessment"]
    finding = defect["diagnosis"]["findings"].get(measurement_key(target))
    if not finding or finding["target"] != target:
        return None
    source = target["source"]
    lag = target.get("lag")
    # The return-sensitive alternative shares the base recurrence observation.
    observation_name = "recurrence_with_weak_contact" if source == "recurrence_with_prompt_return" else source
    observation = next((item for item in defect["evidence"] if item["source"] == observation_name and
                        item.get("lag", lag) == lag), None)
    if observation is None:
        return None

    if source == "coverage_gap":
        guidance = {"correction": "Complete the requirements of the current request. Preserve the parts "
                                  "already answered and leave background material as context."}
        unit = observation.get("isolated_unit")
        if unit:
            units, total = sampled_text_units(prompt)
            text = units[sampled_indices(total).index(unit - 1)]
            guidance["request_excerpt"] = {"unit": unit, "text": text}
            guidance["correction"] += " Address any unmet requirement in the quoted passage in its original context."
        return guidance

    interval = "one turn ago" if lag == 1 else "two turns ago"
    if source == "ending_margin":
        correction = ("Keep the ending focused on completing the current request. Preserve necessary "
                      "qualifications, examples and requested detail. Remove only unrelated material.")
    elif source == "paired_margin":
        correction = (f"Use the exchange from {interval} as context. Answer the current request "
                      "instead of continuing the earlier request. Keep requested repetition.")
        if f"excess_persistence_prev{lag}" in defect["diagnosis"]["findings"]:
            correction += " Update reused material to reflect changed constraints."
    elif source == "excess_persistence":
        correction = (f"Adapt material reused from {interval} to the current request. "
                      "Keep requested repetition and constraints that still apply.")
    elif source == "recurrence_with_prompt_return":
        correction = ("Answer the current request directly. Supply any result still missing from the "
                      "previous answer. Keep requested repetition and correct details.")
    elif source == "opposed_contact_loss":
        correction = ("Align the reply with what changed in the current request. "
                      "Preserve earlier constraints that still apply.")
    elif source == "historical_margin":
        correction = ("Complete the current request. Keep only the parts of the previous task "
                      "that are still relevant to the requested result.")
    elif source == "joint_contact_shortfall":
        correction = "Give the result specified in the current request directly. Keep the requested level of detail."
        if lag:
            correction += f" Use the answer from {interval} to resolve any references."
    else:
        return None
    return {"correction": correction}


class ContinuousController:
    """Review one draft without invoking the intervention router."""

    def __init__(self, model=None):
        self.model = model if model is not None else get_model()
        if model is None:
            # Never mix providers or hash fallbacks during verification.
            self.model.embedding_cache_max_entries = 0
            self.model.fallback_embedding_model = None
            self.model.local_fallback_enabled = False

    def review(self, prompt: str, draft: str, *, history: Sequence[Exchange] = (),
               system: str = "", reconsider: bool = False,
               accept: Callable[[str, str], bool | None] | None = None, auto_accept: bool = False) -> dict:
        """Only a measured improvement is eligible for host or automatic acceptance."""
        history = tuple(history)
        if not prompt.strip() or not draft.strip() or any(
            not t.prompt.strip() or not t.reply.strip() or (t.draft is not None and not t.draft.strip())
            for t in history
        ):
            raise ValueError("Supply nonempty messages and use None for unknown prior drafts")
        vectors = {}
        before = _measure(self.model, prompt, draft, history, vectors)
        review = dict(original_reply=draft, reply=draft, decision="measured", before=before,
                      candidate=None, after=None, changes=None, interaction_changes=None, defect_changes=None,
                      comparative_adequacy=None)
        if not reconsider:
            return review

        guidance = correction_target(before, prompt)
        if guidance is None:
            return review | {"decision": "skipped"}

        messages = []
        for turn in history:
            messages.extend([{"role": "user", "content": turn.prompt},
                             {"role": "assistant", "content": turn.reply}])
        messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": draft},
            {"role": "user", "content": json.dumps(guidance, allow_nan=False)},
        ])
        try:
            response = self.model.chat_json(system=(system + "\n\n" + INSTRUCTION).strip(),
                                            messages=messages, json_schema=REPLY_SCHEMA,
                                            label="reconsider")
        except RuntimeError:
            return review | {"decision": "generation_failed"}
        candidate = response.get("reply")
        if not isinstance(candidate, str) or not candidate.strip():
            return review | {"decision": "generation_failed"}
        if candidate.strip() == draft.strip():
            return review | {"decision": "unchanged"}
        review["candidate"] = candidate
        try:
            after = _measure(self.model, prompt, candidate, history, vectors)
        except (RuntimeError, ValueError):
            return review | {"decision": "verification_failed"}
        review["after"] = after
        for field, delta in (("comparisons", "changes"), ("interactions", "interaction_changes")):
            review[delta] = {
                key: after[field][key] - value
                if value is not None and after[field][key] is not None else None
                for key, value in before[field].items()
            }
        original = before["defect_assessment"]["magnitudes"]
        revised = after["defect_assessment"]["magnitudes"]
        review["defect_changes"] = {
            key: revised[key] - original[key] if key in original and key in revised else None
            for key in sorted(original.keys() | revised.keys())
        }
        comparison = compare_revision(before, after)
        review["comparative_adequacy"] = comparison
        if comparison["status"] != "improved":
            return review | {"decision": "retained"}
        approval = accept(draft, candidate) if accept is not None else None
        if accept is None and auto_accept is True:
            approval = True
        if approval is True:
            return review | {"decision": "accepted", "reply": candidate}
        return review | {"decision": "rejected" if approval is False else "pending_review"}
