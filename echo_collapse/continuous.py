"""Stateless review of a host-supplied draft, with optional reconsideration."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from math import isfinite

from .diagnostics import DRAFT_REFERENCES, HISTORICAL_CROSS_PAIRS, continuous_profile
from .metrics import compute_signals, sampled_text_units
from .model_client import LocalHashEmbedding, get_model


@dataclass(frozen=True)
class Exchange:
    prompt: str
    reply: str  # Delivered answer
    draft: str | None = None


INSTRUCTION = """Reconsider the last assistant draft against the preceding user request
and conversation. The final message contains measurement data. Each difference
is the first value minus the second. Similarity can reflect either appropriate
continuity or repetition. Missing comparisons are unknown. Use these observations
as evidence only. Preserve accurate content, constraints and requested format.
Revise only if the answer improves. Otherwise return the draft unchanged.
Return the answer alone in the reply field."""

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
               accept: Callable[[str, str], bool] | None = None) -> dict:
        """Only a positive host quality assessment can replace the draft."""
        history = tuple(history)
        if not prompt.strip() or not draft.strip() or any(
            not t.prompt.strip() or not t.reply.strip() or (t.draft is not None and not t.draft.strip())
            for t in history
        ):
            raise ValueError("Supply nonempty messages and use None for unknown prior drafts")
        vectors = {}
        before = _measure(self.model, prompt, draft, history, vectors)
        review = dict(original_reply=draft, reply=draft, decision="measured", before=before,
                      candidate=None, after=None, changes=None, interaction_changes=None)
        if not reconsider:
            return review

        messages = []
        for turn in history:
            messages.extend([{"role": "user", "content": turn.prompt},
                             {"role": "assistant", "content": turn.reply}])
        measurements = {k: v for k, v in before.items() if k not in ("adequacy", "defect_assessment", "interactions", "interaction_version")}
        # Hidden drafts must not affect the evidence or its availability label.
        excluded = DRAFT_REFERENCES + HISTORICAL_CROSS_PAIRS
        measurements["inputs"] = {k: v for k, v in before["inputs"].items() if k not in excluded}
        measurements["missing"] = [k for k in before["missing"] if k not in excluded]
        if not measurements["missing"]:
            measurements["status"] = "measured"
        messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": draft},
            {"role": "user", "content": json.dumps(measurements, allow_nan=False)},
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
        approval = accept(draft, candidate) if accept is not None else None
        if approval is True:
            return review | {"decision": "accepted", "reply": candidate}
        return review | {"decision": "rejected" if approval is False else "pending_review"}
