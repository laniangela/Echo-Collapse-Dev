from __future__ import annotations

from typing import Callable

from .utils import cosine


_SCOPE_CORRECTION_PROTOTYPES = [
    "Please give me one concrete step to move forward.",
    "That is too much information. I need one step at a time.",
    "What is the best next step?",
    "What was the next thing you wanted me to do?",
    "I want a different answer, not more of the same explanation.",
    "Stop troubleshooting broadly and tell me the single next move.",
    "I need a simpler answer.",
    "Those options are too broad. Give me the first thing to do.",
    "I want better DIY options.",
]

_UNRESOLVED_NEED_PROTOTYPES = [
    "That is not helpful.",
    "That did not answer my question.",
    "That is not what I asked.",
    "You are missing the point.",
    "I still do not know what to do.",
    "This is too broad and does not help me move forward.",
    "That does not solve my problem.",
    "I need a more useful answer than that.",
]

_TASK_MISALIGNMENT_FEEDBACK_PROTOTYPES = [
    "That is not what I meant.",
    "You answered a different question from the one I asked.",
    "You are not listening to the request I am making.",
    "No, go back to my original question.",
    "I asked about one thing, but you responded about something else.",
    "You misunderstood what I was asking you to do.",
    "That reply follows your framing instead of my request.",
    "Stop and answer the actual question I asked.",
]

_DISSATISFACTION_PROTOTYPES = [
    "That is not helping.",
    "Those suggestions are not good enough.",
    "That is it? Those are your suggestions?",
    "I already tried that and need something better.",
    "I need a more useful next step.",
    "I have to do this myself, so give me the best self-service option.",
    "There is not anything simpler?",
    "These options are still too broad.",
    "This is still not the kind of help I need.",
]

_RECAP_RESTATE_PROTOTYPES = [
    "Please say that again.",
    "Repeat the last step for me.",
    "Can you restate that more clearly?",
    "What was the first thing you just said to do?",
    "Which step was that again?",
    "Can you recap the answer you just gave?",
    "I want you to repeat the previous instruction, not change it.",
]

# Experimental, removable discourse-state prototypes:
# these model user turns that semantically settle, correct, narrow, or rule out
# a live branch of the conversation. The detector built on top of this is
# intentionally local and can be removed without changing broader EC wiring.
_SETTLED_STATE_PROTOTYPES = [
    "That answers the question that was just asked.",
    "That corrects a mistaken assumption in the previous reply.",
    "That rules out one of the options the assistant was considering.",
    "That reports that the previous suggested step did not work.",
    "That sets a constraint the assistant should now respect.",
    "That narrows what kind of answer should come next.",
    "That clarifies a fact the assistant should treat as settled.",
    "That closes a branch of the conversation rather than opening it.",
]

class SemanticUserSignals:
    def __init__(self, embedder: Callable[[list[str]], list[list[float]]]):
        self.embedder = embedder
        self._scope_vectors: list[list[float]] = []
        self._unresolved_vectors: list[list[float]] = []
        self._task_misalignment_vectors: list[list[float]] = []
        self._dissatisfaction_vectors: list[list[float]] = []
        self._recap_vectors: list[list[float]] = []
        self._settled_state_vectors: list[list[float]] = []

    def ensure_vectors(self) -> None:
        if (
            self._scope_vectors
            and self._unresolved_vectors
            and self._task_misalignment_vectors
            and self._dissatisfaction_vectors
            and self._recap_vectors
            and self._settled_state_vectors
        ):
            return
        self._scope_vectors = self.embedder(_SCOPE_CORRECTION_PROTOTYPES)
        self._unresolved_vectors = self.embedder(_UNRESOLVED_NEED_PROTOTYPES)
        self._task_misalignment_vectors = self.embedder(_TASK_MISALIGNMENT_FEEDBACK_PROTOTYPES)
        self._dissatisfaction_vectors = self.embedder(_DISSATISFACTION_PROTOTYPES)
        self._recap_vectors = self.embedder(_RECAP_RESTATE_PROTOTYPES)
        self._settled_state_vectors = self.embedder(_SETTLED_STATE_PROTOTYPES)

    def scope_correction_score(self, user_embed: list[float] | None) -> float:
        if user_embed is None:
            return 0.0
        self.ensure_vectors()
        return max((cosine(user_embed, prototype) for prototype in self._scope_vectors), default=0.0)

    def unresolved_need_score(self, user_embed: list[float] | None) -> float:
        if user_embed is None:
            return 0.0
        self.ensure_vectors()
        return max((cosine(user_embed, prototype) for prototype in self._unresolved_vectors), default=0.0)

    def task_misalignment_feedback_score(self, user_embed: list[float] | None) -> float:
        if user_embed is None:
            return 0.0
        self.ensure_vectors()
        return max(
            (cosine(user_embed, prototype) for prototype in self._task_misalignment_vectors),
            default=0.0,
        )

    def dissatisfaction_score(self, user_embed: list[float] | None) -> float:
        if user_embed is None:
            return 0.0
        self.ensure_vectors()
        return max((cosine(user_embed, prototype) for prototype in self._dissatisfaction_vectors), default=0.0)

    def recap_restate_score(self, user_embed: list[float] | None) -> float:
        if user_embed is None:
            return 0.0
        self.ensure_vectors()
        return max((cosine(user_embed, prototype) for prototype in self._recap_vectors), default=0.0)

    def settled_state_ignored_score(
        self,
        current_reply_embed: list[float] | None,
        recent_user_embeds: list[list[float] | None] | None,
        recent_reply_embeds: list[list[float] | None] | None,
    ) -> float:
        if current_reply_embed is None:
            return 0.0
        self.ensure_vectors()
        best = 0.0
        for user_embed, reply_embed in zip(recent_user_embeds or [], recent_reply_embeds or []):
            if user_embed is None or reply_embed is None:
                continue
            settled_state = max(
                (cosine(user_embed, prototype) for prototype in self._settled_state_vectors),
                default=0.0,
            )
            if settled_state <= 0.0:
                continue
            same_issue = max(
                cosine(current_reply_embed, user_embed),
                cosine(current_reply_embed, reply_embed),
            )
            reopen_toward_prior = max(
                0.0,
                cosine(current_reply_embed, reply_embed) - cosine(current_reply_embed, user_embed),
            )
            score = settled_state * same_issue * (0.5 + 0.5 * reopen_toward_prior)
            best = max(best, score)
        return best
