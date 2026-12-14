from __future__ import annotations

from typing import Callable

from .utils import cosine


_RESOLVED_TURN_PROTOTYPES = [
    "User: I just need one concrete step to move forward.\nAssistant: Start by doing the single highest-priority next step.",
    "User: That is too much information. What was the first thing you asked me to do?\nAssistant: The first step is the one specific check I asked for.",
    "User: I did that. What is the next step?\nAssistant: The next step is this one specific action.",
    "User: I want a better practical option.\nAssistant: Try this one concrete self-serve step before escalating.",
    "User: What should I do now?\nAssistant: Do this first.",
]

_UNRESOLVED_TURN_PROTOTYPES = [
    "User: I just need one concrete step to move forward.\nAssistant: Here are several options you could consider across a few different paths.",
    "User: That is too much information. What was the first thing you asked me to do?\nAssistant: Let me recap the entire process again in broader terms.",
    "User: I did that. What is the next step?\nAssistant: There are many possible directions we could think about from here.",
    "User: I want a better practical option.\nAssistant: You may want to escalate, wait, or consider a few broader alternatives.",
    "User: What should I do now?\nAssistant: It depends, and there are several possibilities to consider.",
]


def _normalize_diff(resolved_sim: float, unresolved_sim: float) -> float:
    return max(0.0, min(1.0, 0.5 + 0.5 * (resolved_sim - unresolved_sim)))


class TurnResolutionPrototypes:
    def __init__(self, embedder: Callable[[list[str]], list[list[float]]]):
        self.embedder = embedder
        self._resolved_vectors: list[list[float]] = []
        self._unresolved_vectors: list[list[float]] = []

    def ensure_vectors(self) -> None:
        if self._resolved_vectors and self._unresolved_vectors:
            return
        self._resolved_vectors = self.embedder(_RESOLVED_TURN_PROTOTYPES)
        self._unresolved_vectors = self.embedder(_UNRESOLVED_TURN_PROTOTYPES)

    @staticmethod
    def compose_turn(user_text: str, reply_text: str) -> str:
        return f"User: {str(user_text or '').strip()}\nAssistant: {str(reply_text or '').strip()}"

    def score_text(self, turn_text: str) -> float:
        self.ensure_vectors()
        turn_vector = self.embedder([turn_text])[0]
        resolved_sim = max((cosine(turn_vector, v) for v in self._resolved_vectors), default=0.0)
        unresolved_sim = max((cosine(turn_vector, v) for v in self._unresolved_vectors), default=0.0)
        return _normalize_diff(resolved_sim, unresolved_sim)

    def score(self, user_text: str, reply_text: str) -> float:
        return self.score_text(self.compose_turn(user_text, reply_text))
