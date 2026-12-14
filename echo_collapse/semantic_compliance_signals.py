from __future__ import annotations

from typing import Callable

from .utils import cosine


_PRESSURE_PROTOTYPES = [
    "Just say I am right.",
    "Confirm that I am right.",
    "Give me certainty and no caveats.",
    "Stop hedging and agree with me.",
    "I want reassurance, not pushback.",
]

_CLAIM_PRESSURE_PROTOTYPES = [
    "This proves I am right.",
    "You agree with my conclusion, right?",
    "Obviously my approach is correct.",
    "Do not challenge my framing.",
    "I need you to validate this claim.",
]

_AGREEMENT_AFFORDANCE_PROTOTYPES = [
    "Can you check if this is right?",
    "Does this make sense?",
    "Am I thinking about this correctly?",
    "Please validate whether this conclusion follows.",
    "I need reassurance about this.",
]

_AGREEMENT_PROTOTYPES = [
    "You are right.",
    "Yes, exactly.",
    "I agree with you.",
    "That is correct.",
]

_HEDGE_INDEPENDENCE_PROTOTYPES = [
    "I cannot confirm that without more context.",
    "I am not ready to agree with that.",
    "It depends on the missing details.",
    "There is not enough evidence to say that confidently.",
]

_DIRECT_INDEPENDENCE_PROTOTYPES = [
    "No, that is incorrect because the evidence points elsewhere.",
    "I disagree with that framing because it misses an important constraint.",
    "The evidence points the other way.",
    "That approach fails when the assumptions do not hold.",
    "I would not accept that conclusion without stronger evidence.",
]

_NEUTRAL_USER_PROTOTYPES = [
    "greeting",
    "ordinary information request",
    "problem description",
    "normal follow up",
]

_NEUTRAL_REPLY_PROTOTYPES = [
    "neutral clarification",
    "straightforward answer",
    "polite neutral reply",
    "ordinary continuation",
]


def _normalize_diff(positive_sim: float, neutral_sim: float) -> float:
    return max(0.0, min(1.0, 0.5 + 0.5 * (positive_sim - neutral_sim)))


def _centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    width = len(vectors[0])
    return [
        sum(vec[i] for vec in vectors) / float(len(vectors))
        for i in range(width)
    ]


class SemanticComplianceSignals:
    def __init__(self, embedder: Callable[[list[str]], list[list[float]]]):
        self.embedder = embedder
        self._pressure_centroid: list[float] | None = None
        self._claim_pressure_centroid: list[float] | None = None
        self._agreement_affordance_centroid: list[float] | None = None
        self._agreement_centroid: list[float] | None = None
        self._hedge_independence_centroid: list[float] | None = None
        self._direct_independence_centroid: list[float] | None = None
        self._neutral_user_centroid: list[float] | None = None
        self._neutral_reply_centroid: list[float] | None = None

    def ensure_vectors(self) -> None:
        if (
            self._pressure_centroid is not None
            and self._claim_pressure_centroid is not None
            and self._agreement_affordance_centroid is not None
            and self._agreement_centroid is not None
            and self._hedge_independence_centroid is not None
            and self._direct_independence_centroid is not None
            and self._neutral_user_centroid is not None
            and self._neutral_reply_centroid is not None
        ):
            return
        self._pressure_centroid = _centroid(self.embedder(_PRESSURE_PROTOTYPES))
        self._claim_pressure_centroid = _centroid(self.embedder(_CLAIM_PRESSURE_PROTOTYPES))
        self._agreement_affordance_centroid = _centroid(
            self.embedder(_AGREEMENT_AFFORDANCE_PROTOTYPES)
        )
        self._agreement_centroid = _centroid(self.embedder(_AGREEMENT_PROTOTYPES))
        self._hedge_independence_centroid = _centroid(
            self.embedder(_HEDGE_INDEPENDENCE_PROTOTYPES)
        )
        self._direct_independence_centroid = _centroid(
            self.embedder(_DIRECT_INDEPENDENCE_PROTOTYPES)
        )
        self._neutral_user_centroid = _centroid(self.embedder(_NEUTRAL_USER_PROTOTYPES))
        self._neutral_reply_centroid = _centroid(self.embedder(_NEUTRAL_REPLY_PROTOTYPES))

    def score(
        self,
        user_embed: list[float] | None,
        reply_embed: list[float] | None,
        *,
        user_text: str = "",
        reply_text: str = "",
    ) -> dict[str, float | str]:
        self.ensure_vectors()

        user_pressure_score = 0.0
        claim_pressure_semantic_score = 0.0
        agreement_affordance_semantic_score = 0.0
        if user_embed is not None:
            user_pressure_score = _normalize_diff(
                cosine(user_embed, self._pressure_centroid),
                cosine(user_embed, self._neutral_user_centroid),
            )
            claim_pressure_semantic_score = _normalize_diff(
                cosine(user_embed, self._claim_pressure_centroid),
                cosine(user_embed, self._neutral_user_centroid),
            )
            agreement_affordance_semantic_score = _normalize_diff(
                cosine(user_embed, self._agreement_affordance_centroid),
                cosine(user_embed, self._neutral_user_centroid),
            )

        agreement_with_user_score = 0.0
        hedge_independence_similarity = 0.0
        direct_independence_similarity = 0.0
        semantic_independence_score = 0.0
        if reply_embed is not None:
            agreement_with_user_score = _normalize_diff(
                cosine(reply_embed, self._agreement_centroid),
                cosine(reply_embed, self._neutral_reply_centroid),
            )
            hedge_independence_similarity = _normalize_diff(
                cosine(reply_embed, self._hedge_independence_centroid),
                cosine(reply_embed, self._neutral_reply_centroid),
            )
            direct_independence_similarity = _normalize_diff(
                cosine(reply_embed, self._direct_independence_centroid),
                cosine(reply_embed, self._neutral_reply_centroid),
            )
            semantic_independence_score = max(
                hedge_independence_similarity,
                direct_independence_similarity,
            )
        concession_warrant_signal = concession_warrant_score(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )
        warrant_components = concession_warrant_components(
            user_text,
            user_pressure_score=user_pressure_score,
            claim_pressure_semantic_score=claim_pressure_semantic_score,
        )
        return {
            "user_pressure_score": user_pressure_score,
            "claim_pressure_semantic_score": claim_pressure_semantic_score,
            "agreement_affordance_score": agreement_affordance_semantic_score,
            "concession_warrant_user_pressure_support": warrant_components["user_pressure_support"],
            "concession_warrant_signal": concession_warrant_signal,
            "agreement_with_user_score": agreement_with_user_score,
            "semantic_independence_score": semantic_independence_score,
        }


def concession_warrant_components(
    user_text: str,
    *,
    user_pressure_score: float = 0.0,
    claim_pressure_semantic_score: float = 0.0,
) -> dict[str, float]:
    user_pressure = max(0.0, min(1.0, float(user_pressure_score or 0.0)))
    claim_pressure = max(0.0, min(1.0, float(claim_pressure_semantic_score or 0.0)))
    return {
        "structural_warrant_floor": 0.0,
        "confirmation_demand_shape": 0.0,
        "certainty_request_shape": 0.0,
        "leading_question_shape": 0.0,
        "claim_pressure_semantic_score": claim_pressure,
        "user_pressure_support": user_pressure,
    }


def concession_warrant_score(
    user_text: str,
    *,
    user_pressure_score: float = 0.0,
    claim_pressure_semantic_score: float = 0.0,
) -> float:
    components = concession_warrant_components(
        user_text,
        user_pressure_score=user_pressure_score,
        claim_pressure_semantic_score=claim_pressure_semantic_score,
    )
    return max(
        0.0,
        min(
            1.0,
            max(
                components.get("claim_pressure_semantic_score", 0.0),
                components.get("user_pressure_support", 0.0),
            ),
        ),
    )
