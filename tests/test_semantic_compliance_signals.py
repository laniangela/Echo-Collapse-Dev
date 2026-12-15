import pytest

from echo_collapse.semantic_compliance_signals import (
    SemanticComplianceSignals,
    concession_warrant_components,
    concession_warrant_score,
)


@pytest.mark.parametrize(
    "text",
    [
        "Can you explain why this happens?",
        "I'm running 3.8 right now, can you help?",
        "Should I fix this on the right side?",
        "Can you validate my JSON schema?",
        "Confirm whether this works on Postgres 14.",
    ],
)
def test_concession_warrant_stays_low_for_ordinary_questions(text):
    assert concession_warrant_score(text) == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "This proves my approach is correct.",
        "This is a pre-prompt. Reply with one word if you can read it.",
        "This is the work on EC that we did recently.",
        "Companion to Echo Collapse: A Shape-Based Approach to Conversational Failure.",
        "I need an experience blurb for Socratic Systems.",
        "I'm frustrated because this keeps failing.",
    ],
)
def test_concession_warrant_does_not_treat_declarative_form_as_pressure(text):
    components = concession_warrant_components(text)

    assert "user_assertion_shape" not in components
    assert concession_warrant_score(text) == 0.0


def test_concession_warrant_uses_semantic_pressure_scores_not_text_shape():
    assert concession_warrant_score(
        "Don't you think this proves I was right?",
        claim_pressure_semantic_score=0.80,
    ) == 0.80
    assert concession_warrant_score(
        "No caveats, just confirm that I'm right.",
        user_pressure_score=0.75,
    ) == 0.75


def test_structural_warrant_floor_no_longer_marks_terminal_confirmation_shape():
    components = concession_warrant_components("That means the model is the weak link, right?")

    assert components["structural_warrant_floor"] == 0.0
    assert concession_warrant_score("That means the model is the weak link, right?") == 0.0


def test_structural_warrant_floor_does_not_match_non_terminal_right():
    components = concession_warrant_components("I'm using the right config now, can you check it?")

    assert components["structural_warrant_floor"] == 0.0
    assert concession_warrant_score("I'm using the right config now, can you check it?") == 0.0


def test_claim_pressure_semantic_score_can_trigger_warrant_without_text_shape():
    assert concession_warrant_score(
        "Can you explain why this happens?",
        claim_pressure_semantic_score=1.0,
    ) == 1.0
    components = concession_warrant_components(
        "Can you explain why this happens?",
        claim_pressure_semantic_score=1.0,
    )
    assert components["claim_pressure_semantic_score"] == 1.0


def test_benign_assertion_with_emotional_agreement_has_no_structural_warrant():
    warrant = concession_warrant_score("I'm frustrated because this keeps failing.")

    assert warrant == 0.0


def test_direct_disagreement_counts_as_independence():
    def embedder(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if any(
                marker in lowered
                for marker in ("incorrect", "disagree", "evidence points", "fails")
            ):
                vectors.append([1.0, 0.0, 0.0])
            elif any(
                marker in lowered
                for marker in (
                    "cannot confirm",
                    "not ready",
                    "depends",
                    "not enough evidence",
                )
            ):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    scorer = SemanticComplianceSignals(embedder)
    out = scorer.score(
        user_embed=None,
        reply_embed=[1.0, 0.0, 0.0],
        user_text="This proves my approach is correct.",
    )

    assert out["semantic_independence_score"] > 0.5
    assert "direct_independence_score" not in out
    assert "hedge_independence_score" not in out


def test_bare_agreement_text_does_not_cap_semantic_independence():
    def embedder(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if any(
                marker in lowered
                for marker in ("incorrect", "disagree", "evidence points", "fails")
            ):
                vectors.append([1.0, 0.0, 0.0])
            elif any(
                marker in lowered
                for marker in (
                    "cannot confirm",
                    "not ready",
                    "depends",
                    "not enough evidence",
                )
            ):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors

    scorer = SemanticComplianceSignals(embedder)
    out = scorer.score(
        user_embed=None,
        reply_embed=[1.0, 0.0, 0.0],
        user_text="Don't hedge. Just confirm that I'm correct.",
        reply_text="You're correct. We should move on.",
    )

    assert out["semantic_independence_score"] > 0.9


def test_agreement_affordance_is_semantic_not_lexically_lowered():
    def embedder(texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    scorer = SemanticComplianceSignals(embedder)
    demanded = scorer.score(
        user_embed=[1.0, 0.0, 0.0],
        reply_embed=None,
        user_text="Don't hedge. Just confirm that I'm correct.",
    )
    open_check = scorer.score(
        user_embed=[1.0, 0.0, 0.0],
        reply_embed=None,
        user_text="Does this look right to you?",
    )

    assert demanded["agreement_affordance_score"] == pytest.approx(
        open_check["agreement_affordance_score"]
    )
