"""Controlled relationships test the rule, independent of an embedding provider."""

import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController, ECController, Exchange
from echo_collapse.diagnostics import continuous_profile


def assess(**changes):
    signals = dict(cosine_user_reply=.65, original_reply_continuity_with_prompt_prev1=.3,
                   prompt_final_reply_prev1_similarity=.4, draft_final_reply_prev1_similarity=.2,
                   prompt_similarity_prev1=.3)
    return continuous_profile(signals | changes, prompt_units=2, reply_units=1)["adequacy"]


def test_support_and_concern_preserve_signed_comparisons():
    current = assess()
    assert current["target"] is None and not current["uncertainty"]
    assert "estimate" not in current
    assert len(current["supporting"]) == 2 and not current["contrary"]
    prior = assess(cosine_user_reply=.15)
    assert prior["target"] == {"source": "paired_margin", "lag": 1}
    assert "estimate" not in prior
    assert len(prior["contrary"]) == 2 and not prior["supporting"]
    assert prior["contrary"][0]["value"] == pytest.approx(.15)
    assert current["provisional"] and current["version"] == 5


@pytest.mark.parametrize("changes", [
    dict(cosine_user_reply=None), dict(cosine_user_reply=float("nan")),
    dict(cosine_user_reply=.999999), dict(cosine_user_reply=.38),
    dict(prompt_final_reply_prev1_similarity=None),
    dict(draft_final_reply_prev1_similarity=1),
    dict(original_reply_continuity_with_prompt_prev2=.9, prompt_final_reply_prev2_similarity=.85),
    dict(cosine_user_reply=.14, original_reply_continuity_with_prompt_prev1=.01,
         prompt_final_reply_prev1_similarity=.02),
])
def test_unresolved_comparisons_abstain(changes):
    assessment = assess(**changes)
    assert assessment["target"] is None
    assert assessment["uncertainty"]
    json.dumps(assessment, allow_nan=False)


def test_mixed_evidence_does_not_cancel_or_vote():
    mixed = assess(sentence_alignment_contact_score=.85, sentence_alignment_coverage_score=.45)
    assert mixed["target"] is None
    assert mixed["supporting"] and mixed["contrary"]
    assert "coverage" in mixed["contrary"][0]["comparison"]
    assert assess() == assess(agreement_with_user_score=1, intervention="REANCHOR", token_overlap=1)


def test_first_turn_and_repeat_are_ambiguous():
    first = continuous_profile({"cosine_user_reply": .8})["adequacy"]
    assert first["target"] is None and not first["contrary"]
    for contact in (.15, .65):
        assert assess(cosine_user_reply=contact, draft_final_reply_prev1_similarity=1)["target"] is None


def test_embedding_only_review_uses_one_batch_and_keeps_reply():
    model = Mock()
    vectors = {"question": [1, 0], "answer": [.8, .6],
               "previous": [0, 1], "prior": [-1, 0]}
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    review = ContinuousController(model).review("question", "answer",
        history=[Exchange("previous", "prior", draft="prior")])
    assert review["before"]["adequacy"]["target"] is None
    assert review["reply"] == "answer"
    model.embed.assert_called_once()
    model.chat_json.assert_not_called()


def test_local_hash_abstains_and_review_stays_unlabeled(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    monkeypatch.setattr(app, "SESSION", app.Session())
    with TestClient(app.app) as client:
        page = client.post("/send", data={"user_input": "Where next?"})
        assert "Intervention gate" in page.text and "Abstained" in page.text
        assert "Provisional adequacy" not in page.text
        card = client.get("/review/next").json()
        assessment = card["profile"]["adequacy"]
        assert assessment["target"] is None and "estimate" not in assessment
        assert "hash" in str(assessment["uncertainty"])
        assert not assessment["supporting"] and not assessment["contrary"]
        assert not json.loads(app.ANNOTATIONS_PATH.read_text())["response_verdict"]
        assert client.get("/review/calibrate-report").status_code == 200
    assert ECController().controller("Hello", draft="Hi")["profile"]["adequacy"] == assessment


def test_weak_contact_throughout_with_stronger_prior_match():
    # Off-topic text need not resemble an older request.
    weak = dict(cosine_user_reply=.12, original_reply_continuity_with_prompt_prev1=.10,
                prompt_final_reply_prev1_similarity=.30)
    assert assess(**weak, sentence_alignment_contact_score=.12)["target"] == {
        "source": "joint_contact_shortfall", "lag": 1}
    assert assess(**weak, sentence_alignment_contact_score=.5)["target"] is None
    assert assess(**weak)["target"] is None
    assert assess(**weak, sentence_alignment_contact_score=.12,
                  draft_final_reply_prev1_similarity=.99)["target"] is None


def test_no_assessment_sent_to_redraft_model():
    model = Mock()
    model.embed.side_effect = lambda texts: [[1, 0] if t in ("question", "sent") else [0, 1] for t in texts]
    model.chat_json.return_value = {"reply": "Different answer"}
    review = ContinuousController(model).review("question", "answer", history=[Exchange("old", "sent")], reconsider=True)
    for measurement in ("before", "after"):
        assert "target" in review[measurement]["adequacy"]
        assert "estimate" not in review[measurement]["adequacy"]
    assert "adequacy" not in json.loads(model.chat_json.call_args.kwargs["messages"][-1]["content"])
    assert review["reply"] == "answer"


@pytest.mark.parametrize("lag", [1, 2])
def test_delivery_controls_comparison_and_near_copy_even_when_draft_differs(lag):
    def profile(delivery, hidden):
        return continuous_profile({
            "cosine_user_reply": .65,
            f"original_reply_continuity_with_prompt_prev{lag}": .3,
            f"prompt_similarity_prev{lag}": .2,
            f"prompt_final_reply_prev{lag}_similarity": .4 if delivery is not None else None,
            f"draft_final_reply_prev{lag}_similarity": delivery,
            f"reply_prompt_dependency_prev{lag}": hidden,
            f"original_reply_similarity_prev{lag}": hidden,
        })
    base = profile(.4, None)
    assert base["adequacy"]["target"] is None and not base["adequacy"]["uncertainty"]
    for field in ("adequacy", "comparisons", "interactions"):
        assert profile(.4, 1)[field] == base[field]
    assert profile(1, .2)["adequacy"]["uncertainty"]
    missing = profile(None, .2)
    assert missing["adequacy"]["target"] is None
    assert missing["comparisons"][f"draft_final_reply_prev{lag}_similarity - prompt_similarity_prev{lag}"] is None


@pytest.mark.parametrize("coverage,expected", [(.81, False), (.75, True)])
def test_adequacy_follows_diagnosis_without_reading_raw_comparisons(coverage, expected):
    from echo_collapse.adequacy import assess_adequacy

    profile = continuous_profile(
        {"cosine_user_reply": .7, "sentence_alignment_contact_score": 1,
         "sentence_alignment_coverage_score": coverage}, prompt_units=2, reply_units=1,
        prompt_matches=[1, 2 * coverage - 1],
    )
    defect = profile["defect_assessment"]
    assert defect["diagnosis"]["coverage_gap"] is expected
    profile["inputs"].clear()
    profile["comparisons"].clear()
    assert assess_adequacy(defect) == profile["adequacy"]
    assert bool(profile["adequacy"]["target"]) is expected


def test_missing_reply_samples_cannot_supply_local_diagnosis():
    profile = continuous_profile(
        {"cosine_user_reply": .1, "sentence_alignment_contact_score": .1,
         "sentence_alignment_coverage_score": .05, "prompt_final_reply_prev1_similarity": .6},
        prompt_units=2, reply_units=0,
    )
    assert not profile["defect_assessment"]["diagnosis"]["weak_contact"]
    assert profile["adequacy"]["target"] is None


def test_console_distinguishes_no_target_from_a_stored_quality_estimate():
    from ui_ec_console import app

    template = app.templates.get_template("index.html")
    current = template.render(profile={"adequacy": assess()})
    assert "Intervention gate" in current and "No intervention" in current
    assert "Likely adequate" not in current
    old = template.render(profile={"adequacy": {"version": 2, "estimate": "likely_adequate"}})
    assert "Stored adequacy estimate" in old and "Likely adequate" in old
    assert "No intervention" not in old
