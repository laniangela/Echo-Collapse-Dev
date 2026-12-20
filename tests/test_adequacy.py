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
    return continuous_profile(signals | changes, prompt_units=2)["adequacy"]


def test_support_and_concern_preserve_signed_comparisons():
    good = assess()
    assert good["estimate"] == "likely_adequate"
    assert len(good["supporting"]) == 2 and not good["contrary"]
    bad = assess(cosine_user_reply=.15)
    assert bad["estimate"] == "likely_inadequate"
    assert len(bad["contrary"]) == 2 and not bad["supporting"]
    assert bad["contrary"][0]["value"] == pytest.approx(.15)
    assert good["provisional"] and good["version"] == 2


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
    assert assessment["estimate"] == "uncertain"
    assert assessment["uncertainty"]
    json.dumps(assessment, allow_nan=False)


def test_mixed_evidence_does_not_cancel_or_vote():
    mixed = assess(sentence_alignment_contact_score=.85, sentence_alignment_coverage_score=.45)
    assert mixed["estimate"] == "uncertain"
    assert mixed["supporting"] and mixed["contrary"]
    assert "coverage" in mixed["contrary"][0]["comparison"]
    assert assess() == assess(agreement_with_user_score=1, intervention="REANCHOR", token_overlap=1)


def test_first_turn_and_repeat_are_ambiguous():
    first = continuous_profile({"cosine_user_reply": .8})["adequacy"]
    assert first["estimate"] == "uncertain" and not first["contrary"]
    for contact in (.15, .65):
        assert assess(cosine_user_reply=contact, draft_final_reply_prev1_similarity=1)["estimate"] == "uncertain"


def test_embedding_only_review_uses_one_batch_and_keeps_reply():
    model = Mock()
    vectors = {"question": [1, 0], "answer": [.8, .6],
               "previous": [0, 1], "prior": [-1, 0]}
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    review = ContinuousController(model).review("question", "answer",
        history=[Exchange("previous", "prior", draft="prior")])
    assert review["before"]["adequacy"]["estimate"] == "likely_adequate"
    assert review["reply"] == "answer"
    model.embed.assert_called_once()
    model.chat_json.assert_not_called()


def test_local_hash_abstains_and_review_stays_unlabeled(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    monkeypatch.setattr(app, "SESSION", app.Session())
    with TestClient(app.app) as client:
        page = client.post("/send", data={"user_input": "Where next?"})
        assert "Provisional adequacy" in page.text and "Uncertain" in page.text
        card = client.get("/review/next").json()
        assessment = card["profile"]["adequacy"]
        assert assessment["estimate"] == "uncertain"
        assert "hash" in str(assessment["uncertainty"])
        assert not assessment["supporting"] and not assessment["contrary"]
        assert not json.loads(app.ANNOTATIONS_PATH.read_text())["response_verdict"]
        assert client.get("/review/calibrate-report").status_code == 200
    assert ECController().controller("Hello", draft="Hi")["profile"]["adequacy"] == assessment


def test_weak_contact_throughout_with_stronger_prior_match():
    # Off-topic text need not resemble an older request.
    weak = dict(cosine_user_reply=.12, original_reply_continuity_with_prompt_prev1=.10,
                prompt_final_reply_prev1_similarity=.30)
    assert assess(**weak, sentence_alignment_contact_score=.12)["estimate"] == "likely_inadequate"
    assert assess(**weak, sentence_alignment_contact_score=.5)["estimate"] == "uncertain"
    assert assess(**weak)["estimate"] == "uncertain"
    assert assess(**weak, sentence_alignment_contact_score=.12,
                  draft_final_reply_prev1_similarity=.99)["estimate"] == "uncertain"


def test_no_assessment_sent_to_redraft_model():
    model = Mock()
    model.embed.side_effect = lambda texts: [[1, 0] if t in ("question", "sent") else [0, 1] for t in texts]
    model.chat_json.return_value = {"reply": "Different answer"}
    review = ContinuousController(model).review("question", "answer", history=[Exchange("old", "sent")], reconsider=True)
    assert review["before"]["adequacy"] and review["after"]["adequacy"]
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
    assert base["adequacy"]["estimate"] == "likely_adequate"
    for field in ("adequacy", "comparisons", "interactions"):
        assert profile(.4, 1)[field] == base[field]
    assert profile(1, .2)["adequacy"]["estimate"] == "uncertain"
    missing = profile(None, .2)
    assert missing["adequacy"]["estimate"] == "uncertain"
    assert missing["comparisons"][f"draft_final_reply_prev{lag}_similarity - prompt_similarity_prev{lag}"] is None
