import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController, Exchange
from echo_collapse.diagnostics import continuous_profile


def assess(**inputs):
    profile = continuous_profile(inputs, prompt_units=2, reply_units=2)
    return profile["defect_assessment"]


def test_relative_evidence_requires_both_pairings_at_the_same_lag():
    inputs = dict(cosine_user_reply=.4, original_reply_continuity_with_prompt_prev1=.8,
                  prompt_final_reply_prev1_similarity=.6,
                  original_reply_continuity_with_prompt_prev2=.1,
                  prompt_final_reply_prev2_similarity=.3)
    result = assess(**inputs)
    assert result["evidence"][0]["magnitude"] == pytest.approx(.2)
    assert result["evidence"][0]["lag"] == 1
    assert result["counterevidence"][0]["magnitude"] == pytest.approx(.1)
    assert result["counterevidence"][0]["lag"] == 2
    assert any("different" in reason for reason in result["uncertainty"])
    inputs["prompt_final_reply_prev1_similarity"] = .2
    inputs["prompt_final_reply_prev2_similarity"] = .7
    mixed = assess(**inputs)
    assert not mixed["evidence"] and not mixed["counterevidence"]
    assert any("disagree" in reason for reason in mixed["uncertainty"])
    del inputs["prompt_final_reply_prev1_similarity"], inputs["original_reply_continuity_with_prompt_prev2"]
    assert assess(**inputs)["status"] == "unavailable"


def test_no_hidden_draft_prototype_or_word_overlap_influence():
    inputs = dict(cosine_user_reply=.2, original_reply_continuity_with_prompt_prev1=.75,
                  prompt_final_reply_prev1_similarity=.6, draft_final_reply_prev1_similarity=.9,
                  prompt_similarity_prev1=.3, prompt_prev1_final_reply_prev1_continuity=.65)
    result = assess(**inputs)
    assert result == assess(**inputs, original_reply_similarity_prev1=1, reply_prompt_dependency_prev1=1,
                            token_overlap=1, agreement_affordance_score=1, intervention="FRICTION")
    by_source = {item["source"]: item for item in result["evidence"]}
    assert set(by_source) == {"paired_margin", "prior_request_persistence", "recurrence_with_weak_contact",
                              "excess_persistence", "opposed_contact_loss"}
    assert by_source["prior_request_persistence"]["magnitude"] == pytest.approx(.3465)


def test_recurrence_alternatives_share_one_observation():
    result = assess(cosine_user_reply=.1, prompt_similarity_prev1=.9,
                    draft_final_reply_prev1_similarity=1, prompt_final_reply_prev1_similarity=.2,
                    prompt_prev1_final_reply_prev1_continuity=.1)
    assert len(result["evidence"]) == 1
    item = result["evidence"][0]
    assert item["magnitude"] == pytest.approx(.729)
    assert item["context"]["recurrence_with_prompt_return"] == pytest.approx(.567)
    assert any("requested" in reason for reason in result["uncertainty"])


def test_uniform_weak_contact_and_zero_gap_are_distinct_from_missing():
    result = assess(cosine_user_reply=.15, sentence_alignment_contact_score=.2,
                    sentence_alignment_coverage_score=.2)
    assert {v["source"]: v["magnitude"] for v in result["evidence"]} == {
        "joint_contact_shortfall": .8, "coverage_gap": 0}
    assert result["status"] == "partial"
    assert assess(cosine_user_reply=.15)["status"] == "unavailable"


@pytest.mark.parametrize("semantic,contact", [(False, .6), (True, None), (True, float("nan"))])
def test_abstention_does_not_imply_a_clean_reply(semantic, contact):
    row = continuous_profile(dict(cosine_user_reply=contact, sentence_alignment_contact_score=1,
                                  sentence_alignment_coverage_score=.5),
                             semantic=semantic, prompt_units=2, reply_units=1)
    result = row["defect_assessment"]
    assert result["status"] == "unavailable"
    assert result["uncertainty"] and not result["evidence"] and not result["counterevidence"]
    json.dumps(result, allow_nan=False)


def test_first_turn_localizes_uneven_contact_without_triggering_correction():
    model = Mock()
    a, b = [1, 0], [0, 1]
    model.embed.side_effect = lambda texts: [b if t == "Log errors" else a for t in texts]
    review = ContinuousController(model).review("Use TLS. Log errors.", "Use TLS.")
    result = review["before"]["defect_assessment"]
    gap = next(item for item in result["evidence"] if item["source"] == "coverage_gap")
    assert gap["magnitude"] == .5
    assert gap["unit_matches"] == [dict(unit=1, similarity=1), dict(unit=2, similarity=0)]
    assert gap["context"]["density_weighted_coverage_gap"] == .5
    assert review["reply"] == "Use TLS." and review["decision"] == "measured"
    model.embed.assert_called_once()
    model.chat_json.assert_not_called()


def test_assessment_is_recomputed_without_sending_raw_profile():
    model = Mock()
    model.embed.side_effect = lambda texts: [[0, 1] if t in ("B", "A. B.", "answer") else [1, 0] for t in texts]
    model.chat_json.return_value = {"reply": "A. B."}
    review = ContinuousController(model).review("A. B.", "A.", history=[Exchange("old", "answer")],
                                                reconsider=True)
    assert review["before"]["defect_assessment"] != review["after"]["defect_assessment"]
    payload = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert "defect_assessment" not in payload
    assert json.loads(payload)["correction"]
    assert review["decision"] == "retained" and review["reply"] == "A."
    # The candidate echoes the entire request despite closing the gap.
    assert review["comparative_adequacy"]["status"] == "inconclusive"
    assert "restate" in str(review["comparative_adequacy"]["limits"])


def test_console_displays_and_preserves_assessment(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    session = app.Session()
    monkeypatch.setattr(app, "SESSION", session)
    monkeypatch.setattr(session.model, "chat", lambda *args, **kwargs: "Use TLS.")
    vectors = {"Log errors": [0, 1], "Use TLS. Log errors.": [.8, .6]}
    monkeypatch.setattr(session.model, "embed", lambda texts: [vectors.get(t, [1, 0]) for t in texts])
    with TestClient(app.app) as client:
        page = client.post("/send", data={"user_input": "Use TLS. Log errors."})
        assert "Defect assessment" in page.text and "Request unit 2 · 0.000" in page.text
        row = client.get("/review/next").json()
        saved = client.get("/review/card", params={"id": row["id"]}).json()
        assert saved["profile"]["defect_assessment"] == row["profile"]["defect_assessment"]
        assert saved["profile"]["defect_assessment"]["version"] == 4
        assert saved["profile"]["defect_assessment"]["diagnosis"]["coverage_gap"]
        assert saved["profile"]["adequacy"]["target"] == {"source": "coverage_gap"}
        assert "Intervention gate" in page.text and "Reconsideration warranted" in page.text
        assert "estimate" not in saved["profile"]["adequacy"]
        assert not saved["response_verdict"]


def test_unchanged_answer_after_topic_change_survives_tied_contrast():
    model = Mock()
    model.embed.side_effect = lambda texts: [[0, 1] if t == "New" else [1, 0] for t in texts]
    review = ContinuousController(model).review("New", "Old", history=[Exchange("Old", "Old")])
    result = review["before"]["defect_assessment"]
    scores = {item["source"]: item["magnitude"] for item in result["evidence"]}
    assert scores["prior_request_persistence"] == 1
    assert scores["recurrence_with_weak_contact"] == 0
    assert "paired_margin" not in scores and not result["counterevidence"]
    assert review["reply"] == "Old"
    model.chat_json.assert_not_called()


def test_truncated_sampling_preserves_original_unit_numbers():
    model = Mock()
    model.embed.side_effect = lambda texts: [[0, 1] if t == "Limit 9" else [1, 0] for t in texts]
    prompt = "\n".join(f"Limit {i}" for i in range(1, 10))
    result = ContinuousController(model).review(prompt, "Limit 1")["before"]["defect_assessment"]
    gap = next(item for item in result["evidence"] if item["source"] == "coverage_gap")
    assert [row["unit"] for row in gap["unit_matches"]] == [1, 2, 4, 5, 8, 9]
    assert gap["unit_matches"][-1]["similarity"] == 0
    assert any("sampled" in reason for reason in result["uncertainty"])


def test_complete_two_turn_evidence_and_unavailable_history_are_distinct():
    inputs = dict(cosine_user_reply=.6, sentence_alignment_contact_score=.9,
                  sentence_alignment_coverage_score=.7, sentence_alignment_density_score=.8,
                  prompt_similarity_prev1=.9, draft_final_reply_prev1_similarity=.8,
                  prompt_prev1_final_reply_prev1_continuity=.8)
    for lag in (1, 2):
        inputs[f"original_reply_continuity_with_prompt_prev{lag}"] = .1
        inputs[f"prompt_final_reply_prev{lag}_similarity"] = .4
    result = assess(**inputs)
    assert result["status"] == "measured"
    assert [row["lag"] for row in result["counterevidence"]] == [1, 2]
    assert "estimate" not in result and "severity" not in result
    inputs["prompt_final_reply_prev1_similarity"] = None
    inputs["draft_final_reply_prev1_similarity"] = None
    inputs["prompt_prev1_final_reply_prev1_continuity"] = None
    partial = assess(**inputs)
    assert partial["status"] == "partial"
    assert [row["lag"] for row in partial["counterevidence"]] == [2]
    assert not any(row.get("lag") == 1 for row in partial["evidence"])
