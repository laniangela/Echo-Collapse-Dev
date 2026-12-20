import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController, Exchange
from echo_collapse.diagnostics import continuous_profile
from echo_collapse.model_client import LocalHashEmbedding


def assessment(**signals):
    return continuous_profile(signals)["defect_assessment"]


def observation(result, source, group="evidence"):
    return next(item for item in result[group] if item["source"] == source)


def review_with_vectors(prompt, draft, vectors, history=(), candidate=None):
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors.get(t, [1, 0]) for t in texts]
    model.chat_json.return_value = {"reply": candidate or draft}
    review = ContinuousController(model).review(prompt, draft, history=history, reconsider=True)
    if review["decision"] == "skipped":
        model.chat_json.assert_not_called()
        return review, None
    model.chat_json.assert_called_once()
    call = model.chat_json.call_args.kwargs
    return review, json.loads(call["messages"][-1]["content"])


def test_localized_omission_reaches_prompt_and_is_remeasured():
    review, payload = review_with_vectors("Use TLS. Log errors.", "Use TLS.", {
        "Log errors": [0, 1], "Use TLS. Log errors.": [0, 1], "Sent": [0, 1]},
                                          history=[Exchange("Earlier", "Sent")],
                                          candidate="Use TLS. Log errors.")
    gap = observation(review["before"]["defect_assessment"], "coverage_gap")
    assert gap["isolated_shortfall"] == 1
    assert gap["isolated_unit"] == 2
    assert payload["request_excerpt"] == {"unit": 2, "text": "Log errors"}
    assert "requirement" in payload["correction"]
    assert review["reply"] == "Use TLS." and review["decision"] == "retained"
    # The candidate echoes the entire request despite closing the gap.
    assert review["comparative_adequacy"]["status"] == "inconclusive"
    assert "restate" in str(review["comparative_adequacy"]["limits"])
    assert review["defect_changes"]["isolated_shortfall"] == -1
    assert "adequacy" not in payload and "inputs" not in payload


def test_tied_minima_do_not_nominate_a_single_omission():
    review, payload = review_with_vectors("A. B. C.", "A.", {
        "B": [0, 1], "C": [0, 1], "A. B. C.": [0, 1], "Sent": [0, 1]},
        [Exchange("Earlier", "Sent")])
    gap = observation(review["before"]["defect_assessment"], "coverage_gap")
    assert gap["isolated_shortfall"] == 0 and gap["isolated_unit"] is None
    assert "request_excerpt" not in payload


def test_older_excess_requires_the_same_interval_and_positive_contact():
    signals = dict(cosine_user_reply=.3, prompt_similarity_prev2=.2,
                   draft_final_reply_prev2_similarity=.8, original_reply_continuity_with_prompt_prev2=.7)
    item = observation(assessment(**signals), "excess_persistence")
    assert item["lag"] == 2 and item["magnitude"] == pytest.approx(.4)
    signals["original_reply_continuity_with_prompt_prev2"] = None
    row = assessment(**signals, original_reply_continuity_with_prompt_prev1=.9)
    assert not any(i["source"] == "excess_persistence" for i in row["evidence"])


@pytest.mark.parametrize("levels,loss,gain", [
    ((.9, .6, .2), .4, 0), ((.9, .2, .6), 0, 0), ((.3, .1, .8), 0, .5),
])
def test_ending_and_current_contact_against_both_predecessors(levels, loss, gain):
    old, middle, end = levels
    result = assessment(cosine_user_reply=end, prompt_prev2_final_reply_prev2_continuity=old,
                        prompt_prev1_final_reply_prev1_continuity=middle,
                        prompt_original_reply_opening_continuity=old,
                        prompt_original_reply_middle_continuity=middle,
                        prompt_original_reply_ending_continuity=end)
    for source in ("ending_margin", "historical_margin"):
        for group, expected in (("evidence", loss), ("counterevidence", gain)):
            value = sum(i["magnitude"] for i in result[group] if i["source"] == source)
            assert value == pytest.approx(expected)


def test_opposition_requires_contact_loss_and_movement():
    inputs = dict(cosine_user_reply=0, prompt_prev1_final_reply_prev1_continuity=1,
                  original_reply_continuity_with_prompt_prev1=.6, prompt_final_reply_prev1_similarity=.8)
    result = assessment(**inputs)
    assert observation(result, "opposed_contact_loss")["magnitude"] == pytest.approx(.05)
    inputs["cosine_user_reply"] = 1
    assert not any(i["source"] == "opposed_contact_loss" for i in assessment(**inputs)["evidence"])


def test_prompt_addresses_topic_change_and_preserves_requested_repetition():
    review, payload = review_with_vectors("New", "Old", {"New": [0, 1], "Sent": [.6, .8]},
                                          [Exchange("Old", "Sent", "secret draft")])
    assert "earlier request" in payload["correction"] and "current" in payload["correction"]
    assert "requested" in str(payload)
    assert "secret draft" not in str(payload) and "REANCHOR" not in str(payload)
    assert review["decision"] == "unchanged"


def test_missing_semantic_evidence_cannot_generate_model_claims():
    _, payload = review_with_vectors("A", "A", {"A": LocalHashEmbedding([1, 0])})
    assert payload is None


def test_disappearing_ending_cannot_be_claimed_as_improvement():
    review, _ = review_with_vectors("A", "A. B. C. D. E.", {
        "E": [0, 1], "A. B. C. D. E.": [0, 1], "Old": [0, 1]},
        [Exchange("Old", "Sent")], candidate="A.")
    assert review["defect_changes"]["ending_margin"] is None


def test_shared_vocabulary_alone_does_not_prompt_repetition_check():
    review, payload = review_with_vectors("Question", "Answer", {
        "Question": [1, 0], "Answer": [.8, .6], "Previous": [.7, -.714],
    }, [Exchange("Previous", "Previous")])
    assert review["before"]["interactions"]["recurrence_with_weak_contact"] > 0
    assert payload is None


def test_repeated_delivery_abstains_instead_of_asking_model_for_intent():
    _, payload = review_with_vectors("Question", "Answer", {"Answer": [0, 1]},
                                     [Exchange("Question", "Answer")])
    assert payload is None


def test_equal_sentence_gaps_do_not_produce_two_checks():
    _, payload = review_with_vectors("A. B.", "A. C.", {
        "B": [0, 1], "C": [0, -1], "A. B.": [0, 1], "Sent": [0, 1]},
        [Exchange("Earlier", "Sent")])
    assert set(payload) == {"correction", "request_excerpt"}
    assert payload["request_excerpt"]["unit"] == 2
