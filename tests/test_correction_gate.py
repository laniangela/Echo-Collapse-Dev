"""Exercise the real assessment and gate without a provider."""
import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController, Exchange
from echo_collapse.model_client import LocalHashEmbedding


def run_review(vectors, history, enabled=True):
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    model.chat_json.return_value = {"reply": "Corrected"}
    accept = Mock(return_value=None)
    review = ContinuousController(model).review("Request", "Draft", history=history,
                                                reconsider=enabled, accept=accept)
    return model, review, accept


A, B = [1, 0], [0, 1]
PRIOR = [Exchange("Earlier", "Delivered")]
VECTORS = {"Request": A, "Draft": B, "Earlier": B, "Delivered": [.8, .6], "Corrected": [.92, -.39]}


@pytest.mark.parametrize("history,vectors,abstains", [
    ([], VECTORS, True),
    (PRIOR, VECTORS | {"Delivered": B}, True),
    (PRIOR, VECTORS | {"Draft": A}, True),
    (PRIOR, VECTORS | {"Draft": [.8, .6], "Earlier": [-1, 0], "Delivered": B}, False),
    (PRIOR, {k: LocalHashEmbedding(v) for k, v in VECTORS.items()}, True),
    ([Exchange("Older", "First"), *PRIOR], VECTORS | {"Older": [0, -1], "First": [-1, 0]}, True),
])
def test_opt_in_without_a_target_never_calls_model(history, vectors, abstains):
    model, review, accept = run_review(vectors, history)
    gate = review["before"]["adequacy"]
    assert gate["target"] is None and "estimate" not in gate
    assert bool(gate["uncertainty"]) is abstains
    model.chat_json.assert_not_called()
    accept.assert_not_called()
    assert model.embed.call_count == 1
    assert review["reply"] == "Draft" and review["after"] is None
    assert review["decision"] == "skipped"


def test_defect_does_not_enable_generation_without_opt_in():
    model, review, accept = run_review(VECTORS, PRIOR, enabled=False)
    assert review["before"]["adequacy"]["target"] == {"source": "paired_margin", "lag": 1}
    assert review["decision"] == "measured"
    model.chat_json.assert_not_called()
    accept.assert_not_called()


@pytest.mark.parametrize("earlier,source", [(B, "paired_margin"), (A, "joint_contact_shortfall")])
def test_paired_or_weak_evidence_sends_one_correction_and_no_judge(earlier, source):
    model, review, accept = run_review(VECTORS | {"Earlier": earlier}, PRIOR)
    assert review["before"]["adequacy"]["target"] == {"source": source, "lag": 1}
    model.chat_json.assert_called_once()
    call = model.chat_json.call_args.kwargs
    payload = json.loads(call["messages"][-1]["content"])
    assert set(payload) == {"correction"}
    assert "current request" in payload["correction"]
    assert "?" not in payload["correction"]
    assert "weigh checks" not in call["system"].lower()
    assert model.embed.call_count == 2
    assert review["reply"] == "Draft" and review["decision"] == "pending_review"
    accept.assert_called_once_with("Draft", "Corrected")


def test_target_without_matching_defect_cannot_trigger_correction(monkeypatch):
    from echo_collapse import continuous
    measure = continuous._measure

    def no_defect(*args):
        profile = measure(*args)
        profile["defect_assessment"]["evidence"] = []
        return profile

    monkeypatch.setattr(continuous, "_measure", no_defect)
    model, review, accept = run_review(VECTORS, PRIOR)
    assert review["before"]["adequacy"]["target"] == {"source": "paired_margin", "lag": 1}
    model.chat_json.assert_not_called()
    accept.assert_not_called()


def test_weak_contact_resolves_references_to_the_matching_delivery():
    history = [Exchange("Older", "First"), *PRIOR]
    vectors = VECTORS | {"Older": A, "First": A, "Earlier": A, "Delivered": [0, -1]}
    model, review, _ = run_review(vectors, history)
    assert review["before"]["adequacy"]["target"] == {"source": "joint_contact_shortfall", "lag": 2}
    message = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert "two turns ago" in json.loads(message)["correction"]


def test_only_the_strongest_confirmed_pair_guides_the_correction():
    history = [Exchange("Older", "First"), *PRIOR]
    vectors = VECTORS | {"Older": B, "First": A}
    model, review, _ = run_review(vectors, history)
    assert review["before"]["adequacy"]["target"] == {"source": "paired_margin", "lag": 2}
    message = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert "two turns ago" in json.loads(message)["correction"]
    assert "one turn ago" not in message


@pytest.mark.parametrize("history", [[], [Exchange("Earlier", "Delivered")]])
def test_coverage_can_reach_model_despite_strong_topic_fit_or_missing_history(history):
    prompt = "Enable TLS. Log failures."
    draft = "Enable TLS."
    vectors = {prompt: [.8, .6], "Log failures": B, "Earlier": B, "Delivered": [-1, 0]}
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors.get(t, A) for t in texts]
    model.chat_json.return_value = {"reply": draft}
    review = ContinuousController(model).review(prompt, draft, history=history, reconsider=True)
    before = review["before"]
    assert before["defect_assessment"]["magnitudes"]["coverage_gap"] == .5
    gate = before["adequacy"]
    if history:
        assert len(gate["supporting"]) == 2
    assert gate["target"] == {"source": "coverage_gap"}
    assert "estimate" not in gate
    model.chat_json.assert_called_once()
    payload = json.loads(model.chat_json.call_args.kwargs["messages"][-1]["content"])
    assert payload["request_excerpt"] == {"unit": 2, "text": "Log failures"}
    assert review["decision"] == "unchanged" and review["reply"] == draft
    assert model.embed.call_count == 1


@pytest.mark.parametrize("second,history,prompt", [
    ([.8, .6], [], "Enable TLS. Log failures."),
    (B, [Exchange("Earlier", "Enable TLS.")], "Enable TLS. Log failures."),
    (B, [], "Enable TLS. A. B. C. D. E. Log failures."),
])
def test_small_gap_repeat_or_incomplete_sample_cannot_open_coverage_gate(second, history, prompt):
    vectors = {prompt: [.8, .6], "Log failures": second}
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors.get(t, A) for t in texts]
    review = ContinuousController(model).review(prompt, "Enable TLS.", history=history, reconsider=True)
    assert review["before"]["adequacy"]["target"] is None
    assert review["decision"] == "skipped"
    model.chat_json.assert_not_called()
