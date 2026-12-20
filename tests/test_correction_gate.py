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
VECTORS = {"Request": A, "Draft": B, "Earlier": B, "Delivered": [.8, .6], "Corrected": A}


@pytest.mark.parametrize("history,vectors,estimate", [
    ([], VECTORS, "uncertain"),
    (PRIOR, VECTORS | {"Delivered": B}, "uncertain"),
    (PRIOR, VECTORS | {"Draft": A}, "uncertain"),
    (PRIOR, VECTORS | {"Draft": [.8, .6], "Earlier": [-1, 0], "Delivered": B}, "likely_adequate"),
    (PRIOR, {k: LocalHashEmbedding(v) for k, v in VECTORS.items()}, "uncertain"),
    ([Exchange("Older", "First"), *PRIOR], VECTORS | {"Older": [0, -1], "First": [-1, 0]}, "uncertain"),
])
def test_opt_in_cannot_override_adequacy_or_abstention(history, vectors, estimate):
    model, review, accept = run_review(vectors, history)
    assert review["before"]["adequacy"]["estimate"] == estimate
    model.chat_json.assert_not_called()
    accept.assert_not_called()
    assert model.embed.call_count == 1
    assert review["reply"] == "Draft" and review["after"] is None
    assert review["decision"] == "skipped"


def test_defect_does_not_enable_generation_without_opt_in():
    model, review, accept = run_review(VECTORS, PRIOR, enabled=False)
    assert review["before"]["adequacy"]["estimate"] == "likely_inadequate"
    assert review["decision"] == "measured"
    model.chat_json.assert_not_called()
    accept.assert_not_called()


@pytest.mark.parametrize("earlier", [B, A])
def test_paired_or_weak_evidence_sends_one_correction_and_no_judge(earlier):
    model, review, accept = run_review(VECTORS | {"Earlier": earlier}, PRIOR)
    assert review["before"]["adequacy"]["estimate"] == "likely_inadequate"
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


def test_estimate_without_matching_defect_cannot_trigger_correction(monkeypatch):
    from echo_collapse import continuous
    measure = continuous._measure

    def no_defect(*args):
        profile = measure(*args)
        profile["defect_assessment"]["evidence"] = []
        return profile

    monkeypatch.setattr(continuous, "_measure", no_defect)
    model, review, accept = run_review(VECTORS, PRIOR)
    assert review["before"]["adequacy"]["estimate"] == "likely_inadequate"
    model.chat_json.assert_not_called()
    accept.assert_not_called()


def test_weak_contact_resolves_references_to_the_matching_delivery():
    history = [Exchange("Older", "First"), *PRIOR]
    vectors = VECTORS | {"Older": A, "First": A, "Earlier": A, "Delivered": [0, -1]}
    model, review, _ = run_review(vectors, history)
    assert review["before"]["adequacy"]["estimate"] == "likely_inadequate"
    message = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert "two turns ago" in json.loads(message)["correction"]


def test_only_the_strongest_confirmed_pair_guides_the_correction():
    history = [Exchange("Older", "First"), *PRIOR]
    vectors = VECTORS | {"Older": B, "First": A}
    model, review, _ = run_review(vectors, history)
    assert review["before"]["adequacy"]["estimate"] == "likely_inadequate"
    message = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert "two turns ago" in json.loads(message)["correction"]
    assert "one turn ago" not in message
