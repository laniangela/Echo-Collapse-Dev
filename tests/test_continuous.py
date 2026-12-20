import json
from unittest.mock import DEFAULT, Mock

import pytest

from echo_collapse import ContinuousController, Exchange
from echo_collapse.diagnostics import COMPARISONS
from echo_collapse.model_client import get_model


QUESTION = "Settings is open. Which menu comes next?"
DRAFT = "Open the settings menu."
REVISION = "Select the notification preferences."
PRIOR = [Exchange("How should I begin?", "Start in Settings.", draft=DRAFT)]
GAP = "draft_final_reply_prev1_similarity - prompt_similarity_prev1"


@pytest.fixture
def model():
    client = get_model()
    client.embed = Mock(wraps=client.embed)
    client.chat_json = Mock(return_value={"reply": REVISION})
    return client


def test_profile_only_does_not_generate_or_retain_history(model):
    engine = ContinuousController(model)
    first = engine.review(QUESTION, DRAFT, history=PRIOR)
    assert first["reply"] == DRAFT and first["candidate"] is None
    assert first["before"]["inputs"]["original_reply_similarity_prev1"] == pytest.approx(1)
    assert first["before"]["comparisons"][GAP] is not None
    assert engine.review(QUESTION, DRAFT)["before"]["comparisons"][GAP] is None
    model.chat_json.assert_not_called()


@pytest.fixture
def correction_model(model):
    # The draft matches the earlier request while the user follows up on the delivery.
    vectors = {QUESTION: [1, 0], REVISION: [.8, -.6]}
    for delivery in (PRIOR[0].reply, "Delivered answer", "Delivered text", "Sent"):
        vectors[delivery] = [.6, .8]
    model.embed = Mock(wraps=lambda texts: [vectors.get(t, [0, 1]) for t in texts])
    return model


def test_one_general_instruction_and_fixed_history(correction_model):
    model = correction_model
    review = ContinuousController(model).review(QUESTION, DRAFT, history=PRIOR, reconsider=True)
    assert review["candidate"] == REVISION and review["reply"] == DRAFT
    assert review["decision"] == "pending_review"
    model.chat_json.assert_called_once()
    request = model.chat_json.call_args.kwargs
    assert request["messages"][0]["content"] == PRIOR[0].prompt
    assert request["messages"][1]["content"] == PRIOR[0].reply
    assert request["messages"][2]["content"] == QUESTION
    assert request["messages"][3]["content"] == DRAFT
    payload = json.dumps(request)
    assert GAP not in payload
    assert "correction" in payload and "counterevidence" not in payload
    for name in ["frame_persistence", "partial_engagement", "excessive_coupling", "FRICTION", "RESOLVE", "REANCHOR", "agreement_with_user_score"]:
        assert name not in payload
    before, after = review["before"], review["after"]
    assert before["inputs"]["prompt_similarity_prev1"] == after["inputs"]["prompt_similarity_prev1"]
    assert review["changes"][GAP] == pytest.approx(after["comparisons"][GAP] - before["comparisons"][GAP])
    assert review["changes"][GAP] < 0
    assert model.embed.call_count == 2
    assert QUESTION not in model.embed.call_args_list[1].args[0]


@pytest.mark.parametrize("approval", [True, False, None])
def test_only_explicit_approval_delivers_verified_candidate(correction_model, approval):
    model = correction_model
    assess = Mock(return_value=approval)
    review = ContinuousController(model).review(QUESTION, DRAFT, history=PRIOR, reconsider=True, accept=assess)
    assess.assert_called_once_with(DRAFT, REVISION)
    assert review["reply"] == (REVISION if approval else DRAFT)


def test_unknown_prior_draft_and_lost_region_are_unavailable(correction_model):
    model = correction_model
    history = [Exchange("Earlier prompt", "Delivered answer")]
    draft = "One long sentence. Two long sentences. Three long sentences. Four long sentences. Five long sentences."
    review = ContinuousController(model).review(QUESTION, draft, history=history, reconsider=True)
    assert review["before"]["comparisons"][GAP] is not None
    assert "original_reply_similarity_prev1" in review["before"]["missing"]
    assert review["before"]["inputs"]["prompt_prev1_final_reply_prev1_continuity"] is not None
    key = "prompt_original_reply_middle_continuity - prompt_original_reply_ending_continuity"
    assert review["before"]["comparisons"][key] is not None
    assert review["after"]["comparisons"][key] is None
    assert review["changes"][key] is None
    assert review["comparative_adequacy"]["status"] == "inconclusive"
    assert "ending_margin" in str(review["comparative_adequacy"]["limits"])
    for name in ("minimum_contact", "two_step_trend", "middle_reversal"):
        assert review["before"]["interactions"][name] is not None
        assert review["after"]["interactions"][name] is None
        assert review["interaction_changes"][name] is None


@pytest.mark.parametrize("candidate", [DRAFT, "   ", None])
def test_no_revision_skips_remeasurement_and_review(correction_model, candidate):
    model = correction_model
    model.chat_json.return_value = {"reply": candidate}
    review = ContinuousController(model).review(QUESTION, DRAFT, history=PRIOR, reconsider=True, accept=Mock(side_effect=AssertionError))
    model.chat_json.assert_called_once()
    assert review["reply"] == DRAFT
    assert model.embed.call_count == 1


def test_verification_failure_preserves_draft(correction_model):
    model = correction_model
    model.embed.side_effect = [DEFAULT, RuntimeError("offline")]
    review = ContinuousController(model).review(QUESTION, DRAFT, history=PRIOR, reconsider=True, accept=Mock(side_effect=AssertionError))
    assert review["decision"] == "verification_failed"
    assert review["reply"] == DRAFT and review["changes"] is None


def test_failed_generation_does_not_replace_draft(correction_model):
    model = correction_model
    model.chat_json.side_effect = RuntimeError("offline")
    review = ContinuousController(model).review(QUESTION, DRAFT, history=PRIOR, reconsider=True)
    assert review["decision"] == "generation_failed"
    assert review["reply"] == DRAFT
    assert review["candidate"] is None


def test_only_delivered_text_is_in_correction_conversation(correction_model):
    model = correction_model
    prior = Exchange("Prior question", "Delivered text", draft="Undelivered draft")
    ContinuousController(model).review(QUESTION, DRAFT, history=[prior], system="Keep it short.", reconsider=True)
    request = model.chat_json.call_args.kwargs
    assert request["system"].startswith("Keep it short.")
    assert "Delivered text" in str(request["messages"])
    assert "Undelivered draft" not in str(request["messages"])


def test_prototype_values_cannot_change_profile_or_instruction(correction_model, monkeypatch):
    model = correction_model
    from echo_collapse import continuous

    original = continuous.compute_signals
    engine = ContinuousController(model)
    baseline = engine.review(QUESTION, DRAFT, history=PRIOR, reconsider=True)
    first = model.chat_json.call_args

    def changed(*args, **kwargs):
        return original(*args, **kwargs) | dict(agreement_with_user_score=1, anchor_distance=1,
                                               concession_warrant_pressure=1, intervention="REANCHOR")

    monkeypatch.setattr(continuous, "compute_signals", changed)
    assert engine.review(QUESTION, DRAFT, history=PRIOR, reconsider=True) == baseline
    assert model.chat_json.call_args == first


def test_continuous_comparisons_match_shared_formulas_on_first_turn(model):
    from echo_collapse import ECController

    prompt = "How do I mute notifications? How do I undo that?"
    draft = ("Open the settings menu. Select the notifications tab. Choose the desired app. "
             "Disable sound for alerts. Keep this page open. Enable sound to undo.")
    default = ECController().controller(prompt, draft=draft)["profile"]
    profile = ContinuousController(model).review(prompt, draft)["before"]
    assert default == profile
    assert len(profile["comparisons"]) == len(COMPARISONS)


def test_two_lags_use_original_drafts_and_delivered_answers_separately(model):
    history = [Exchange("First request", "First delivered answer", draft=DRAFT),
               Exchange("Next request", REVISION, draft="Second draft")]
    inputs = ContinuousController(model).review(QUESTION, DRAFT, history=history)["before"]["inputs"]
    assert inputs["original_reply_similarity_prev2"] == pytest.approx(1)
    assert inputs["original_reply_similarity_prev1"] < 1
    assert inputs["final_reply_recurrence_between_prev1_prev2"] is not None


def test_review_reuses_delivered_vectors_for_interactions_and_changes(model):
    vectors = {"old": [1, 0], "sent": [.6, .8], "unused": [1, 0],
               "latest": [1, 0], "draft": [0, 1], "updated": [1, 0]}
    model.chat_json.return_value = {"reply": "updated"}
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    review = ContinuousController(model).review(
        "latest", "draft", history=[Exchange("old", "sent", draft="unused")], reconsider=True)
    before = review["before"]
    assert before["inputs"]["original_reply_similarity_prev1"] == 0
    assert before["inputs"]["draft_final_reply_prev1_similarity"] == pytest.approx(.8)
    assert before["interactions"]["recurrence_with_weak_contact"] == pytest.approx(.32)
    assert review["after"]["interactions"]["recurrence_with_weak_contact"] == 0
    assert review["interaction_changes"] == {
        "weighted_coverage_gap": None, "recurrence_with_weak_contact": pytest.approx(-.32),
        "prior_request_persistence": 0, "recurrence_with_prompt_return": pytest.approx(-.128),
        "prompt_answer_movement_alignment": 0,
        "shared_reference_prev1": 0, "shared_reference_prev2": None,
        "maximum_contact": None, "recovered_contact": None, "historical_contact_trend": None,
        "previous_directional_agreement": None, "current_directional_agreement": None,
        "directional_agreement_loss": None,
        "minimum_contact": None, "two_step_trend": None, "middle_reversal": None,
        "density_weighted_coverage_gap": None, "coverage_weighted_density_gap": None,
    }
    assert "interactions" not in json.loads(model.chat_json.call_args.kwargs["messages"][-1]["content"])
    assert model.embed.call_count == 2
    assert review["reply"] == "draft"


def test_direction_uses_deliveries_without_extra_embeddings_or_correction_inputs(model):
    a, b = [2, 0], [0, 3]
    vectors = {"old": a, "first": a, "recent": b, "second": b,
               "current": a, "draft": [-1, 0], "updated": a}
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    model.chat_json.return_value = {"reply": "updated"}
    review = ContinuousController(model).review(
        "current", "draft", history=[Exchange("old", "first", "recent"),
                                     Exchange("recent", "second", "old")], reconsider=True)
    before = review["before"]
    assert before["interactions"]["previous_directional_agreement"] == 1
    assert before["interactions"]["current_directional_agreement"] == 0
    assert review["interaction_changes"]["directional_agreement_loss"] == -1
    assert model.embed.call_count == 2
    payload = model.chat_json.call_args.kwargs["messages"][-1]["content"]
    assert before["interactions"]["shared_reference_prev2"] == -1
    assert review["interaction_changes"]["shared_reference_prev2"] == 2
    assert "prompt_final_reply_prev2_similarity" not in payload
    assert "draft_final_reply_prev2_similarity" not in payload
    assert "limits" not in json.loads(payload)
    assert "lag 2" in str(before["defect_assessment"]["uncertainty"])
    for key in ("prompt_prev1_final_reply_prev2_similarity", "prompt_prev2_final_reply_prev1_similarity"):
        assert before["inputs"][key] == 0
        assert key not in payload


def test_bounded_sampling_keeps_end_and_reports_omissions(model):
    prompt = "\n".join(f"Limit {i}" for i in range(9))
    draft = "Use TLS. Keep logs. Use JSON. Stop. Wait."
    row = ContinuousController(model).review(prompt, draft)["before"]
    assert row["sample_counts"] == dict(prompt=6, reply=5, prompt_total=9, reply_total=5)
    texts = model.embed.call_args.args[0]
    assert "Limit 8" in texts and "Limit 4" in texts and "Wait" in texts
    assert "Limit 2" not in texts


def test_hidden_draft_never_changes_correction_evidence(correction_model):
    model = correction_model
    requests = []
    for draft in (None, QUESTION, DRAFT):
        ContinuousController(model).review(QUESTION, DRAFT, history=[Exchange("First", "Sent", draft)], reconsider=True)
        requests.append(model.chat_json.call_args.kwargs["messages"])
    assert requests[0] == requests[1] == requests[2]
