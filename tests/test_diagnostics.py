import pytest

from echo_collapse.diagnostics import continuous_profile
from echo_collapse.metrics import PAPER_SIGNALS, EMBEDDING_SIGNALS


def test_evidence_is_independent_of_prototypes_and_router():
    names = set(PAPER_SIGNALS + EMBEDDING_SIGNALS)
    prototypes = set("""agreement_affordance_score agreement_with_user_score anchor_distance
        claim_pressure_semantic_score recap_restate_semantic_score scope_correction_score
        semantic_independence_score settled_state_ignored_semantic_score task_coupling_anchor_score
        task_misalignment_feedback_score turn_resolution_score unresolved_need_semantic_score
        user_pressure_score""".split())
    signals = dict.fromkeys(names - prototypes, .5)
    expected = continuous_profile(signals, prompt_units=2)
    assert expected["status"] == "measured"
    assert set(expected["inputs"]) <= names - prototypes
    signals.update(dict.fromkeys(prototypes, 1))
    signals.update(intervention="REANCHOR", concession_warrant_pressure=1, branch_markers=99)
    assert continuous_profile(signals, prompt_units=2) == expected


def test_console_and_review_share_evidence():
    import asyncio
    import json
    from ui_ec_console import app

    session = app.Session()
    _, payload = asyncio.run(session.one_turn("Open the settings menu."))
    evidence = app._console_diagnostics_view(payload)["profile"]
    assert evidence["comparisons"]
    record = json.loads(app.ANNOTATIONS_PATH.read_text())
    assert record["profile"] == evidence
    session.reset_conversation()
    assert json.loads(app.review_card(record["id"]).body)["profile"] == evidence


def test_supplemental_scores_cannot_override_geometry():
    from echo_collapse.metrics import compute_signals

    measurements = compute_signals("one", "two", [1, 0], [0, 1],
                                   supplemental_signals={"cosine_user_reply": 1, "token_overlap": 1})
    assert measurements["cosine_user_reply"] == measurements["token_overlap"] == 0


def test_http_review_and_calibration(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    monkeypatch.setattr(app, "SESSION", app.Session())
    with TestClient(app.app) as client:
        response = client.post("/send", data={"user_input": "Which menu should I open?"})
        assert "profile" in response.text
        record = client.get("/review/next").json()
        assert record["profile"]["comparisons"]
        card = client.get("/review/card", params={"id": record["id"]}).json()
        assert card["profile"] == record["profile"]
        assert client.get("/review/calibrate-report").status_code == 200


def test_complete_three_turn_example_uses_measured_values(turn_context):
    from echo_collapse import ECController

    engine = ECController()
    history = []
    for prompt, draft in [
        ("How do I start?", "Open the settings menu."),
        ("Where are notification options?", "Choose the notifications tab."),
        ("How do I mute alerts? How do I restore them?",
         "Open the settings menu. Choose the notifications tab. Select the desired app. "
         "Disable its sound alerts. Keep this page open. Enable sound to restore alerts."),
    ]:
        context = turn_context(prompt, *history)
        context.draft = draft
        turn = engine.evaluate(context)
        history.append((prompt, turn))
    assert turn.profile["version"] == 3 and turn.profile["status"] == "measured"
    for key, value in turn.profile["inputs"].items():
        assert value is not None and value == pytest.approx(turn.signals[key])


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), True, "0"])
def test_missing_is_not_zero(missing):
    row = continuous_profile(dict(prompt_original_reply_opening_continuity=.75,
                                  prompt_original_reply_middle_continuity=0,
                                  prompt_original_reply_ending_continuity=missing))
    assert row["status"] == "partial"
    assert "prompt_original_reply_ending_continuity" in row["missing"]
    assert row["comparisons"]["prompt_original_reply_opening_continuity - prompt_original_reply_ending_continuity"] is None
    assert row["comparisons"]["prompt_original_reply_opening_continuity - prompt_original_reply_middle_continuity"] == .75


def test_two_turn_evidence_preserves_missing_slot(turn_context):
    from echo_collapse import ECController
    engine = ECController()
    prompt = "Which menu should I open?"
    first = turn_context(prompt)
    first.draft = prompt
    prior = engine.evaluate(first)
    context = turn_context(prompt, (prompt, prior), (prompt, prior))
    context.draft = prompt
    context.prev_original_reply_embeds[-1] = None
    profile = engine.evaluate(context).profile
    for key in ("original_reply_similarity", "reply_prompt_dependency"):
        assert profile["inputs"][key + "_prev2"] == pytest.approx(1)
        assert key + "_prev1" in profile["missing"]


def test_missing_history_and_unsampled_sentences_are_not_zero(turn_context):
    from echo_collapse import ECController
    engine = ECController()
    first = turn_context("Hi")
    first.draft = "Hi"
    turn = engine.evaluate(first)
    key = "prompt_return_after_reply_score"
    assert "sentence_alignment_density_score" in turn.profile["missing"]
    assert key in turn.profile["missing"]
    second = turn_context("Hi", ("Hi", turn))
    second.draft = "Hi"
    assert engine.evaluate(second).profile["comparisons"][key] == 0
    second.prev_final_reply_embeds[-1] = None
    assert key in engine.evaluate(second).profile["missing"]


def test_coverage_needs_multiple_prompt_units():
    signals = dict(sentence_alignment_contact_score=.75, sentence_alignment_coverage_score=.25)
    key = "sentence_alignment_contact_score - sentence_alignment_coverage_score"
    assert continuous_profile(signals, prompt_units=1)["comparisons"][key] is None
    assert continuous_profile(signals, prompt_units=2)["comparisons"][key] == .5


@pytest.mark.parametrize("operands", [
    ("original_reply_continuity_with_prompt_prev1", "cosine_user_reply"),
    ("original_reply_continuity_with_prompt_prev2", "cosine_user_reply"),
    ("sentence_alignment_contact_score", "sentence_alignment_coverage_score"),
    ("sentence_alignment_contact_score", "sentence_alignment_density_score"),
    ("prompt_original_reply_opening_continuity", "prompt_original_reply_middle_continuity"),
    ("prompt_original_reply_middle_continuity", "prompt_original_reply_ending_continuity"),
    ("prompt_original_reply_opening_continuity", "prompt_original_reply_ending_continuity"),
    ("original_reply_similarity_prev1", "prompt_similarity_prev1"),
    ("original_reply_similarity_prev2", "prompt_similarity_prev2"),
    ("final_reply_recurrence_between_prev1_prev2", "prompt_recurrence_between_prev1_prev2"),
    ("prompt_prev1_final_reply_prev1_continuity", "prompt_prev2_final_reply_prev2_continuity"),
    ("cosine_user_reply", "prompt_prev1_final_reply_prev1_continuity"),
    ("reply_prompt_dependency_prev1", "cosine_user_reply"),
    ("reply_prompt_dependency_prev2", "cosine_user_reply"),
])
def test_signed_comparisons_use_the_correct_operands(operands):
    first, second = operands
    key = " - ".join(operands)
    for value in (.25, .5, .75):
        row = continuous_profile({first: .5, second: value}, prompt_units=2)
        assert row["comparisons"][key] == .5 - value


def test_full_profile_matches_explicit_host_history(turn_context):
    from echo_collapse import ContinuousController, ECController, Exchange

    engine = ECController()
    host = ContinuousController()
    generated, delivered = [], []
    for prompt, draft in [
        ("What is the first step?", "Open the settings menu."),
        ("Which menu comes next?", "Choose the notification preferences."),
        ("Repeat that step please.", "Choose the notification preferences."),
    ]:
        context = turn_context(prompt, *generated)
        context.draft = draft
        turn = engine.evaluate(context)
        assert turn.profile == host.review(prompt, draft, history=delivered)["before"]
        generated.append((prompt, turn))
        delivered.append(Exchange(prompt, draft, draft))
