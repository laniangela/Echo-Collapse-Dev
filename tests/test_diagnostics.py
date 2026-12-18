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
    delivered = {"prompt_final_reply_prev1_similarity", "draft_final_reply_prev1_similarity"}
    signals.update(dict.fromkeys(delivered, .5))
    expected = continuous_profile(signals, prompt_units=2, reply_units=2)
    assert expected["status"] == "measured"
    assert set(expected["inputs"]) == (names - prototypes) | delivered
    signals.update(dict.fromkeys(prototypes, 1))
    signals.update(intervention="REANCHOR", concession_warrant_pressure=1, branch_markers=99)
    assert continuous_profile(signals, prompt_units=2, reply_units=2) == expected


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
    assert turn.profile["version"] == 4 and turn.profile["status"] == "measured"
    for key, value in turn.profile["inputs"].items():
        assert value is not None and value == pytest.approx(turn.signals[key])


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), True, "0"])
def test_missing_is_not_zero(missing):
    row = continuous_profile(dict(prompt_original_reply_opening_continuity=.75,
                                  prompt_original_reply_middle_continuity=0,
                                  prompt_original_reply_ending_continuity=missing))
    assert row["status"] == "partial"
    assert "prompt_original_reply_ending_continuity" in row["missing"]
    assert "prompt_original_reply_opening_continuity - prompt_original_reply_ending_continuity" not in row["comparisons"]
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
    assert engine.evaluate(second).profile["inputs"][key] == 0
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
    ("prompt_similarity_prev1", "prompt_final_reply_prev1_similarity"),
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
        row = continuous_profile({first: .5, second: value}, prompt_units=2, reply_units=2)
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


def test_signed_return_uses_delivered_answer_and_preserves_clipped_paper_input():
    from echo_collapse.metrics import compute_signals

    def measured(delivered):
        signals = compute_signals("prompt", "draft", [1, 0], [0, 1],
                                  prev_emb_user=[0, 1], prev_emb_reply=[1, 0],
                                  prev_reply_embeds=[[0, 1]], prev_final_reply_embeds=[delivered])
        return continuous_profile(signals)

    key = "prompt_similarity_prev1 - prompt_final_reply_prev1_similarity"
    row = measured([1, 0])
    assert row["inputs"]["prompt_return_after_reply_score"] == 0
    assert row["inputs"]["reply_prompt_dependency_prev1"] == 0
    assert row["comparisons"][key] == -1
    assert measured([-1, 0])["comparisons"][key] == 1
    assert measured(None)["comparisons"][key] is None
    assert measured(None)["interactions"]["recurrence_with_weak_contact"] is None
    assert row["adequacy"] == measured(None)["adequacy"]
    assert not {"prompt_return_after_reply_score", "token_overlap", "cosine_user_reply"} & row["comparisons"].keys()


@pytest.mark.parametrize("peak,coverage,contact,expected", [(.85,.60,.8,.17),(.45,.20,.3,.03375),(.6,.3,-.2,0)])
def test_weighted_coverage_and_density_require_independent_sample_counts(peak, coverage, contact, expected):
    signals = dict(sentence_alignment_contact_score=peak, sentence_alignment_coverage_score=coverage,
                   sentence_alignment_density_score=peak, cosine_user_reply=contact)
    row = continuous_profile(signals, prompt_units=2, reply_units=1)
    density = "sentence_alignment_contact_score - sentence_alignment_density_score"
    assert row["comparisons"][density] is None and "two_reply_units" in row["missing"]
    assert row["interactions"]["weighted_coverage_gap"] == pytest.approx(expected)
    other = continuous_profile(signals, prompt_units=1, reply_units=2)
    assert other["comparisons"][density] == 0
    assert other["interactions"]["weighted_coverage_gap"] is None


@pytest.mark.parametrize("contact,expected", [(.2,.4096),(.8,.1024),(-.2,.512),(None,None)])
def test_joint_recurrence_uses_final_reply_and_preserves_absence(contact, expected):
    signals = dict(prompt_similarity_prev1=.8, draft_final_reply_prev1_similarity=.8,
                   original_reply_similarity_prev1=0, prompt_prev1_final_reply_prev1_continuity=.2,
                   cosine_user_reply=contact)
    value = continuous_profile(signals)["interactions"]["recurrence_with_weak_contact"]
    if expected is None:
        assert value is None
    else:
        assert value == pytest.approx(expected)


def test_net_change_can_be_derived_even_if_middle_missing():
    from echo_collapse.diagnostics import opening_to_end
    for middle in (.25, None):
        row = continuous_profile(dict(prompt_original_reply_opening_continuity=.75,
                                      prompt_original_reply_middle_continuity=middle,
                                      prompt_original_reply_ending_continuity=.75))
        assert opening_to_end(row) == 0
    assert opening_to_end(continuous_profile({})) is None


def test_old_and_new_review_cards_keep_their_own_formulas(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    monkeypatch.setattr(app, "SESSION", app.Session())
    with TestClient(app.app) as client:
        page = client.post("/send", data={"user_input": "Open the sound menu. Choose an alert."})
        assert "Experimental relationships" in page.text
        record = client.get("/review/next").json()
        assert record["profile"]["version"] == 4
        assert record["profile"]["interaction_version"] == 4
        assert "Density weighted coverage gap" in page.text
        assert "Coverage weighted density gap" in page.text
        assert len(record["profile"]["interactions"]) == 10
        assert "Middle reversal" in page.text
        assert record["profile"]["interactions"]["two_step_trend"] is None
        assert "Prompt answer movement alignment" in page.text
        assert record["profile"]["sample_counts"]["prompt"] == 2
        assert record["profile"]["interactions"]["recurrence_with_weak_contact"] is None
        legacy = dict(record, id="previous-profile", review_card_id="previous-profile",
                      profile={"version": 3, "comparisons": {"prompt_return_after_reply_score": 0}})
        previous = dict(record, id="first-v4", review_card_id="first-v4", profile=dict(record["profile"]))
        previous["profile"].pop("interaction_version")
        previous["profile"]["interactions"] = {
            key: record["profile"]["interactions"][key]
            for key in ("weighted_coverage_gap", "recurrence_with_weak_contact")
        }
        second = dict(record, id="second-v4", review_card_id="second-v4", profile=dict(record["profile"]))
        second["profile"]["interaction_version"] = 2
        second["profile"]["interactions"] = {
            **previous["profile"]["interactions"],
            "coverage_weighted_density_gap": None, "density_weighted_coverage_gap": .3,
        }
        third = dict(record, id="third-v4", review_card_id="third-v4", profile=dict(record["profile"]))
        third["profile"]["interaction_version"] = 3
        third["profile"]["interactions"] = {
            k: v for k, v in record["profile"]["interactions"].items() if k not in TRAJECTORY_KEYS
        }
        with app.ANNOTATIONS_PATH.open("a") as log:
            for card in (legacy, previous, second, third):
                log.write(json.dumps(card) + "\n")
        for card in (record, legacy, previous, second, third):
            saved = client.get("/review/card", params={"id": card["id"]}).json()
            assert saved["profile"] == card["profile"]
        assert client.get("/review/calibrate-report").status_code == 200


@pytest.mark.parametrize("prompt,reply,expected", [
    ("ab", "aa", (.5, 0)),    # Every reply unit matches the same half of the prompt.
    ("aa", "ab", (0, .5)),    # Every prompt unit matches the same half of the reply.
    ("ab", "ac", (.25, .25)), # One match, one unmatched unit on each side.
    ("ab", "ab", (0, 0)),     # Uniformly strong.
    ("ab", "cc", (0, 0)),     # Uniformly weak.
    ("ab", "a", (.5, None)),
    ("a", "ab", (None, .5)),
    ("a", "a", (None, None)),
    ("", "ab", (None, None)),
    ("ab", "", (None, None)),
])
def test_coverage_density_interactions_from_sentence_vectors(prompt, reply, expected):
    from echo_collapse.metrics import sentence_alignment_scores

    vectors = {"a": [1, 0, 0], "b": [0, 1, 0], "c": [0, 0, 1]}
    signals = sentence_alignment_scores(
        user_sentence_embeds=[vectors[x] for x in prompt],
        reply_sentence_embeds=[vectors[x] for x in reply],
    )
    profile = continuous_profile(signals, prompt_units=len(prompt), reply_units=len(reply))
    interactions = profile["interactions"]
    assert (interactions["density_weighted_coverage_gap"],
            interactions["coverage_weighted_density_gap"]) == expected


def test_density_changes_weighted_gap_without_changing_adequacy():
    def profile(density):
        return continuous_profile(dict(
            cosine_user_reply=.8, sentence_alignment_contact_score=.9,
            sentence_alignment_coverage_score=.6, sentence_alignment_density_score=density,
            original_reply_continuity_with_prompt_prev1=.2, reply_prompt_dependency_prev1=.2,
        ), prompt_units=2, reply_units=2)

    focused, mixed = profile(.9), profile(.6)
    assert focused["adequacy"] == mixed["adequacy"]
    assert focused["interactions"]["density_weighted_coverage_gap"] == pytest.approx(.27)
    assert mixed["interactions"]["density_weighted_coverage_gap"] == pytest.approx(.18)
    assert mixed["interactions"]["coverage_weighted_density_gap"] == pytest.approx(.18)
    assert mixed["interactions"]["weighted_coverage_gap"] == focused["interactions"]["weighted_coverage_gap"]
    for key in ("density_weighted_coverage_gap", "coverage_weighted_density_gap"):
        assert profile(float("nan"))["interactions"][key] is None


def exchange_profile(previous_prompt, delivered, prompt, draft, previous_draft=None):
    from echo_collapse.metrics import compute_signals

    signals = compute_signals(
        "current", "draft", prompt, draft,
        prev_emb_user=previous_prompt, prev_emb_reply=delivered,
        prev_user_embeds=[previous_prompt], prev_reply_embeds=[previous_draft],
        prev_final_reply_embeds=[delivered],
    )
    return continuous_profile(signals)


def test_persistence_requires_a_shift_and_a_draft_favoring_the_earlier_request():
    a, b, c = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    def score(old, answer, new, draft):
        return exchange_profile(old, answer, new, draft)["interactions"]["prior_request_persistence"]

    assert score(a, a, b, a) == 1
    assert score(a, a, a, a) == 0
    assert score(a, a, b, b) == 0
    assert score(a, c, b, c) == 0  # Repetition with no pull toward either request.
    assert score(a, a, [3, 4, 0], a) == pytest.approx(.16)


def test_relative_return_distinguishes_follow_up_from_recurring_request():
    def scores(dependency):
        return continuous_profile(dict(
            prompt_similarity_prev1=.8, draft_final_reply_prev1_similarity=.8,
            prompt_prev1_final_reply_prev1_continuity=.2, cosine_user_reply=.2,
            prompt_final_reply_prev1_similarity=dependency,
        ))["interactions"]

    baseline = scores(.2)["recurrence_with_weak_contact"]
    assert baseline == pytest.approx(.4096)
    for dependency, expected in [(-.3, .4096), (.2, .3072), (.8, 0), (.9, 0)]:
        assert scores(dependency)["recurrence_with_weak_contact"] == baseline
        assert scores(dependency)["recurrence_with_prompt_return"] == pytest.approx(expected)
    assert scores(None)["recurrence_with_prompt_return"] is None


@pytest.mark.parametrize("old,answer,new,draft,expected", [
    (0, 0, 1, 1, .5), (0, 1, 1, 0, -.5), (0, 2, 1, 3, 0),
    (0, 0, 0, 1, 0), (0, 0, 1, 0, 0),
    (0, 0, 1, 2, .25),  # Shared departure, unrelated destinations.
])
def test_alignment_tracks_direction_even_when_recurrence_is_identical(old, answer, new, draft, expected):
    basis = [[float(i == j) for j in range(4)] for i in range(4)]
    row = exchange_profile(*(basis[i] for i in (old, answer, new, draft)))
    assert row["interactions"]["prompt_answer_movement_alignment"] == pytest.approx(expected)


def test_movement_alignment_matches_displacements_of_normalized_vectors():
    from math import hypot

    old, answer, new, draft = [3, 4], [2, -1], [-6, 8], [2, 3]
    row = exchange_profile(old, answer, new, draft)
    def unit(vector):
        return [v / hypot(*vector) for v in vector]

    expected = sum((p - u) * (d - a) for u, a, p, d in zip(
        unit(old), unit(answer), unit(new), unit(draft))) / 4
    assert row["interactions"]["prompt_answer_movement_alignment"] == pytest.approx(expected)


def test_exchange_interactions_require_delivery_and_ignore_hidden_draft():
    a, b = [1, 0], [0, 1]
    keys = ["prior_request_persistence", "recurrence_with_prompt_return", "prompt_answer_movement_alignment"]
    missing = exchange_profile(a, None, b, a, previous_draft=a)
    for key in keys:
        assert missing["interactions"][key] is None
        assert exchange_profile(a, a, b, a, a)["interactions"][key] == exchange_profile(a, a, b, a, b)["interactions"][key]
    assert exchange_profile(a, a, b, a, a)["adequacy"] == missing["adequacy"]


TRAJECTORY_KEYS = ("minimum_contact", "two_step_trend", "middle_reversal")


def trajectory(opening, middle, ending):
    signals = {
        "prompt_original_reply_opening_continuity": opening,
        "prompt_original_reply_middle_continuity": middle,
        "prompt_original_reply_ending_continuity": ending,
    }
    row = continuous_profile(signals, prompt_units=1, reply_units=6)
    return tuple(row["interactions"][k] for k in TRAJECTORY_KEYS)


@pytest.mark.parametrize("blocks,expected", [
    ((.8, .8, .8), (.8, 0, 0)),
    ((.2, .2, .2), (.2, 0, 0)),
    ((.8, .6, .3), (.3, .2, 0)),
    ((.8, .3, .3), (.3, 0, 0)),
    ((.3, .6, .8), (.3, -.2, 0)),
    ((.8, .3, .6), (.3, 0, .3)),
    ((.8, .3, .8), (.3, 0, .5)),
    ((.8, .3, .95), (.3, 0, .5)),
    ((.3, .8, .3), (.3, 0, -.5)),
    ((0, 1, 0), (0, 0, -1)),
])
def test_contact_trajectory_examples(blocks, expected):
    assert trajectory(*blocks) == pytest.approx(expected)


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), True])
def test_incomplete_trajectory_has_no_full_draft_readings(invalid):
    for i in range(3):
        blocks = [.8, .4, .6]
        blocks[i] = invalid
        assert trajectory(*blocks) == (None, None, None)


def test_trajectory_symmetry_and_bounds():
    from itertools import product
    for o, m, e in product((0, .25, .5, .75, 1), repeat=3):
        floor, trend, reversal = trajectory(o, m, e)
        assert trajectory(e, m, o) == (floor, -trend, reversal)
        assert 0 <= floor <= 1 and abs(trend) <= .5 and abs(reversal) <= 1
        assert trend * reversal == 0
        assert abs(trend) + abs(reversal) == min(abs(o-m), abs(m-e))
