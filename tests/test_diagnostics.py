import pytest

from echo_collapse.diagnostics import continuous_profile
from echo_collapse.metrics import PAPER_SIGNALS, EMBEDDING_SIGNALS
from echo_collapse.model_client import LocalHashEmbedding


def test_evidence_is_independent_of_prototypes_and_router():
    names = set(PAPER_SIGNALS + EMBEDDING_SIGNALS)
    prototypes = set("""agreement_affordance_score agreement_with_user_score anchor_distance
        claim_pressure_semantic_score recap_restate_semantic_score scope_correction_score
        semantic_independence_score settled_state_ignored_semantic_score task_coupling_anchor_score
        task_misalignment_feedback_score turn_resolution_score unresolved_need_semantic_score
        user_pressure_score""".split())
    signals = dict.fromkeys(names - prototypes, .5)
    delivered = {"prompt_final_reply_prev1_similarity", "draft_final_reply_prev1_similarity",
                 "prompt_prev1_final_reply_prev2_similarity", "prompt_prev2_final_reply_prev1_similarity"}
    delivered.update({"prompt_final_reply_prev2_similarity", "draft_final_reply_prev2_similarity"})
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
    assert turn.profile["version"] == 5 and turn.profile["status"] == "measured"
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
    assert turn.profile["inputs"]["sentence_alignment_density_score"] == pytest.approx(1)
    assert "two_reply_units" in turn.profile["missing"]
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
    ("draft_final_reply_prev1_similarity", "prompt_similarity_prev1"),
    ("draft_final_reply_prev2_similarity", "prompt_similarity_prev2"),
    ("final_reply_recurrence_between_prev1_prev2", "prompt_recurrence_between_prev1_prev2"),
    ("prompt_prev1_final_reply_prev1_continuity", "prompt_prev2_final_reply_prev2_continuity"),
    ("cosine_user_reply", "prompt_prev1_final_reply_prev1_continuity"),
    ("prompt_final_reply_prev1_similarity", "cosine_user_reply"),
    ("prompt_final_reply_prev2_similarity", "cosine_user_reply"),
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
    comparison = "prompt_final_reply_prev1_similarity - cosine_user_reply"
    assert comparison in {item["comparison"] for item in row["adequacy"]["contrary"]}
    assert comparison not in {item["comparison"] for item in measured(None)["adequacy"]["contrary"]}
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
        assert record["profile"]["version"] == 5
        assert record["profile"]["interaction_version"] == 6
        assert "Density weighted coverage gap" in page.text
        assert "Coverage weighted density gap" in page.text
        assert len(record["profile"]["interactions"]) == 18
        assert "Shared reference prev2" in page.text
        assert "Directional agreement loss" in page.text
        assert "Middle reversal" in page.text
        assert record["profile"]["interactions"]["two_step_trend"] is None
        assert "Prompt answer movement alignment" in page.text
        assert record["profile"]["sample_counts"]["prompt"] == 2
        assert record["profile"]["interactions"]["recurrence_with_weak_contact"] is None
        legacy = dict(record, id="previous-profile", review_card_id="previous-profile",
                      profile={"version": 3, "comparisons": {"prompt_return_after_reply_score": 0}})
        old_gate = dict(record, id="earlier-gate", review_card_id="earlier-gate",
                        profile=dict(record["profile"], adequacy={"version": 3, "estimate": "likely_adequate",
                                                                  "target": None}))
        assert "estimate" not in record["profile"]["adequacy"]
        previous = dict(record, id="first-v4", review_card_id="first-v4", profile=dict(record["profile"], version=4))
        previous["profile"].pop("interaction_version")
        previous["profile"]["interactions"] = {
            key: record["profile"]["interactions"][key]
            for key in ("weighted_coverage_gap", "recurrence_with_weak_contact")
        }
        second = dict(record, id="second-v4", review_card_id="second-v4", profile=dict(record["profile"], version=4))
        second["profile"]["interaction_version"] = 2
        second["profile"]["interactions"] = {
            **previous["profile"]["interactions"],
            "coverage_weighted_density_gap": None, "density_weighted_coverage_gap": .3,
        }
        third = dict(record, id="third-v4", review_card_id="third-v4", profile=dict(record["profile"], version=4))
        third["profile"]["interaction_version"] = 3
        third["profile"]["interactions"] = {
            k: v for k, v in record["profile"]["interactions"].items() if k not in TRAJECTORY_KEYS + HISTORY_KEYS + REFERENCE_KEYS
        }
        fourth = dict(record, id="fourth-v4", review_card_id="fourth-v4", profile=dict(record["profile"], version=4))
        fourth["profile"]["interaction_version"] = 4
        fourth["profile"]["interactions"] = {
            k: v for k, v in record["profile"]["interactions"].items() if k not in HISTORY_KEYS + REFERENCE_KEYS
        }
        fifth = dict(record, id="fifth-v4", review_card_id="fifth-v4", profile=dict(record["profile"], version=4))
        fifth["profile"]["interaction_version"] = 5
        fifth["profile"]["interactions"] = {
            k: v for k, v in record["profile"]["interactions"].items() if k not in REFERENCE_KEYS
        }
        with app.ANNOTATIONS_PATH.open("a") as log:
            for card in (legacy, old_gate, previous, second, third, fourth, fifth):
                log.write(json.dumps(card) + "\n")
        for card in (record, legacy, old_gate, previous, second, third, fourth, fifth):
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
    assert exchange_profile(a, a, b, a, a)["adequacy"] == exchange_profile(a, a, b, a, b)["adequacy"]
    assert "delivered reply" in str(exchange_profile(a, a, b, a, a)["adequacy"]["uncertainty"])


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


REFERENCE_KEYS = ("shared_reference_prev1", "shared_reference_prev2")
HISTORY_KEYS = ("historical_contact_trend", "recovered_contact", "maximum_contact",
                "previous_directional_agreement", "current_directional_agreement",
                "directional_agreement_loss")


@pytest.mark.parametrize("levels,expected", [
    ((.8, .6, .4), (.2, 0, .8)), ((.8, .3, .4), (0, .1, .8)),
    ((.8, .3, .95), (0, .5, .95)), ((-.3, -.2, -.1), (-.1, 0, -.1)),
    ((1, -1, 1), (0, 2, 1)), ((.2, .2, .2), (0, 0, .2)),
])
def test_historical_contact(levels, expected):
    signals = dict(zip(("prompt_prev2_final_reply_prev2_continuity",
                        "prompt_prev1_final_reply_prev1_continuity", "cosine_user_reply"), levels))
    interactions = continuous_profile(signals)["interactions"]
    assert tuple(interactions[k] for k in HISTORY_KEYS[:3]) == pytest.approx(expected)
    for key in signals:
        partial = continuous_profile(signals | {key: None})
        assert all(partial["interactions"][k] is None for k in HISTORY_KEYS[:3])


def test_cross_pairs_change_direction_without_changing_adequacy():
    from echo_collapse.metrics import compute_signals

    a, b, c, d, e = [[int(i == j) for i in range(5)] for j in range(5)]
    def measure(first, second, draft=e, semantic=True):
        signals = compute_signals("prompt", "draft", d, draft, prev_user_embeds=[b, a],
                                  prev_reply_embeds=[e, e], prev_final_reply_embeds=[second, first])
        return continuous_profile(signals, semantic=semantic)

    for first, second, name in [(b, c, "prompt_prev1_final_reply_prev2_similarity"),
                                (c, a, "prompt_prev2_final_reply_prev1_similarity")]:
        baseline = measure(first, second)
        assert baseline["inputs"][name] == 1
        changed = measure([-v for v in first], [-v for v in second])
        assert changed["inputs"][name] == -1
        assert baseline["adequacy"] == changed["adequacy"]
        assert baseline["comparisons"] == changed["comparisons"]
        assert baseline["interactions"]["directional_agreement_loss"] == -.5
        assert changed["interactions"]["directional_agreement_loss"] == .5
    missing = measure(None, c)["interactions"]
    assert missing["current_directional_agreement"] == 0
    assert missing["previous_directional_agreement"] is missing["directional_agreement_loss"] is None
    for row in (measure(b, c, c), measure(c, c), measure(b, c, semantic=False)):
        assert row["interactions"]["directional_agreement_loss"] is None


def test_console_saves_three_turn_geometry(monkeypatch):
    import asyncio
    import json
    from ui_ec_console import app

    session = app.Session()
    answers = iter(["first", "second", "third"])
    monkeypatch.setattr(session.model, "chat", lambda *args, **kwargs: next(answers))
    vectors = {"one": [1, 0], "first": [1, 0], "two": [0, 1], "second": [0, 1],
               "three": [1, 0], "third": [-1, 0]}
    monkeypatch.setattr(session.model, "embed", lambda texts: [vectors.get(t, [0, 1]) for t in texts])
    for prompt in ("one", "two", "three"):
        _, payload = asyncio.run(session.one_turn(prompt))
    profile = app._console_diagnostics_view(payload)["profile"]
    assert profile["interactions"]["directional_agreement_loss"] == 1
    record = json.loads(app.ANNOTATIONS_PATH.read_text().splitlines()[-1])
    assert record["profile"] == profile
    assert json.loads(app.review_card(record["id"]).body)["profile"] == profile


@pytest.mark.parametrize("invalid", [[0, 0], [1, 0, 0], LocalHashEmbedding([1, 0])])
def test_invalid_delivered_reference_cannot_supply_direction(invalid):
    from echo_collapse.metrics import compute_signals

    a, b = [1, 0], [0, 1]
    signals = compute_signals("prompt", "answer", a, a, prev_user_embeds=[b, a],
                              prev_final_reply_embeds=[b, invalid])
    row = continuous_profile(signals)
    assert row["interactions"]["previous_directional_agreement"] is None
    assert row["interactions"]["current_directional_agreement"] == 1
    assert row["interactions"]["directional_agreement_loss"] is None


def test_shared_reference_requires_the_same_delivery_and_preserves_lag():
    from echo_collapse.metrics import compute_signals

    a, b = [1, 0], [0, 1]
    def measure(prompt, draft, latest, older):
        row = compute_signals("prompt", "draft", prompt, draft,
                              prev_reply_embeds=[prompt, prompt],
                              prev_final_reply_embeds=[latest, older])
        interactions = continuous_profile(row)["interactions"]
        return interactions["shared_reference_prev1"], interactions["shared_reference_prev2"]

    assert measure(a, b, a, b) == (0, 0)
    assert measure(a, a, a, b) == (1, 0)
    assert measure(a, a, None, a) == (None, 1)
    assert measure(a, [3, 4], a, None) == (.6, None)
    assert measure([3, 4], a, a, None) == (.6, None)
    assert measure(a, [-1, 0], a, b) == (-1, 0)


def test_prior_request_affinity_keeps_both_directions_visible():
    row = continuous_profile(dict(cosine_user_reply=.5,
                                  original_reply_continuity_with_prompt_prev1=.25,
                                  original_reply_continuity_with_prompt_prev2=.75))
    for lag, expected in ((1, -.25), (2, .25)):
        key = f"original_reply_continuity_with_prompt_prev{lag} - cosine_user_reply"
        assert row["comparisons"][key] == expected


def test_console_and_review_preserve_sample_totals(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    session = app.Session()
    monkeypatch.setattr(app, "SESSION", session)
    monkeypatch.setattr(session.model, "chat", lambda *args, **kwargs: "Use TLS. Log errors.")
    prompt = "\n".join(f"Limit {i}" for i in range(8))
    with TestClient(app.app) as client:
        page = client.post("/send", data={"user_input": prompt})
        assert "6/8 prompt · 2/2 reply" in page.text
        record = client.get("/review/next").json()
        saved = client.get("/review/card", params={"id": record["id"]}).json()["profile"]
        assert saved["sample_counts"] == dict(prompt=6, reply=2, prompt_total=8, reply_total=2)
        assert saved["version"] == 5 and saved["adequacy"]["version"] == 4


def test_persistence_requires_positive_previous_match_even_with_signed_advantage():
    row = continuous_profile(dict(cosine_user_reply=-.8, prompt_similarity_prev1=.1,
                                  original_reply_continuity_with_prompt_prev1=-.1,
                                  draft_final_reply_prev1_similarity=1))
    key = "original_reply_continuity_with_prompt_prev1 - cosine_user_reply"
    assert row["comparisons"][key] == pytest.approx(.7)
    assert row["interactions"]["prior_request_persistence"] == 0
