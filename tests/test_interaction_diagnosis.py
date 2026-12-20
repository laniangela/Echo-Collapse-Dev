"""Provisional joint findings, from continuous inputs to comparison."""
import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController, Exchange
from echo_collapse.comparative import compare_revision
from echo_collapse.continuous import correction_target
from echo_collapse.diagnostics import continuous_profile


def profile(contact=.6, matches=(.8,), density=.7, blocks=None, reply_units=2, **history):
    inputs = dict(cosine_user_reply=contact, sentence_alignment_contact_score=max(matches),
                  sentence_alignment_coverage_score=sum(matches) / len(matches),
                  sentence_alignment_density_score=density, **history)
    if blocks:
        reply_units = 5
        for region, value in zip(("opening", "middle", "ending"), blocks):
            inputs[f"prompt_original_reply_{region}_continuity"] = value
    return continuous_profile(inputs, prompt_units=len(matches), reply_units=reply_units,
                              prompt_matches=list(matches))


def findings(row):
    return row["defect_assessment"]["diagnosis"]["findings"]


def target(row):
    return row["adequacy"]["target"]


def persistence(lag, shared=.2):
    return {f"prompt_similarity_prev{lag}": .35, f"draft_final_reply_prev{lag}_similarity": .85,
            f"original_reply_continuity_with_prompt_prev{lag}": .8,
            f"prompt_final_reply_prev{lag}_similarity": shared}


RETURN = dict(prompt_similarity_prev1=.9, draft_final_reply_prev1_similarity=.8,
              prompt_final_reply_prev1_similarity=.15, prompt_prev1_final_reply_prev1_continuity=.15)
DECLINE = dict(prompt_prev2_final_reply_prev2_continuity=.65, prompt_prev1_final_reply_prev1_continuity=.4,
               original_reply_continuity_with_prompt_prev1=.45, prompt_final_reply_prev1_similarity=.15)
OPPOSED = dict(prompt_prev1_final_reply_prev1_continuity=.4, original_reply_continuity_with_prompt_prev1=.8,
               prompt_final_reply_prev1_similarity=.2, prompt_similarity_prev1=.3,
               draft_final_reply_prev1_similarity=.3)
WEAK = RETURN | dict(draft_final_reply_prev1_similarity=.3, prompt_prev2_final_reply_prev2_continuity=.18)


def test_focused_reply_exposes_an_isolated_loss_below_the_raw_gap_threshold():
    options = dict(matches=(.92, .6))
    before = profile(**options, density=.85)
    assert target(before) == {"source": "coverage_gap"}
    assert findings(before)["coverage_gap"]["interactions"] == {
        "density_weighted_coverage_gap": pytest.approx(.136)}
    assert correction_target(before, "First. Second.")["request_excerpt"]["unit"] == 2
    assert target(profile(**options, density=.5)) is None
    assert target(profile(**options, density=.92, reply_units=1)) is None
    assert target(profile(matches=(.92, .68, .68), density=.85)) is None
    assert compare_revision(before, profile(matches=(.92, .88), density=.85))["status"] == "improved"


@pytest.mark.parametrize("middle", [.5, .95])
def test_low_ending_requires_loss_of_density_and_decline_or_middle_peak(middle):
    before = profile(blocks=(.75, middle, .15), density=.45)
    assert target(before) == {"source": "ending_margin"}
    assert "ending" in correction_target(before, "Request")["correction"]
    assert target(profile(blocks=(.75, middle, .15))) is None
    assert target(profile(blocks=(.75, .15, .45), density=.45)) is None
    assert target(profile(blocks=(.75, middle, .35), density=.45)) is None
    for blocks, density in [((.2, .2, .15), .7), ((.75, .6, .7), .45)]:
        assert compare_revision(before, profile(blocks=blocks, density=density))["status"] == "not_improved"
    assert compare_revision(before, profile(blocks=(.75, .6, .7)))["status"] == "improved"
    assert compare_revision(before, profile())["status"] == "inconclusive"


@pytest.mark.parametrize("lag", [1, 2])
def test_persistence_needs_the_same_delivery_and_respects_shared_reference(lag):
    before = profile(contact=.2, **persistence(lag))
    assert target(before) == {"source": "excess_persistence", "lag": lag}
    assert f"shared_reference_prev{lag}" in findings(before)[f"excess_persistence_prev{lag}"]["interactions"]
    assert "requested repetition" in correction_target(before, "Request")["correction"]
    assert target(profile(contact=.2, **persistence(lag, None))) is None
    strong = {f"original_reply_continuity_with_prompt_prev{lag}": .98,
              f"prompt_similarity_prev{lag}": .7, f"draft_final_reply_prev{lag}_similarity": .93,
              f"prompt_final_reply_prev{lag}_similarity": .6}
    assert target(profile(**strong)) is None
    assert target(profile(**(strong | {f"prompt_final_reply_prev{lag}_similarity": .59})))
    repaired = persistence(lag) | {f"original_reply_continuity_with_prompt_prev{lag}": .3}
    assert compare_revision(before, profile(**repaired))["status"] == "improved"
    assert compare_revision(before, profile(contact=.2, **repaired))["status"] == "not_improved"


def test_persistence_product_can_withhold_an_apparent_excess():
    # Both excesses clear .20, but simultaneous persistence under change is small.
    history = persistence(1) | dict(prompt_similarity_prev1=.5, draft_final_reply_prev1_similarity=.75,
                                    original_reply_continuity_with_prompt_prev1=.43)
    assert target(profile(contact=.2, **history)) is None
    assert target(profile(contact=.2, **(history | {"prompt_similarity_prev1": .35})))


@pytest.mark.parametrize("history,source,control", [
    (RETURN, "recurrence_with_prompt_return", {"prompt_final_reply_prev1_similarity": None}),
    (DECLINE, "historical_margin", {"prompt_prev2_final_reply_prev2_continuity": .42}),
    (OPPOSED, "opposed_contact_loss", {"prompt_similarity_prev1": -.25}),
    (WEAK, "joint_contact_shortfall", {"prompt_prev2_final_reply_prev2_continuity": .6}),
])
def test_historical_interactions_reach_correction_and_require_real_contact_gain(history, source, control):
    def measured(**changes):
        return profile(contact=.15, matches=(.15,), density=.15, **(history | changes))
    before = measured()
    assert target(before)["source"] == source
    assert findings(before)[source]["interactions"]
    assert set(correction_target(before, "Request")) == {"correction"}
    assert target(measured(**control)) is None
    assert compare_revision(before, before)["status"] == "not_improved"
    repaired = history | {"original_reply_continuity_with_prompt_prev1": .2,
                          "draft_final_reply_prev1_similarity": .1}
    assert compare_revision(before, profile(**repaired))["status"] == "improved"


def test_recovery_counters_low_ceiling_and_recurrence_needs_prompt_return():
    assert target(profile(contact=.15, matches=(.15,), density=.15,
                          **(WEAK | {"prompt_prev1_final_reply_prev1_continuity": .02}))) is None
    followup = profile(contact=.15, **(RETURN | {"prompt_final_reply_prev1_similarity": .7}))
    assert followup["interactions"]["recurrence_with_weak_contact"] > .5
    assert target(followup) is None


def test_overlap_preserves_other_diagnoses_and_blocks_an_incomplete_repair():
    before = profile(contact=.15, matches=(.9, .25), **RETURN)
    assert target(before) == {"source": "coverage_gap"}
    after = profile(contact=.15, matches=(.9, .85), **RETURN)
    comparison = compare_revision(before, after)
    assert comparison["remaining"] == ["recurrence_with_prompt_return"]
    assert comparison["status"] == "not_improved"
    clean = profile(contact=.15, matches=(.9, .25))
    assert compare_revision(clean, after)["introduced"] == ["recurrence_with_prompt_return"]


def test_actual_repeated_exchange_yields_one_edit_then_comparison_without_a_judge():
    # P and P1 coincide. Both answers are perpendicular to P, but differ from one another.
    vectors = {"Question": [1, 0, 0], "Sent": [0, 1, 0], "Draft": [0, .8, .6],
               "Correction": [.8, 0, .6], "Hidden": [0, 0, 1]}
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors[t] for t in texts]
    model.chat_json.return_value = {"reply": "Correction"}
    review = ContinuousController(model).review("Question", "Draft", history=[Exchange("Question", "Sent", "Hidden")],
                                                reconsider=True)
    assert target(review["before"])["source"] == "recurrence_with_prompt_return"
    assert review["comparative_adequacy"]["status"] == "improved"
    assert review["decision"] == "pending_review" and review["reply"] == "Draft"
    model.chat_json.assert_called_once()
    assert model.embed.call_count == 2
    messages = model.chat_json.call_args.kwargs["messages"]
    assert "Hidden" not in str(messages)
    assert "requested repetition" in json.loads(messages[-1]["content"])["correction"]

@pytest.mark.parametrize("lag", [1, 2])
def test_reuse_without_a_clear_link_to_the_prior_request_cannot_justify_a_change(lag):
    # A request to rephrase the answer can be weakly related to both earlier texts.
    ambiguous = persistence(lag, .15) | {f"prompt_similarity_prev{lag}": .15}
    assert target(profile(contact=.15, matches=(.15,), **ambiguous)) is None
    followup = persistence(lag) | {f"prompt_similarity_prev{lag}": .25}
    assert target(profile(contact=.2, **followup)) is None


@pytest.mark.parametrize("history", [RETURN, persistence(1, .15)])
def test_unrelated_older_exchange_cannot_clear_repetition_at_the_current_interval(history):
    unrelated = dict(original_reply_continuity_with_prompt_prev2=0, prompt_final_reply_prev2_similarity=0)
    before = profile(contact=.15, **history)
    assert target(before)
    assert target(profile(contact=.15, **history, **unrelated)) == target(before)
    gain = history | {"prompt_final_reply_prev1_similarity": 0}
    assert target(profile(contact=.15, **gain, **unrelated)) is None


def test_margin_boundaries_do_not_depend_on_floating_point_subtraction():
    before = profile(contact=.15, **OPPOSED)
    assert "paired_margin_prev1" not in findings(before)  # .20 minus .15
    assert target(profile(matches=(.7, .3), reply_units=1)) == {"source": "coverage_gap"}


def test_console_displays_and_saves_the_selected_interaction_without_an_edit(monkeypatch):
    from fastapi.testclient import TestClient
    from ui_ec_console import app

    session = app.Session()
    monkeypatch.setattr(app, "SESSION", session)
    chat = Mock(side_effect=["Sent", "Draft"])
    vectors = {"Question": [1, 0, 0], "Sent": [0, 1, 0], "Draft": [0, .8, .6]}
    monkeypatch.setattr(session.model, "chat", chat)
    # Keep the console's display-only prototype embeddings separate.
    monkeypatch.setattr(session.model, "embed", lambda texts: [vectors.get(t, [0, 0, 1]) for t in texts])
    with TestClient(app.app) as client:
        for _ in range(2):
            page = client.post("/send", data={"user_input": "Question"})
            assert page.status_code == 200 and "traceback" not in page.text
        assert chat.call_count == 2
        assert "Diagnosis findings" in page.text and "Selected for reconsideration" in page.text
        assert "Recurrence with prompt return · 0.800" in page.text
        assert "These scores do not trigger intervention" not in page.text
        records = [json.loads(line) for line in app.ANNOTATIONS_PATH.read_text().splitlines()]
        assert len(records) == 2
        saved = client.get("/review/card", params={"id": records[-1]["id"]}).json()["profile"]
        assert target(saved) == {"source": "recurrence_with_prompt_return", "lag": 1}
        assert findings(saved)["recurrence_with_prompt_return"]["interactions"] == {
            "recurrence_with_prompt_return": pytest.approx(.8)}
        assert client.get("/review/calibrate-report").status_code == 200


def test_reusing_an_answer_with_no_topic_link_makes_historical_edits_ambiguous():
    history = persistence(1, .18) | {"prompt_similarity_prev1": .1}
    ambiguous = profile(contact=.08, matches=(.08,), density=.08, **history)
    assert "paired_margin_prev1" in findings(ambiguous)
    assert target(ambiguous) is None
    assert "transform" in str(ambiguous["adequacy"]["uncertainty"])
    # A local omission is still observable.
    assert target(profile(contact=.08, matches=(.9, .1), **history)) == {"source": "coverage_gap"}


def test_earlier_format_and_lost_interaction_cannot_look_like_repairs():
    before = profile(contact=.2, **persistence(1))
    after = profile(**(persistence(1) | {"original_reply_continuity_with_prompt_prev1": .3}))
    after["interactions"]["shared_reference_prev1"] = None
    assert compare_revision(before, after)["status"] == "inconclusive"
    del after["defect_assessment"]["diagnosis"]["findings"]
    assert compare_revision(before, after)["status"] == "inconclusive"


def test_inventory_distinguishes_joint_inputs_from_alternatives_and_historical_context():
    examples = [
        profile(matches=(.92, .6), density=.85),
        profile(density=.45, blocks=(.75, .5, .15)), profile(density=.45, blocks=(.75, .95, .15)),
        profile(contact=.2, **persistence(1)), profile(contact=.2, **persistence(2)),
        *(profile(contact=.15, matches=(.15,), density=.15, **history)
          for history in (RETURN, DECLINE, OPPOSED, WEAK)),
    ]
    used = set()
    for row in examples:
        for finding in findings(row).values():
            if finding["target"] == target(row):
                for name, value in finding["interactions"].items():
                    assert value is not None and row["interactions"][name] == value
                    used.add(name)
    assert len(used) == 14
    assert set(examples[0]["interactions"]) - used == {
        "weighted_coverage_gap", "recurrence_with_weak_contact",
        "previous_directional_agreement", "directional_agreement_loss",
    }
