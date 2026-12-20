"""Compare remeasured candidates without a second model verdict."""
import json
from unittest.mock import Mock

import pytest

from echo_collapse import ContinuousController
from echo_collapse.comparative import compare_revision
from echo_collapse.diagnostics import continuous_profile


def profile(matches=(.9, .2), contact=.65, density=.8, **signals):
    return continuous_profile(dict(
        cosine_user_reply=contact, sentence_alignment_contact_score=max(matches),
        sentence_alignment_coverage_score=sum(matches) / len(matches),
        sentence_alignment_density_score=density, **signals,
    ), prompt_units=len(matches), reply_units=2, prompt_matches=list(matches))


def test_coverage_improvement_preserves_the_stronger_unit_and_tolerates_small_changes():
    result = compare_revision(profile(), profile((.9, .8), density=.78))
    assert result["status"] == "improved"
    assert result["target"] == {"source": "coverage_gap"}
    assert result["reduction"] == pytest.approx(.30)
    assert result["unit_changes"] == pytest.approx([0, .6])
    assert result["changes"]["density"] == pytest.approx(-.02)
    assert not result["regressions"] and not result["introduced"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("matches,density,contact,loss", [
    ((.2, .2), .8, .65, "unit_1"),       # flatten the gap by deleting the strong answer
    ((.7, .9), .8, .65, "unit_1"),       # improve the mean by sacrificing one requirement
    ((.9, .8), .4, .65, "density"),      # add irrelevant material
    ((.9, .8), .8, .45, "contact"),      # lose the whole request
])
def test_a_smaller_gap_cannot_offset_a_regression(matches, density, contact, loss):
    result = compare_revision(profile(), profile(matches, contact, density))
    assert result["reduction"] > 0 and result["status"] == "not_improved"
    assert loss in result["regressions"]


def test_small_change_across_threshold_and_persistent_gap_do_not_pass():
    for old, new in [((.9, .48), (.9, .52)), ((.9, .1), (.9, .4))]:
        result = compare_revision(profile(old), profile(new))
        assert result["reduction"] > 0
        assert result["status"] == "not_improved"


def test_same_lag_and_positive_part_define_reduction_without_credit_for_overshoot():
    history = dict(original_reply_continuity_with_prompt_prev2=.7, prompt_final_reply_prev2_similarity=.6)
    before = profile((.8, .8), contact=.3, **history)
    after = profile((.8, .8), contact=.9, **history)
    result = compare_revision(before, after)
    assert result["target"] == {"source": "paired_margin", "lag": 2}
    assert result["status"] == "improved"
    assert result["reduction"] == pytest.approx(.3)
    missing = compare_revision(before, profile((.8, .8), contact=.9))
    assert missing["status"] == "inconclusive" and missing["reduction"] is None


def test_a_new_concern_at_another_lag_blocks_replacement_even_if_history_conflicts():
    base = dict(prompt_final_reply_prev1_similarity=.5, prompt_final_reply_prev2_similarity=.9)
    before = profile((.8, .8), contact=.3, original_reply_continuity_with_prompt_prev1=.6,
                     original_reply_continuity_with_prompt_prev2=.31, **base)
    after = profile((.8, .8), contact=.7, original_reply_continuity_with_prompt_prev1=.2,
                    original_reply_continuity_with_prompt_prev2=.9, **base)
    assert after["adequacy"]["target"] is None
    result = compare_revision(before, after)
    assert result["status"] == "not_improved"
    assert "paired_margin_prev2" in result["introduced"]


def test_improving_local_contact_alone_cannot_repair_weak_overall_contact():
    history = dict(original_reply_continuity_with_prompt_prev1=.1, prompt_final_reply_prev1_similarity=.5)
    before = profile((.1, .1), contact=.1, density=.1, **history)
    after = profile((.8, .8), contact=.1, **history)
    result = compare_revision(before, after)
    assert result["target"]["source"] == "joint_contact_shortfall"
    assert result["reduction"] > 0 and result["status"] == "not_improved"
    assert compare_revision(before, profile((.8, .8), contact=.7, **history))["status"] == "improved"


def test_missing_matches_truncation_or_echo_do_not_pass():
    truncated = profile((.9, .8))
    truncated["sample_counts"]["reply_total"] = 10
    missing = profile((.9, .8))
    missing["defect_assessment"]["diagnosis"]["complete_matches"] = False
    for after in (missing, truncated, profile((.9, .8), contact=1)):
        assert compare_revision(profile(), after)["status"] == "inconclusive"


def review_candidate(candidate, **options):
    prompt = "Set a timeout. Log failures."
    draft = "Use a timeout."
    vectors = {prompt: [.8, .6], "Log failures": [0, 1], "Record errors": [0, 1],
               "Use a timeout. Record errors.": [.96, .28]}
    model = Mock()
    model.embed.side_effect = lambda texts: [vectors.get(t, [1, 0]) for t in texts]
    model.chat_json.return_value = {"reply": candidate}
    review = ContinuousController(model).review(prompt, draft, reconsider=True, **options)
    model.chat_json.assert_called_once()
    assert model.embed.call_count == 2
    assert prompt not in model.embed.call_args_list[1].args[0]
    return review


def test_auto_accept_only_delivers_improved_candidate_and_host_can_veto():
    candidate = "Use a timeout. Record errors."
    review = review_candidate(candidate, auto_accept=True)
    assert review["comparative_adequacy"]["status"] == "improved"
    assert review["decision"] == "accepted" and review["reply"] == candidate
    assert review_candidate(candidate)["decision"] == "pending_review"
    veto = review_candidate(candidate, auto_accept=True, accept=lambda *_: False)
    assert veto["decision"] == "rejected" and veto["reply"] == veto["original_reply"]


def test_callback_cannot_bypass_comparison():
    callback = Mock(return_value=True)
    review = review_candidate("Use a timer.", auto_accept=True, accept=callback)
    assert review["comparative_adequacy"]["status"] == "not_improved"
    assert review["decision"] == "retained" and review["reply"] == review["original_reply"]
    callback.assert_not_called()


def test_all_tied_weakest_units_need_improvement():
    # The peak falls by .04 and one weak part stays put, so the gap alone is misleading.
    before = profile((.9, .4, .4), density=.5)
    # Isolate the weakest-unit check from the new focused-coverage finding.
    assert compare_revision(before, profile((.86, .4, .85)))["remaining"] == ["coverage_gap"]
    result = compare_revision(before, profile((.86, .4, .85), density=.5))
    assert not result["remaining"] and not result["regressions"]
    assert result["status"] == "not_improved"


def test_exact_tolerance_is_not_a_loss_or_an_improvement():
    unchanged_strength = compare_revision(profile(), profile((.85, .85)))
    assert unchanged_strength["status"] == "improved"
    exact_gain = compare_revision(profile((.9, .45)), profile((.9, .55)))
    assert exact_gain["status"] == "not_improved"


def test_history_repair_must_preserve_current_request_coverage():
    history = dict(original_reply_continuity_with_prompt_prev1=.8, prompt_final_reply_prev1_similarity=.65)
    before = profile((.6, .6), contact=.3, **history)
    after = profile((1, .55), contact=.9, **history)
    result = compare_revision(before, after)
    assert result["introduced"] == ["coverage_gap"]
    assert result["status"] == "not_improved"


def test_declining_or_deferring_cannot_fall_through_to_automatic_delivery():
    candidate = "Use a timeout. Record errors."
    review = review_candidate(candidate, auto_accept=True, accept=lambda *_: None)
    assert review["decision"] == "pending_review" and review["reply"] == review["original_reply"]
