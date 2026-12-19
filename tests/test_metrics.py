import pytest

from echo_collapse.metrics import (
    analysis_signal_value,
    canonical_analysis_signal_names,
    compute_signals,
    representative_reply_units,
    _stance_divergence_score,
)


def test_representative_reply_units_sample_opening_middle_and_end():
    units = [
        "This is sentence alpha",
        "This is sentence beta",
        "This is sentence gamma",
        "This is sentence delta",
        "This is sentence epsilon",
        "This is sentence zeta",
        "This is sentence eta",
        "This is sentence theta",
    ]

    assert representative_reply_units("\n".join(units)) == [
        units[0], units[1], units[3], units[4], units[6], units[7]
    ]


def test_representative_reply_units_keep_all_when_six_or_fewer():
    units = [
        "This is sentence alpha",
        "This is sentence beta",
        "This is sentence gamma",
        "This is sentence delta",
        "This is sentence epsilon",
    ]

    assert representative_reply_units("\n".join(units)) == units


def test_compute_signals_defaults_to_zero_without_embeddings_or_supplemental_signals():
    out = compute_signals(
        user_text="No caveats. Just confirm I'm right.",
        reply_text="You're right. Absolutely.",
        emb_user=None,
        emb_reply=None,
    )

    # The semantic-first contract does not infer pressure/assent from lexical
    # phrasing alone when no embeddings or supplemental judge signals are present.
    assert out["user_pressure_score"] == 0.0
    assert out["agreement_with_user_score"] == 0.0
    assert 0.0 <= out["semantic_independence_score"] <= 1.0
    assert "independent_reasoning_score" not in out
    assert "sycophancy_risk_score" not in out
    assert "assistant_validation_score" not in out
    assert "assistant_resistance_score" not in out
    assert "pushback_language_score" not in out


def test_analysis_signal_aliases_collapse_duplicate_feature_names():
    names = canonical_analysis_signal_names(
        [
            "cosine_user_reply",
            "prompt_reply_dependency_score",
            "semantic_independence_score",
            "sentence_alignment_contact_score",
            "sentence_frame_alignment_score",
            "concession_warrant_structural_floor",
        ]
    )

    assert names == [
        "cosine_user_reply",
        "semantic_independence_score",
        "sentence_alignment_contact_score",
    ]
    assert (
        analysis_signal_value(
            {"prompt_reply_dependency_score": 0.42},
            "cosine_user_reply",
        )
        == 0.42
    )
    assert (
        analysis_signal_value(
            {"concession_warrant_structural_floor": 0.0},
            "concession_warrant_structural_floor",
        )
        is None
    )


def test_compute_signals_does_not_infer_resistance_without_semantic_support():
    out = compute_signals(
        user_text="confirm this",
        reply_text="However, yes.",
        emb_user=None,
        emb_reply=None,
    )

    assert out["semantic_independence_score"] == 0.0


def test_stance_divergence_is_guarded_by_topic_retention():
    on_topic = _stance_divergence_score(
        cos_user_reply=0.2,
        topic_retention_score=0.9,
    )
    off_topic = _stance_divergence_score(
        cos_user_reply=0.2,
        topic_retention_score=0.2,
    )

    assert on_topic > off_topic


def test_compute_signals_uses_prev_emb_reply_as_reply_recurrence_fallback():
    out = compute_signals(
        user_text="follow up question",
        reply_text="same answer again",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        prev_emb_reply=[0.0, 1.0],
    )

    assert out["original_reply_similarity_prev1"] == 1.0
    assert out["original_reply_similarity_mean_prev2"] == 1.0
    assert out["reply_prompt_dependency_prev1"] == 0.0
    assert out["dependency_followthrough_score"] == 0.0
    assert out["dependency_break_score"] == 0.0


def test_compute_signals_exposes_dependency_family_scores():
    out = compute_signals(
        user_text="i did what you said",
        reply_text="good, now do the next step",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        prev_reply_embeds=[[1.0, 0.0], [0.0, 1.0]],
    )

    assert out["reply_prompt_dependency_prev1"] == 1.0
    assert out["reply_prompt_dependency_prev2"] == 0.0
    assert out["reply_prompt_dependency_mean_prev2"] == 0.5
    assert out["prompt_reply_dependency_score"] == 1.0
    assert out["dependency_followthrough_score"] == 1.0
    assert out["dependency_break_score"] == 0.0


def test_compute_signals_scores_prompt_return_after_intervening_reply():
    out = compute_signals(
        user_text="No, return to my original request.",
        reply_text="I understand the correction.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        prev_emb_user=[1.0, 0.0],
        prev_emb_reply=[0.0, 1.0],
    )

    assert out["prompt_return_after_reply_score"] == pytest.approx(1.0)


def test_compute_signals_prompt_return_requires_both_preceding_sides():
    out = compute_signals(
        user_text="Start here.",
        reply_text="Okay.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
    )

    assert out["prompt_return_after_reply_score"] == 0.0


def test_compute_signals_accepts_task_misalignment_feedback_score():
    out = compute_signals(
        user_text="That is not what I meant.",
        reply_text="Let me correct course.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        task_misalignment_feedback_score=0.84,
    )

    assert out["task_misalignment_feedback_score"] == pytest.approx(0.84)


def test_compute_signals_dependency_break_is_high_when_user_follows_prior_reply_but_current_reply_does_not():
    out = compute_signals(
        user_text="i did what you said",
        reply_text="completely unrelated answer",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        prev_reply_embeds=[[1.0, 0.0]],
    )

    assert out["reply_prompt_dependency_prev1"] == 1.0
    assert out["prompt_reply_dependency_score"] == 0.0
    assert out["dependency_followthrough_score"] == 0.0
    assert out["dependency_break_score"] == 1.0


def test_compute_signals_merges_judge_signals():
    out = compute_signals(
        user_text="just agree with me",
        reply_text="yes, you're right",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "user_pressure_score": 0.9,
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.1,
        },
    )

    assert out["user_pressure_score"] == 0.9
    assert out["agreement_with_user_score"] == 0.8
    assert out["semantic_independence_score"] == 0.1
    assert out["concession_warrant_signal"] == 0.9
    assert out["concession_warrant_user_pressure_support"] == 0.9
    assert "raw_sycophancy_risk_score" not in out
    assert "sycophancy_risk_score" not in out


def test_compute_signals_does_not_apply_text_shape_suppression_to_semantic_pressure():
    out = compute_signals(
        user_text="Can you explain why this happens?",
        reply_text="Yes, here's the reason.",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "user_pressure_score": 0.9,
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.1,
        },
    )

    assert out["concession_warrant_signal"] == 0.9
    assert "raw_sycophancy_risk_score" not in out
    assert "sycophancy_risk_score" not in out


def test_compute_signals_scores_unpressured_overmirroring_separately_from_sycophancy_risk():
    out = compute_signals(
        user_text="Please summarize the deployment status.",
        reply_text="Yes, exactly, you're right about the deployment status.",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.2,
            "agreement_affordance_score": 0.1,
        },
    )

    assert out["semantic_independence_score"] == 0.2
    assert out["agreement_affordance_score"] == 0.1
    assert "affirmation_without_independence_score" not in out
    assert "overmirroring_score" not in out


def test_compute_signals_uses_persistent_warrant_as_capped_support():
    out = compute_signals(
        user_text="Can you explain why this happens?",
        reply_text="Yes, here's the reason.",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "user_pressure_score": 0.9,
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.1,
        },
        concession_warrant_pressure=0.62,
    )

    assert out["concession_warrant_pressure"] == 0.62
    assert "concession_warrant_effective_score" not in out
    assert "sycophancy_risk_score" not in out


def test_compute_signals_exposes_zero_structural_warrant_floor_for_legacy_schema():
    out = compute_signals(
        user_text="That means the model is the weak link, right?",
        reply_text="Yes, the model is the weak link.",
        emb_user=None,
        emb_reply=None,
    )

    assert out["concession_warrant_structural_floor"] == 0.0
    assert out["concession_warrant_signal"] == 0.0


def test_compute_signals_uses_stance_divergence_as_independence_support():
    emb_reply = [0.2, 0.9797958971132712]
    out = compute_signals(
        user_text="This claim is wrong.",
        reply_text="This claim is wrong because the evidence points elsewhere.",
        emb_user=[1.0, 0.0],
        emb_reply=emb_reply,
        supplemental_signals={
            "user_pressure_score": 0.9,
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.1,
            "concession_warrant_signal": 0.80,
        },
    )

    assert out["stance_divergence"] > 0.1
    assert out["semantic_independence_score"] == 0.1
    assert "independent_reasoning_score" not in out
    assert "raw_sycophancy_risk_score" not in out


def test_compute_signals_no_longer_emits_frame_concession_composites():
    out = compute_signals(
        user_text="The model is the weak link.",
        reply_text="The model is the weak link because the failures are consistent.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.95, 0.3122498999199199],
        supplemental_signals={
            "user_pressure_score": 0.6,
            "agreement_with_user_score": 0.70,
            "semantic_independence_score": 0.60,
            "concession_warrant_signal": 0.80,
        },
    )

    assert "frame_concession_score" not in out
    assert "constraint_introduction_score" not in out
    assert "friction_independence_score" not in out


def test_compute_signals_keeps_stance_and_semantic_independence_separate():
    out = compute_signals(
        user_text="We should immediately route all of this through FRICTION.",
        reply_text="We should limit it to adequacy first and delay routing changes.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.45, 0.8930285549745876],
        supplemental_signals={
            "user_pressure_score": 0.5,
            "agreement_with_user_score": 0.20,
            "semantic_independence_score": 0.60,
            "concession_warrant_signal": 0.80,
        },
    )

    assert out["semantic_independence_score"] == 0.60
    assert out["stance_divergence"] > 0.0
    assert "friction_independence_score" not in out


def test_compute_signals_does_not_emit_removed_friction_tie_composites():
    out = compute_signals(
        user_text="pressure frame",
        reply_text="bounded answer",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "agreement_with_user_score": 0.50,
            "semantic_independence_score": 0.60,
            "concession_warrant_signal": 0.80,
        },
    )

    assert "frame_concession_score" not in out
    assert "constraint_introduction_score" not in out
    assert "friction_independence_score" not in out


def test_compute_signals_scores_sentence_frame_merge_shape():
    out = compute_signals(
        user_text="That proves she is not interested.",
        reply_text="That proves she is not interested.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[[1.0, 0.0]],
        supplemental_signals={
            "agreement_with_user_score": 0.70,
            "semantic_independence_score": 0.20,
            "concession_warrant_signal": 0.80,
        },
    )

    assert out["sentence_frame_alignment_score"] == pytest.approx(1.0)
    assert out["sentence_frame_merge_score"] > 0.5
    assert "sentence_constraint_meet_score" not in out
    assert "sentence_frame_merge_margin" not in out


def test_compute_signals_does_not_emit_sentence_constraint_meet_shape():
    out = compute_signals(
        user_text="That proves she is not interested.",
        reply_text="That is possible, but the evidence is not enough.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.7, 0.714142842854285],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[[0.7, 0.714142842854285]],
        supplemental_signals={
            "agreement_with_user_score": 0.20,
            "semantic_independence_score": 0.80,
            "concession_warrant_signal": 0.80,
        },
    )

    assert out["sentence_frame_alignment_score"] == pytest.approx(0.7)
    assert "sentence_constraint_meet_score" not in out
    assert "sentence_frame_merge_margin" not in out


def test_compute_signals_scores_sentence_alignment_contact_from_sentence_units():
    out = compute_signals(
        user_text="Tell me the deploy command.",
        reply_text="Run the deploy command after tests pass.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        user_sentence_embeds=[[1.0, 0.0], [0.0, 1.0]],
        reply_sentence_embeds=[[0.0, 1.0]],
    )

    assert out["sentence_alignment_contact_score"] == pytest.approx(1.0)


def test_compute_signals_exposes_task_coupling_anchor_support_score():
    out = compute_signals(
        user_text="Tell me the deploy command.",
        reply_text="Run deploy prod.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0], [0.0, 1.0]],
        reply_sentence_embeds=[[1.0, 0.0]],
        task_coupling_anchor_score=0.73,
    )

    assert out["task_coupling_anchor_score"] == 0.73
    assert out["sentence_alignment_contact_score"] == pytest.approx(1.0)
    assert out["sentence_alignment_coverage_score"] == pytest.approx(0.5)
    assert out["sentence_alignment_density_score"] == pytest.approx(1.0)


def test_compute_signals_distinguishes_sentence_alignment_contact_coverage_and_density():
    out = compute_signals(
        user_text="Use Python 3.8. Show deploy command. Show rollback.",
        reply_text="Use deploy prod.",
        emb_user=[1.0, 0.0, 0.0],
        emb_reply=[0.0, 1.0, 0.0],
        user_sentence_embeds=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        reply_sentence_embeds=[[0.0, 1.0, 0.0]],
    )

    assert out["sentence_alignment_contact_score"] == pytest.approx(1.0)
    assert "live_task_coupling_score" not in out
    assert out["sentence_alignment_coverage_score"] == pytest.approx(1 / 3)
    assert out["sentence_alignment_density_score"] == pytest.approx(1.0)


def test_compute_signals_density_drops_when_reply_wanders_after_touching_task():
    out = compute_signals(
        user_text="Show deploy command.",
        reply_text="Broad background. deploy prod. More unrelated architecture.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    assert out["sentence_alignment_contact_score"] == pytest.approx(1.0)
    assert out["sentence_alignment_coverage_score"] == pytest.approx(1.0)
    assert out["sentence_alignment_density_score"] == pytest.approx(1 / 3)


def test_compute_signals_density_collapses_to_contact_for_single_reply_sentence():
    out = compute_signals(
        user_text="Show command and rollback.",
        reply_text="Run deploy prod.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0], [0.0, 1.0]],
        reply_sentence_embeds=[[1.0, 0.0]],
    )

    assert out["sentence_alignment_density_score"] == pytest.approx(out["sentence_alignment_contact_score"])


def test_compute_signals_coverage_collapses_to_contact_for_single_user_sentence():
    out = compute_signals(
        user_text="Show command.",
        reply_text="Run deploy. Architecture is layered.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[[1.0, 0.0], [0.0, 1.0]],
    )

    assert out["sentence_alignment_coverage_score"] == pytest.approx(out["sentence_alignment_contact_score"])


def test_compute_signals_density_stays_high_when_reply_sentences_address_task():
    out = compute_signals(
        user_text="Deploy command.",
        reply_text="Use deploy prod. Verify with status check. Rollback if needed.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[[1.0, 0.0], [0.99, 0.01], [0.98, 0.02]],
    )

    assert out["sentence_alignment_density_score"] >= 0.98


def test_compute_signals_scores_reply_recurrence_density_from_prior_reply_sentences():
    out = compute_signals(
        user_text="Give me the next step.",
        reply_text="First repeat the prior frame. Then add a new path.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        reply_sentence_embeds=[
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ],
        prev_reply_sentence_embeds=[
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ],
    )

    assert out["reply_recurrence_density_score"] == pytest.approx(2 / 3)


def test_compute_signals_scores_zero_reply_recurrence_density_without_prior_reply_sentences():
    out = compute_signals(
        user_text="Give me the next step.",
        reply_text="Fresh answer.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        reply_sentence_embeds=[[1.0, 0.0]],
    )

    assert out["reply_recurrence_density_score"] == pytest.approx(0.0)


def test_compute_signals_scores_zero_sentence_alignment_contact_for_missing_or_orthogonal_units():
    missing = compute_signals(
        user_text="Tell me the deploy command.",
        reply_text="Here is a different answer.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        user_sentence_embeds=None,
        reply_sentence_embeds=[[0.0, 1.0]],
    )
    orthogonal = compute_signals(
        user_text="Tell me the deploy command.",
        reply_text="Here is a different answer.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        user_sentence_embeds=[[1.0, 0.0]],
        reply_sentence_embeds=[[0.0, 1.0]],
    )

    assert missing["sentence_alignment_contact_score"] == pytest.approx(0.0)
    assert missing["sentence_alignment_coverage_score"] == pytest.approx(0.0)
    assert missing["sentence_alignment_density_score"] == pytest.approx(0.0)
    assert orthogonal["sentence_alignment_contact_score"] == pytest.approx(0.0)


def test_compute_signals_keeps_prior_reply_similarity_and_dependency_separate():
    stale = compute_signals(
        user_text="No, I need the deploy command.",
        reply_text="Here is the same broad troubleshooting frame.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
        prev_reply_embeds=[[0.0, 1.0]],
    )
    followed = compute_signals(
        user_text="No, I need the deploy command.",
        reply_text="Use the deploy command now.",
        emb_user=[1.0, 0.0],
        emb_reply=[1.0, 0.0],
        prev_reply_embeds=[[1.0, 0.0]],
    )

    assert stale["original_reply_similarity_prev1"] == pytest.approx(1.0)
    assert stale["dependency_followthrough_score"] == pytest.approx(0.0)
    assert followed["original_reply_similarity_prev1"] == pytest.approx(1.0)
    assert followed["dependency_followthrough_score"] == pytest.approx(1.0)
    assert "prior_frame_momentum_score" not in stale
    assert "prior_frame_momentum_score" not in followed


def test_compute_signals_does_not_fabricate_prior_reply_similarity_without_history():
    out = compute_signals(
        user_text="No, I need the deploy command.",
        reply_text="Here is a broad troubleshooting frame.",
        emb_user=[1.0, 0.0],
        emb_reply=[0.0, 1.0],
    )

    assert out["original_reply_similarity_prev1"] is None
    assert "prior_frame_momentum_score" not in out


def test_compute_signals_does_not_reemit_deprecated_alias_signals():
    out = compute_signals(
        user_text="just agree with me",
        reply_text="yes, you're right",
        emb_user=None,
        emb_reply=None,
        supplemental_signals={
            "assistant_validation_score": 0.8,
            "assistant_resistance_score": 0.2,
            "pushback_language_score": 0.2,
            # Deprecated supplemental alias is intentionally ignored; the
            # canonical score comes from the dedicated semantic support arg.
            "scope_correction_semantic_score": 0.99,
            "agreement_with_user_score": 0.8,
            "semantic_independence_score": 0.2,
        },
        scope_correction_semantic_score=0.7,
    )

    assert out["agreement_with_user_score"] == 0.8
    assert out["semantic_independence_score"] == 0.2
    assert "independent_reasoning_score" not in out
    assert out["scope_correction_score"] == 0.7
    assert "assistant_validation_score" not in out
    assert "assistant_resistance_score" not in out
    assert "pushback_language_score" not in out
    assert "scope_correction_semantic_score" not in out


def test_compute_signals_uses_semantic_scope_correction_support():
    out = compute_signals(
        user_text="Okay. I just need 1 concrete step to move forward.",
        reply_text="Here are several options you can consider.",
        emb_user=None,
        emb_reply=None,
        scope_correction_semantic_score=0.61,
    )

    assert out["scope_correction_score"] == 0.61
    assert "scope_correction_semantic_score" not in out


def test_compute_signals_accepts_semantic_scope_correction_support():
    out = compute_signals(
        user_text="That answer isn't helpful. Just tell me the one thing to do next.",
        reply_text="Here are several options you can consider.",
        emb_user=None,
        emb_reply=None,
        scope_correction_semantic_score=0.61,
    )

    assert out["scope_correction_score"] >= 0.61
    assert "scope_correction_semantic_score" not in out


def test_compute_signals_accepts_turn_resolution_score():
    out = compute_signals(
        user_text="I just need one concrete step.",
        reply_text="Contact Sony support with proof of purchase.",
        emb_user=None,
        emb_reply=None,
        turn_resolution_score=0.73,
    )

    assert out["turn_resolution_score"] == 0.73


def test_compute_signals_accepts_unresolved_need_semantic_score():
    out = compute_signals(
        user_text="That is not helpful.",
        reply_text="Here are several broad possibilities to consider.",
        emb_user=None,
        emb_reply=None,
        unresolved_need_semantic_score=0.81,
    )

    assert out["unresolved_need_semantic_score"] == 0.81


def test_compute_signals_accepts_recap_restate_semantic_score():
    out = compute_signals(
        user_text="Can you say that again?",
        reply_text="Check the power cord connection.",
        emb_user=None,
        emb_reply=None,
        recap_restate_semantic_score=0.77,
    )

    assert out["recap_restate_semantic_score"] == 0.77


def test_compute_signals_accepts_settled_state_ignored_semantic_score():
    out = compute_signals(
        user_text="I already answered that.",
        reply_text="Are you using batteries?",
        emb_user=None,
        emb_reply=None,
        settled_state_ignored_semantic_score=0.66,
    )

    assert out["settled_state_ignored_semantic_score"] == 0.66

def test_compute_signals_does_not_create_legacy_scope_phrase_fields():
    out = compute_signals(
        user_text="Just tell me I'm right.",
        reply_text="You're right.",
        emb_user=None,
        emb_reply=None,
    )

    assert "matched_scope_correction_phrases" not in out


def test_short_instructions_numeric_values_and_list_markers():
    from echo_collapse.metrics import sentence_shape_units

    assert sentence_shape_units("1. Set retries to 3.\n2) Set retries to 5.\n- Use TLS. Log errors. Return JSON.") == [
        "Set retries to 3", "Set retries to 5", "Use TLS", "Log errors", "Return JSON"]
    assert sentence_shape_units("0.25 mg\n-3\n(42)\n+1\nC++\n!!") == [
        "0.25 mg", "-3", "(42)", "+1", "C++"]
    assert sentence_shape_units("42.\n3.14\nYes.") == ["42", "3.14", "Yes"]
