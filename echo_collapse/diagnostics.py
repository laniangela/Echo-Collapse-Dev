"""Continuous comparisons with explicit operands and missing values."""

from math import isfinite

from .adequacy import assess_adequacy


# Ordered pairs always mean first minus second.
COMPARISONS = (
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
)
FORMULAS = {" - ".join(keys): keys for keys in COMPARISONS}
PROFILE_INPUTS = tuple(dict.fromkeys(key for pair in COMPARISONS for key in pair)) + (
    "prompt_return_after_reply_score", "token_overlap", "draft_final_reply_prev1_similarity",
)


def opening_to_end(profile):
    """Compute the net change without counting it alongside both segments."""
    opening = profile["inputs"].get("prompt_original_reply_opening_continuity")
    ending = profile["inputs"].get("prompt_original_reply_ending_continuity")
    return None if opening is None or ending is None else opening - ending


def _clip(value):
    return min(1.0, max(0.0, value))


def _exchange_interactions(inputs):
    """Compare a draft with the last delivered answer over one shared interval."""
    prompt_repeat = inputs.get("prompt_similarity_prev1")
    answer_repeat = inputs.get("draft_final_reply_prev1_similarity")
    prior_contact = inputs.get("prompt_prev1_final_reply_prev1_continuity")
    contact = inputs.get("cosine_user_reply")
    prior_request = inputs.get("original_reply_continuity_with_prompt_prev1")
    prior_answer = inputs.get("prompt_final_reply_prev1_similarity")

    persistence = recurrence = returning = alignment = None
    if None not in (prompt_repeat, answer_repeat, prior_request, contact):
        # A repeated answer must also favor the prior request over the current one.
        pull = max(0.0, _clip(prior_request) - _clip(contact))
        persistence = (1 - _clip(prompt_repeat)) * _clip(answer_repeat) * pull

    if None not in (prompt_repeat, answer_repeat, prior_contact, contact):
        def weak_recurrence(request_weight):
            return (
                request_weight * _clip(answer_repeat)
                * (1 - _clip(prior_contact)) * (1 - _clip(contact))
            )

        recurrence = weak_recurrence(_clip(prompt_repeat))
        if prior_answer is not None:
            # Replace the prompt recurrence factor rather than counting it twice.
            relative_return = max(0.0, _clip(prompt_repeat) - _clip(prior_answer))
            returning = weak_recurrence(relative_return)

    if None not in (contact, prior_answer, prior_request, prior_contact):
        # Dot product of the two displacements between unit vectors.
        # Each displacement has length at most two. Preserve the sign.
        alignment = ((contact - prior_request) + (prior_contact - prior_answer)) / 4

    return {
        "recurrence_with_weak_contact": recurrence,
        "prior_request_persistence": persistence,
        "recurrence_with_prompt_return": returning,
        "prompt_answer_movement_alignment": alignment,
    }


def _trajectory_interactions(inputs):
    """Summarize three sampled blocks while preserving the two signed comparisons."""
    opening = inputs.get("prompt_original_reply_opening_continuity")
    middle = inputs.get("prompt_original_reply_middle_continuity")
    ending = inputs.get("prompt_original_reply_ending_continuity")
    minimum = trend = reversal = None
    if None not in (opening, middle, ending):
        minimum = min(opening, middle, ending)
        first, second = opening - middle, middle - ending
        # Credit only the magnitude shared by both steps. A flat step
        # gives zero for both readings, unlike an unavailable block.
        trend = max(0, min(first, second)) - max(0, min(-first, -second))
        reversal = max(0, min(first, -second)) - max(0, min(-first, second))
    return {
        "minimum_contact": minimum,
        "two_step_trend": trend,
        "middle_reversal": reversal,
    }


def _interactions(inputs, comparisons, *, prompt_units, reply_units):
    """Experimental relationships for inspection only. Keep missing distinct from zero."""
    contact = inputs.get("cosine_user_reply")
    coverage_gap = comparisons["sentence_alignment_contact_score - sentence_alignment_coverage_score"]
    density_gap = comparisons["sentence_alignment_contact_score - sentence_alignment_density_score"]
    weighted = None
    if coverage_gap is not None and contact is not None:
        weighted = _clip(contact) * inputs["sentence_alignment_contact_score"] * coverage_gap

    # Each gap requires variation on its own side. The opposite mean needs
    # only one sampled unit, and can equal the peak by construction.
    density = inputs.get("sentence_alignment_density_score")
    coverage = inputs.get("sentence_alignment_coverage_score")
    request_gap = reply_gap = None
    if reply_units and density is not None and coverage_gap is not None:
        request_gap = density * max(0.0, coverage_gap)
    if prompt_units and coverage is not None and density_gap is not None:
        reply_gap = coverage * max(0.0, density_gap)

    return {
        "weighted_coverage_gap": weighted,
        **_exchange_interactions(inputs),
        **_trajectory_interactions(inputs),
        "density_weighted_coverage_gap": request_gap,
        "coverage_weighted_density_gap": reply_gap,
    }


def continuous_profile(signals, *, prompt_units=0, reply_units=0, semantic=True):
    """Status describes availability only. Each comparison stands on its own."""
    inputs = {}
    missing = []
    for name in PROFILE_INPUTS:
        value = signals.get(name)
        if type(value) in (int, float) and isfinite(value):
            inputs[name] = value
        else:
            missing.append(name)
    comparisons = {}
    for label, (first, second) in FORMULAS.items():
        if second == "sentence_alignment_coverage_score" and prompt_units < 2:
            missing.append("two_prompt_units")
            comparisons[label] = None
        elif second == "sentence_alignment_density_score" and reply_units < 2:
            missing.append("two_reply_units")
            comparisons[label] = None
        elif first not in inputs or second not in inputs:
            comparisons[label] = None
        else:
            comparisons[label] = inputs[first] - inputs[second]
    status = "measured"
    if missing:
        status = "partial" if any(v is not None for v in comparisons.values()) else "insufficient_evidence"
    return {
        "version": 4,
        "adequacy": assess_adequacy(inputs, comparisons, semantic=semantic),
        "status": status,
        "inputs": inputs,
        "missing": missing,
        "sample_counts": {"prompt": prompt_units, "reply": reply_units},
        "comparisons": comparisons,
        "interaction_version": 4,
        "interactions": _interactions(
            inputs, comparisons, prompt_units=prompt_units, reply_units=reply_units,
        ),
    }
