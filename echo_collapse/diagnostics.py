"""Continuous comparisons with explicit operands and missing values."""

from math import isfinite, sqrt, ulp

from .adequacy import assess_adequacy
from .defect_assessment import assess_defect


# Ordered pairs always mean first minus second.
COMPARISONS = (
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
)
FORMULAS = {" - ".join(keys): keys for keys in COMPARISONS}
HISTORICAL_CROSS_PAIRS = (
    "prompt_prev1_final_reply_prev2_similarity",
    "prompt_prev2_final_reply_prev1_similarity",
)
DRAFT_REFERENCES = (
    "original_reply_similarity_prev1", "original_reply_similarity_prev2",
    "reply_prompt_dependency_prev1", "reply_prompt_dependency_prev2",
)
PROFILE_INPUTS = tuple(dict.fromkeys(key for pair in COMPARISONS for key in pair)) + (
    "prompt_return_after_reply_score", "token_overlap", *DRAFT_REFERENCES, *HISTORICAL_CROSS_PAIRS,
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


def _two_step_trend(first, second):
    """Signed amount shared by two successive losses or gains."""
    return max(0, min(first, second)) - max(0, min(-first, -second))


def _direction(start, end, cross_prompt, cross_answer, prompts, answers):
    """Cosine of two displacements, expanded into similarities of unit vectors."""
    if None in (start, end, cross_prompt, cross_answer, prompts, answers):
        return None
    # Identical vectors can yield a cosine a few rounding units below one.
    if max(prompts, answers) >= 1 - 8 * ulp(1.0):
        return None
    dot = (end - cross_answer) + (start - cross_prompt)
    lengths = 2 * sqrt((1 - prompts) * (1 - answers))
    return max(-1.0, min(1.0, dot / lengths))


def _shared_reference(inputs, lag):
    """Largest signed similarity both current texts reach with one delivered answer."""
    prompt = inputs.get(f"prompt_final_reply_prev{lag}_similarity")
    draft = inputs.get(f"draft_final_reply_prev{lag}_similarity")
    return None if prompt is None or draft is None else min(prompt, draft)


def _historical_interactions(inputs, semantic):
    oldest = inputs.get("prompt_prev2_final_reply_prev2_continuity")
    previous = inputs.get("prompt_prev1_final_reply_prev1_continuity")
    current = inputs.get("cosine_user_reply")
    trend = recovery = maximum = None
    if None not in (oldest, previous, current):
        trend = _two_step_trend(oldest - previous, previous - current)
        recovery = max(0, min(oldest, current) - previous)
        maximum = max(oldest, previous, current)

    older = newer = None
    if semantic:
        older = _direction(
            oldest, previous, *map(inputs.get, HISTORICAL_CROSS_PAIRS),
            inputs.get("prompt_recurrence_between_prev1_prev2"),
            inputs.get("final_reply_recurrence_between_prev1_prev2"),
        )
        newer = _direction(
            previous, current, inputs.get("prompt_final_reply_prev1_similarity"),
            inputs.get("original_reply_continuity_with_prompt_prev1"),
            inputs.get("prompt_similarity_prev1"), inputs.get("draft_final_reply_prev1_similarity"),
        )
    return {
        "shared_reference_prev1": _shared_reference(inputs, 1),
        "shared_reference_prev2": _shared_reference(inputs, 2),
        "historical_contact_trend": trend,
        "recovered_contact": recovery,
        "maximum_contact": maximum,
        "previous_directional_agreement": older,
        "current_directional_agreement": newer,
        "directional_agreement_loss": None if older is None or newer is None else older - newer,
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
        trend = _two_step_trend(first, second)
        reversal = max(0, min(first, -second)) - max(0, min(-first, second))
    return {
        "minimum_contact": minimum,
        "two_step_trend": trend,
        "middle_reversal": reversal,
    }


def _interactions(inputs, comparisons, *, prompt_units, reply_units, semantic):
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
        **_historical_interactions(inputs, semantic),
        "density_weighted_coverage_gap": request_gap,
        "coverage_weighted_density_gap": reply_gap,
    }


def continuous_profile(signals, *, prompt_units=0, reply_units=0, semantic=True,
                       prompt_total=None, reply_total=None, prompt_matches=None):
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
    counts = {
        "prompt": prompt_units, "reply": reply_units,
        "prompt_total": prompt_units if prompt_total is None else prompt_total,
        "reply_total": reply_units if reply_total is None else reply_total,
    }
    interactions = _interactions(
        inputs, comparisons, prompt_units=prompt_units, reply_units=reply_units, semantic=semantic,
    )
    return {
        "version": 5,
        "defect_assessment": assess_defect(
            inputs, comparisons, interactions, counts, semantic=semantic, prompt_matches=prompt_matches,
        ),
        "adequacy": assess_adequacy(inputs, comparisons, semantic=semantic),
        "status": status,
        "inputs": inputs,
        "missing": missing,
        "sample_counts": counts,
        "comparisons": comparisons,
        "interaction_version": 6,
        "interactions": interactions,
    }
