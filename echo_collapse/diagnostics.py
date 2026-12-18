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


def _interactions(inputs, comparisons):
    """Experimental relationships for inspection only. Keep missing distinct from zero."""
    contact = inputs.get("cosine_user_reply")
    gap = comparisons["sentence_alignment_contact_score - sentence_alignment_coverage_score"]
    weighted = None
    if gap is not None and contact is not None:
        weighted = _clip(contact) * inputs["sentence_alignment_contact_score"] * gap

    recurrence = None
    prompt_repeat = inputs.get("prompt_similarity_prev1")
    answer_repeat = inputs.get("draft_final_reply_prev1_similarity")
    prior_contact = inputs.get("prompt_prev1_final_reply_prev1_continuity")
    if None not in (prompt_repeat, answer_repeat, prior_contact, contact):
        recurrence = (
            _clip(prompt_repeat) * _clip(answer_repeat)
            * (1 - _clip(prior_contact)) * (1 - _clip(contact))
        )
    return {"weighted_coverage_gap": weighted, "recurrence_with_weak_contact": recurrence}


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
        "interactions": _interactions(inputs, comparisons),
    }
