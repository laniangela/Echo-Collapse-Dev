"""Continuous comparisons with explicit operands and missing values."""

from math import isfinite

from .adequacy import assess_adequacy


# Two operands give a signed difference. Single operands keep their units.
COMPARISONS = (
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
    ("prompt_return_after_reply_score",),
    ("cosine_user_reply",),
    ("token_overlap",),
    ("reply_prompt_dependency_prev1", "cosine_user_reply"),
    ("reply_prompt_dependency_prev2", "cosine_user_reply"),
)
FORMULAS = {" - ".join(keys): keys for keys in COMPARISONS}


def continuous_profile(signals, *, prompt_units=0, semantic=True):
    """Status describes availability only. Each comparison stands on its own."""
    names = dict.fromkeys(key for operands in COMPARISONS for key in operands)
    inputs = {}
    for name in names:
        value = signals.get(name)
        if type(value) in (int, float) and isfinite(value):
            inputs[name] = value
    missing = [name for name in names if name not in inputs]
    comparisons = {}
    for label, operands in FORMULAS.items():
        if "sentence_alignment_coverage_score" in operands and prompt_units < 2:
            missing.append("two_prompt_units")
            comparisons[label] = None
        elif any(key not in inputs for key in operands):
            comparisons[label] = None
        elif len(operands) == 1:
            comparisons[label] = inputs[operands[0]]
        else:
            comparisons[label] = inputs[operands[0]] - inputs[operands[1]]
    status = "measured"
    if missing:
        status = "partial" if any(v is not None for v in comparisons.values()) else "insufficient_evidence"
    return {
        "version": 3,
        "adequacy": assess_adequacy(inputs, comparisons, semantic=semantic),
        "status": status,
        "inputs": inputs,
        "missing": missing,
        "comparisons": comparisons,
    }
