"""Provisional conversational fit using only measured relationships."""

# Exploratory cosine margins, independent of historical routing thresholds.
MARGIN = .05
MIN_CONTACT = .30
WEAK_CONTACT = .20
COVERAGE_GAP = .20
NEAR_COPY = .98


def assess_adequacy(inputs, comparisons, *, semantic):
    """Compare the current pair with both cross-turn pairings at each lag."""
    supporting, contrary, uncertainty = [], [], []
    assessment = dict(version=2, provisional=True, estimate="uncertain",
                      supporting=supporting, contrary=contrary, uncertainty=uncertainty)
    if not semantic:
        uncertainty.append("Local hash embeddings cannot measure conversational fit.")
        return assessment

    contact = inputs.get("cosine_user_reply")
    if contact is None:
        uncertainty.append("Current request and draft similarity is unavailable.")
        return assessment
    if contact >= NEAR_COPY:
        uncertainty.append("The draft may simply restate the request.")

    coverage = "sentence_alignment_contact_score - sentence_alignment_coverage_score"
    if comparisons[coverage] is not None and comparisons[coverage] >= COVERAGE_GAP:
        contrary.append(dict(comparison=coverage, value=comparisons[coverage],
                             observation="Some request units have much weaker matches than the strongest one."))

    strongest = inputs.get("sentence_alignment_contact_score")
    weak = contact < WEAK_CONTACT and strongest is not None and strongest < WEAK_CONTACT
    if weak:
        contrary.append(dict(comparison="cosine_user_reply", value=contact,
                             strongest_sentence_match=strongest,
                             observation="Both whole-text and peak sentence similarity are weak."))

    decisive = False
    for lag in (1, 2):
        interval = f"{lag} turn{'s' if lag == 2 else ''} ago"
        recurrence = f"draft_final_reply_prev{lag}_similarity"
        if inputs.get(recurrence, 0) >= NEAR_COPY:
            uncertainty.append(f"The draft repeats a delivered reply from {interval}. Repetition may be requested.")

        # These contrasts share the current cosine. Require agreement, never sum them.
        contrasts = (
            (f"original_reply_continuity_with_prompt_prev{lag}", "draft", "request", "request"),
            (f"prompt_final_reply_prev{lag}_similarity", "request", "draft", "delivered reply"),
        )
        directions = []
        for operand, subject, current, other in contrasts:
            key = f"{operand} - cosine_user_reply"
            gap = comparisons[key]
            if gap is None or abs(gap) <= MARGIN:
                continue
            favors_current = gap < 0
            directions.append(favors_current)
            relation = "closer to" if favors_current else "further from"
            evidence = supporting if favors_current else contrary
            evidence.append(dict(comparison=key, value=gap, observation=(
                f"The current {subject} is {relation} the current {current} "
                f"than the {other} from {interval}.")))
        if len(directions) == 2 and directions[0] == directions[1]:
            decisive = True
        # An unrelated answer need not resemble any prior request.
        previous_advantage = comparisons[f"prompt_final_reply_prev{lag}_similarity - cosine_user_reply"]
        if weak and previous_advantage is not None and previous_advantage > MARGIN:
            decisive = True

    if not decisive:
        uncertainty.append("No clear comparison with a prior exchange establishes a direction.")
    if supporting and contrary:
        uncertainty.append("The available evidence points in different directions.")
    if supporting and contact < MIN_CONTACT:
        uncertainty.append("Relative improvement still leaves weak request and draft similarity.")
    if not uncertainty:
        assessment["estimate"] = "likely_adequate" if supporting else "likely_inadequate"
    return assessment
