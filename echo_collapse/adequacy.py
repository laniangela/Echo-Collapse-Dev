"""Decide whether the diagnosis warrants an optional correction."""


def assess_adequacy(defect):
    """Read only the diagnosis and its observations. Never rescore the signals."""
    supporting, contrary, uncertainty = [], [], []
    assessment = dict(version=4, provisional=True, target=None,
                      supporting=supporting, contrary=contrary, uncertainty=uncertainty)
    diagnosis = defect["diagnosis"]
    if diagnosis is None or defect["status"] == "unavailable":
        uncertainty.extend(defect["uncertainty"])
        return assessment

    uncertainty.extend(diagnosis["limits"])
    evidence = defect["evidence"]
    if diagnosis["coverage_gap"]:
        gap = next(item for item in evidence if item["source"] == "coverage_gap")
        contrary.append(dict(comparison="sentence_alignment_contact_score - sentence_alignment_coverage_score",
                             value=gap["magnitude"],
                             observation="Some request units have much weaker matches than the strongest one."))
    if diagnosis["weak_contact"]:
        joint = next(item for item in evidence if item["source"] == "joint_contact_shortfall")
        contrary.append(dict(comparison="cosine_user_reply", value=joint["context"]["whole_text"],
                             strongest_sentence_match=joint["context"]["peak_unit"],
                             observation="Both whole-text and peak sentence similarity are weak."))

    contrasts = diagnosis["contrasts"]
    paired, references = {}, {}
    for lag in (1, 2):
        interval = "one turn ago" if lag == 1 else "two turns ago"
        draft_key = f"original_reply_continuity_with_prompt_prev{lag} - cosine_user_reply"
        request_key = f"prompt_final_reply_prev{lag}_similarity - cosine_user_reply"
        for key, subject, current, other in (
            (draft_key, "draft", "request", "request"),
            (request_key, "request", "draft", "delivered reply"),
        ):
            if key not in contrasts:
                continue
            value = contrasts[key]
            relation = "closer to" if value < 0 else "further from"
            group = supporting if value < 0 else contrary
            group.append(dict(comparison=key, value=value, observation=(
                f"The current {subject} is {relation} the current {current} "
                f"than the {other} from {interval}.")))
        if draft_key in contrasts and request_key in contrasts:
            margin = defect["magnitudes"][f"paired_margin_prev{lag}"]
            if margin:
                paired[lag] = margin
        if diagnosis["weak_contact"] and contrasts.get(request_key, 0) > 0:
            references[lag] = contrasts[request_key]

    # A good topical match does not establish that every requirement was covered.
    if uncertainty:
        return assessment
    if diagnosis["coverage_gap"] and diagnosis["complete_matches"]:
        assessment["target"] = dict(source="coverage_gap")
    elif supporting and contrary:
        uncertainty.append("The available historical comparisons or partial coverage evidence conflict.")
    elif supporting and diagnosis["low_contact"]:
        uncertainty.append("Relative improvement still leaves weak request and draft similarity.")
    elif paired:
        lag = max(paired, key=lambda i: abs(paired[i]))
        if paired[lag] > 0:
            assessment["target"] = dict(source="paired_margin", lag=lag)
    elif references:
        assessment["target"] = dict(source="joint_contact_shortfall", lag=max(references, key=references.get))
    else:
        uncertainty.append("No complete local finding or clear historical comparison establishes a direction.")
    return assessment
