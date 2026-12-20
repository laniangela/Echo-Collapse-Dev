"""Decide whether the diagnosis warrants an optional correction."""


# Prefer a localized edit. Compare magnitudes only within one source.
_PRIORITY = ("coverage_gap", "ending_margin", "paired_margin", "excess_persistence",
             "recurrence_with_prompt_return", "opposed_contact_loss", "historical_margin",
             "joint_contact_shortfall")


def assess_adequacy(defect):
    """Read only the diagnosis and its observations. Never rescore the signals."""
    supporting, contrary, uncertainty = [], [], []
    assessment = dict(version=5, provisional=True, target=None,
                      supporting=supporting, contrary=contrary, uncertainty=uncertainty)
    diagnosis = defect["diagnosis"]
    if diagnosis is None or defect["status"] == "unavailable":
        uncertainty.extend(defect["uncertainty"])
        return assessment

    uncertainty.extend(diagnosis["limits"])
    evidence = defect["evidence"]
    findings = diagnosis["findings"]
    if diagnosis["coverage_gap"]:
        gap = next(item for item in evidence if item["source"] == "coverage_gap")
        contrary.append(dict(comparison="sentence_alignment_contact_score - sentence_alignment_coverage_score",
                             value=gap["magnitude"],
                             observation=findings["coverage_gap"]["observation"]))
    if diagnosis["weak_contact"]:
        joint = next(item for item in evidence if item["source"] == "joint_contact_shortfall")
        contrary.append(dict(comparison="cosine_user_reply", value=joint["context"]["whole_text"],
                             strongest_sentence_match=joint["context"]["peak_unit"],
                             observation=findings["joint_contact_shortfall"]["observation"]))

    contrasts = diagnosis["contrasts"]
    favorable_lags = set()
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
            if value < 0:
                favorable_lags.add(lag)
            group = supporting if value < 0 else contrary
            group.append(dict(comparison=key, value=value, observation=(
                f"The current {subject} is {relation} the current {current} "
                f"than the {other} from {interval}.")))

    for key, finding in findings.items():
        if finding["interactions"] and key not in ("coverage_gap", "joint_contact_shortfall"):
            contrary.append(dict(comparison=key, value=defect["magnitudes"][key],
                                 observation=finding["observation"]))

    # A local loss can occur on the right topic.
    # For a historical target preserve competing interpretations across lags.
    if uncertainty:
        return assessment
    candidates = [(key, item["target"]) for key, item in findings.items() if item["target"]]

    def priority(candidate):
        key, target = candidate
        return _PRIORITY.index(target["source"]), -defect["magnitudes"][key], target.get("lag", 0)

    target = min(candidates, key=priority)[1] if candidates else None
    if target and target["source"] in ("coverage_gap", "ending_margin"):
        assessment["target"] = target
    elif diagnosis["history_limits"]:
        uncertainty.extend(diagnosis["history_limits"])
    elif target and target["source"] in ("excess_persistence", "recurrence_with_prompt_return"):
        # Beating an unrelated reference says nothing about repeating this answer.
        if target["lag"] in favorable_lags:
            uncertainty.append("Current contact improved over a comparison at the same interval.")
        else:
            assessment["target"] = target
    elif supporting and contrary:
        uncertainty.append("The available historical comparisons or partial coverage evidence conflict.")
    elif supporting and diagnosis["low_contact"]:
        uncertainty.append("Relative improvement still leaves weak request and draft similarity.")
    elif target:
        assessment["target"] = target
    elif not diagnosis["current_preferred"]:
        uncertainty.append("No complete local finding or clear historical comparison establishes a direction.")
    return assessment
