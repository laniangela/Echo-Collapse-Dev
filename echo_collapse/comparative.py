"""Compare two measurements from the same review without a model verdict."""

from math import isclose

from .defect_assessment import measurement_key


# Provisional tolerance for *changes*. Calibrate separately from the diagnosis.
CHANGE_MARGIN = .05
OPPOSITION_CHANGE = .005
_LEVELS = {
    "contact": "cosine_user_reply",
    "coverage": "sentence_alignment_coverage_score",
    "density": "sentence_alignment_density_score",
}


def _material(delta, margin=CHANGE_MARGIN):
    # Subtracting two similarities can put an exact boundary a few ulps above .05.
    return delta > margin and not isclose(delta, margin, rel_tol=0, abs_tol=1e-12)


def _matches(defect):
    gap = next((item for item in defect["evidence"] if item["source"] == "coverage_gap"), {})
    return {row["unit"]: row["similarity"] for row in gap.get("unit_matches", [])}


def compare_revision(before, after):
    """Compare like-for-like evidence against the original correction target."""
    target = before["adequacy"]["target"]
    limits, reasons = [], []
    result = dict(version=2, provisional=True, status="inconclusive", target=target,
                  reduction=None, changes={}, unit_changes=[], regressions=[],
                  introduced=[], remaining=[], limits=limits, reasons=reasons)
    old, new = before["defect_assessment"], after["defect_assessment"]
    if not target or not old["diagnosis"] or not new["diagnosis"]:
        limits.append("The original target or a semantic diagnosis is unavailable.")
        return result

    if any("findings" not in d["diagnosis"] for d in (old, new)):
        limits.append("Both diagnoses need the full set of findings.")
        return result
    for finding in old["diagnosis"]["findings"].values():
        for formula in finding["interactions"]:
            if after["interactions"].get(formula) is None:
                limits.append(f"Missing candidate interaction for {formula}.")
                return result

    name = measurement_key(target)
    prior, current = (set(d["diagnosis"]["findings"]) for d in (old, new))
    for profile in (before, after):
        counts = profile["sample_counts"]
        if any(not counts[k] or counts[k] != counts[k + "_total"] for k in ("prompt", "reply")):
            limits.append("Both drafts need complete request and reply samples.")
            return result
    if before["sample_counts"]["prompt"] != after["sample_counts"]["prompt"]:
        limits.append("The request samples differ.")
        return result
    if new["diagnosis"]["limits"]:
        limits.extend(new["diagnosis"]["limits"])
        return result

    original, revised = old["magnitudes"], new["magnitudes"]
    for key in sorted(prior | {name, "paired_margin_prev1", "paired_margin_prev2", "ending_margin"}):
        if key not in revised and (key == name or key in original):
            limits.append(f"Missing candidate measurement for {key}.")
            return result
    if name not in original:
        limits.append("Missing original target measurement.")
        return result

    changes = result["changes"]
    for label, key in _LEVELS.items():
        if key not in before["inputs"] or key not in after["inputs"]:
            limits.append(f"Cannot compare {label}.")
            return result
        changes[label] = after["inputs"][key] - before["inputs"][key]

    regressions = result["regressions"]
    regressions.extend(key for key, delta in changes.items() if _material(-delta))
    first, second = _matches(old), _matches(new)
    if before["sample_counts"]["prompt"] > 1 or name == "coverage_gap":
        if (not all(d["diagnosis"]["complete_matches"] for d in (old, new))
                or first.keys() != second.keys() or len(first) != before["sample_counts"]["prompt"]):
            limits.append("Comparable best matches are missing for some request units.")
            return result
        for unit in sorted(first):
            change = second[unit] - first[unit]
            result["unit_changes"].append(change)
            if _material(-change):
                regressions.append(f"unit_{unit}")

    # Reversing a signed margin earns no extra credit beyond eliminating it.
    reduction = max(0, original[name]) - max(0, revised[name])
    result["reduction"] = reduction
    result["introduced"] = sorted(current - prior)
    result["remaining"] = sorted(current & prior)
    tolerance = OPPOSITION_CHANGE if name == "opposed_contact_loss" else CHANGE_MARGIN
    if not _material(reduction, tolerance):
        reasons.append("The original concern did not decrease enough.")
    if name == "coverage_gap":
        # Narrowing a gap by lowering the peak is not a repair.
        weakest = min(first.values())
        weakest_gain = min(second[i] - score for i, score in first.items() if score == weakest)
        if not _material(changes["coverage"]) or not _material(weakest_gain):
            reasons.append("Coverage and the weakest request matches must both improve.")
    elif name == "ending_margin":
        endpoint = "prompt_original_reply_ending_continuity"
        changes["ending"] = after["inputs"][endpoint] - before["inputs"][endpoint]
        if not _material(changes["ending"]) or not _material(changes["density"]):
            reasons.append("Both ending contact and reply density must improve.")
    elif not _material(changes["contact"]) or new["diagnosis"]["low_contact"]:
        reasons.append("The draft needs a stronger match to the current request.")
    if regressions:
        reasons.append("The revision lost previously measured engagement.")
    if current:
        reasons.append("A diagnosed concern remains or a new one appeared.")
    result["status"] = "not_improved" if reasons else "improved"
    return result
