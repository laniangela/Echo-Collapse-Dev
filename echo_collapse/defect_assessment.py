"""Measure defect evidence and apply provisional diagnostic thresholds."""

from .metrics import sampled_indices


# Provisional engineering thresholds. These are not calibrated probabilities.
MARGIN = .05
MIN_CONTACT = .30
WEAK_CONTACT = .20
COVERAGE_GAP = .20
NEAR_COPY = .98


def _diagnose(inputs, comparisons, evidence, truncated):
    """Keep threshold crossings separate from the continuous measurements."""
    contact = inputs["cosine_user_reply"]
    limits, contrasts = [], {}
    if contact >= NEAR_COPY:
        limits.append("The draft may simply restate the request.")
    for lag in (1, 2):
        if inputs.get(f"draft_final_reply_prev{lag}_similarity", 0) >= NEAR_COPY:
            interval = "one turn ago" if lag == 1 else "two turns ago"
            limits.append(f"The draft repeats a delivered reply from {interval}. Repetition may be requested.")
        for operand in (f"original_reply_continuity_with_prompt_prev{lag}",
                        f"prompt_final_reply_prev{lag}_similarity"):
            key = f"{operand} - cosine_user_reply"
            value = comparisons[key]
            if value is not None and abs(value) > MARGIN:
                contrasts[key] = value

    gap = next((item for item in evidence if item["source"] == "coverage_gap"), None)
    joint = next((item for item in evidence if item["source"] == "joint_contact_shortfall"), None)
    return dict(
        contrasts=contrasts, limits=limits, low_contact=contact < MIN_CONTACT,
        weak_contact=bool(joint and contact < WEAK_CONTACT and joint["context"]["peak_unit"] < WEAK_CONTACT),
        coverage_gap=bool(gap and gap["magnitude"] >= COVERAGE_GAP),
        complete_matches=bool(gap and gap.get("unit_matches") and not truncated),
    )


def _outside_margin(first, second):
    """Signed distance outside two references. Positive means below both."""
    return max(0, min(first, second)) - max(0, min(-first, -second))


def _assess_relationships(result, inputs, comparisons, interactions):
    """Keep signed magnitudes for comparisons between drafts, including measured zeros."""
    magnitudes = result["magnitudes"]

    def record(source, margin, concern, counter=None, *, context, lag=None):
        key = source if lag is None else f"{source}_prev{lag}"
        magnitudes[key] = margin
        if margin == 0:
            return
        item = dict(source=source, magnitude=abs(margin), context=context,
                    observation=concern if margin > 0 else counter)
        if lag is not None:
            item["lag"] = lag
        result["evidence" if margin > 0 else "counterevidence"].append(item)

    opening_loss = comparisons["prompt_original_reply_opening_continuity - prompt_original_reply_middle_continuity"]
    middle_loss = comparisons["prompt_original_reply_middle_continuity - prompt_original_reply_ending_continuity"]
    if opening_loss is not None and middle_loss is not None:
        # Direct endpoints avoid a spurious direction when a rise exactly recovers a fall.
        net = inputs["prompt_original_reply_opening_continuity"] - inputs["prompt_original_reply_ending_continuity"]
        record("ending_margin", _outside_margin(net, middle_loss),
               "The ending matches the request less closely than both earlier blocks.",
               "The ending matches the request more closely than both earlier blocks.",
               context={k: interactions[k] for k in ("minimum_contact", "two_step_trend", "middle_reversal")})

    earlier_change = comparisons["prompt_prev1_final_reply_prev1_continuity - prompt_prev2_final_reply_prev2_continuity"]
    change = comparisons["cosine_user_reply - prompt_prev1_final_reply_prev1_continuity"]
    if earlier_change is not None and change is not None:
        net = inputs["prompt_prev2_final_reply_prev2_continuity"] - inputs["cosine_user_reply"]
        record("historical_margin", _outside_margin(net, -change),
               "Current contact is below both previous exchanges.",
               "Current contact exceeds both previous exchanges.",
               context={k: interactions[k] for k in ("historical_contact_trend", "recovered_contact", "maximum_contact")})

    alignment = interactions["prompt_answer_movement_alignment"]
    if alignment is not None and change is not None:
        record("opposed_contact_loss", max(0, -alignment) * max(0, -change) / 2,
               "Request and reply moved in opposing directions as their contact decreased.",
               context={k: interactions[k] for k in ("prompt_answer_movement_alignment",
                        "previous_directional_agreement", "current_directional_agreement", "directional_agreement_loss")})

    for lag in (1, 2):
        answer = inputs.get(f"draft_final_reply_prev{lag}_similarity")
        old_request = inputs.get(f"original_reply_continuity_with_prompt_prev{lag}")
        excess = comparisons[f"draft_final_reply_prev{lag}_similarity - prompt_similarity_prev{lag}"]
        advantage = comparisons[f"original_reply_continuity_with_prompt_prev{lag} - cosine_user_reply"]
        if excess is None or advantage is None:
            continue
        # Cap each difference at its positive match. A negative baseline
        # cannot turn two unrelated texts into a recurring answer.
        common = max(0, min(excess, answer, advantage, old_request))
        record("excess_persistence", common,
               "The answer recurs more than the request and favors the earlier request.",
               lag=lag, context=dict(recurrence_excess=excess, prior_advantage=advantage,
                                     shared_reference=interactions[f"shared_reference_prev{lag}"]))


def assess_defect(inputs, comparisons, interactions, counts, *, semantic, prompt_matches):
    evidence, counter, uncertainty = [], [], []
    magnitudes = {}
    result = dict(version=3, diagnosis=None, magnitudes=magnitudes, status="unavailable", evidence=evidence,
                  counterevidence=counter, uncertainty=uncertainty)
    contact = inputs.get("cosine_user_reply")
    if not semantic:
        uncertainty.append("Local hash embeddings cannot establish semantic relationships.")
        return result
    if contact is None:
        uncertainty.append("Current request and draft contact is unavailable.")
        return result

    sampled = counts["prompt"] > 0 and counts["reply"] > 0
    truncated = any(counts[k] < counts[k + "_total"] for k in ("prompt", "reply"))
    if truncated:
        uncertainty.append("Some units were not sampled.")
    peak = inputs.get("sentence_alignment_contact_score")
    if sampled and peak is not None:
        # The shortfall common to both scales stops at the stronger match.
        evidence.append(dict(
            source="joint_contact_shortfall", magnitude=1 - min(1, max(0, contact, peak)),
            observation="Shortfall shared by whole-text and best unit similarity.",
            context=dict(whole_text=contact, peak_unit=peak),
        ))

    gap = comparisons["sentence_alignment_contact_score - sentence_alignment_coverage_score"]
    if sampled and gap is not None:
        coverage = inputs["sentence_alignment_coverage_score"]
        item = dict(
            source="coverage_gap", magnitude=max(0, gap),
            observation="Mean shortfall of sampled request units from the best match.",
            context=dict(peak=peak, coverage=coverage,
                         density_weighted_coverage_gap=interactions["density_weighted_coverage_gap"],
                         weighted_coverage_gap=interactions["weighted_coverage_gap"]),
        )
        if prompt_matches is not None and len(prompt_matches) == counts["prompt"]:
            positions = sampled_indices(counts["prompt_total"])
            item["unit_matches"] = [
                dict(unit=i + 1, similarity=score) for i, score in zip(positions, prompt_matches)
            ]
            lowest, runner_up = sorted(prompt_matches)[:2]
            isolated = runner_up - lowest
            item["isolated_shortfall"] = magnitudes["isolated_shortfall"] = isolated
            item["isolated_unit"] = positions[prompt_matches.index(lowest)] + 1 if isolated else None
        evidence.append(item)
    else:
        uncertainty.append("Uneven coverage needs at least two request units and one reply unit.")

    density_gap = comparisons["sentence_alignment_contact_score - sentence_alignment_density_score"]
    if sampled and density_gap is not None:
        evidence.append(dict(source="density_gap", magnitude=max(0, density_gap),
                             observation="Mean shortfall of reply units from the best match.",
                             context=dict(coverage_weighted_density_gap=interactions["coverage_weighted_density_gap"])))

    paired = 0
    for lag in (1, 2):
        first = f"original_reply_continuity_with_prompt_prev{lag} - cosine_user_reply"
        second = f"prompt_final_reply_prev{lag}_similarity - cosine_user_reply"
        draft_gap, request_gap = comparisons[first], comparisons[second]
        if draft_gap is None or request_gap is None:
            continue
        paired += 1
        margin = _outside_margin(draft_gap, request_gap)
        magnitudes[f"paired_margin_prev{lag}"] = margin
        if margin == 0:
            reason = "tie on at least one side" if 0 in (draft_gap, request_gap) else "disagree"
            uncertainty.append(f"The two comparisons at lag {lag} {reason}.")
            continue
        # Both contrasts share current contact. Only their common margin is justified.
        favors_old = draft_gap > 0
        context = {first: draft_gap, second: request_gap}
        interval = "one turn ago" if lag == 1 else "two turns ago"
        observation = (f"Both cross-turn matches from {interval} exceed current contact."
                       if favors_old else f"Current contact exceeds both cross-turn matches from {interval}.")
        target = evidence if favors_old else counter
        target.append(dict(source="paired_margin", lag=lag, observation=observation,
                           magnitude=abs(margin), context=context))

    if paired < 2:
        uncertainty.append(f"Complete prompt and delivered-reply comparisons available for {paired} of 2 prior turns.")
    if counter and any(item["source"] == "paired_margin" for item in evidence):
        uncertainty.append("The two prior turns favor different interpretations.")

    persistence = interactions["prior_request_persistence"]
    if persistence is not None:
        evidence.append(dict(
            source="prior_request_persistence", magnitude=persistence, lag=1,
            observation="Answer recurrence weighted by request change and similarity favoring the earlier request.",
        ))

    recurrence = interactions["recurrence_with_weak_contact"]
    if recurrence is not None:
        evidence.append(dict(
            source="recurrence_with_weak_contact", magnitude=recurrence, lag=1,
            observation="Joint prompt and reply recurrence weighted by lack of positive contact.",
            context=dict(
                recurrence_with_prompt_return=interactions["recurrence_with_prompt_return"],
                prompt_return=comparisons["prompt_similarity_prev1 - prompt_final_reply_prev1_similarity"],
                prior_recurrence_gap=comparisons[
                    "final_reply_recurrence_between_prev1_prev2 - prompt_recurrence_between_prev1_prev2"
                ],
            ),
        ))
    if (recurrence or 0) > 0 or (persistence or 0) > 0:
        uncertainty.append("Repetition may be requested. Similarity cannot establish intent.")

    for item in evidence:
        if item["source"] != "paired_margin":
            magnitudes[item["source"]] = item["magnitude"]
    _assess_relationships(result, inputs, comparisons, interactions)

    result["diagnosis"] = _diagnose(inputs, comparisons, evidence, truncated)
    if magnitudes or evidence or counter:
        complete = (sampled and gap is not None and paired == 2
                    and recurrence is not None and persistence is not None)
        result["status"] = "measured" if complete and not truncated else "partial"
    else:
        uncertainty.append("No usable relationship establishes a direction or magnitude.")
    return result
