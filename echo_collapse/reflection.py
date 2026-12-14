# echo_collapse/reflection.py
from __future__ import annotations
from typing import Dict, Any, List
import logging
import json
import os
from datetime import datetime
from .logging_controls import sanitize_for_log

log = logging.getLogger(__name__)

def _intervention_relevant_names(thresholds: Dict[str, Any]) -> set:
    """
    Returns the union of all detector names that appear in at least one
    intervention policy trigger list. Used by combine_scores() so
    non-actionable detectors do not inflate the overall score.
    """
    policies = thresholds.get("interventions", {}).get("policies", {}) or {}
    names: set = set()
    for pcfg in policies.values():
        names.update((pcfg or {}).get("trigger", []) or [])
    return names

def combine_scores(detectors: List[Dict[str, Any]], thresholds: Dict[str, Any]) -> float:
    strat = thresholds.get("diagnostics", {}).get("combine_strategy", "max")
    # Only score detectors that are mapped to at least one intervention trigger.
    # Non-mapped detectors are diagnostic-only and must not drive the overall score.
    relevant = _intervention_relevant_names(thresholds)
    scores = [
        d.get("score", 0.0) for d in detectors
        if not relevant or d.get("name") in relevant
    ]
    if not scores:
        return 0.0
    if strat == "mean":
        return sum(scores) / len(scores)
    return max(scores)  # default and "max"

def severity(score: float, thresholds: Dict[str, Any]) -> str:
    # Legacy/debug label only. The UI runtime and calibration pipeline use
    # detector scores, interventions, and gate fields instead.
    bands = thresholds.get("diagnostics", {}).get("severity_bands", {})
    # expected: {"low":[0.0,0.33],"medium":[0.33,0.66],"high":[0.66,1.0]}
    def in_range(lo: float, hi: float, x: float) -> bool:
        # include top edge only if hi==1.0 to avoid overlap
        return (lo <= x <= hi) if hi == 1.0 else (lo <= x < hi)

    for name in ("low", "medium", "high"):
        rng = bands.get(name)
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            lo, hi = float(rng[0]), float(rng[1])
            if in_range(lo, hi, score):
                return name

    # fallback if bands missing
    if score >= 0.66:
        return "high"
    if score >= 0.33:
        return "medium"
    return "low"

def choose_intervention(
    detectors: List[Dict[str, Any]],
    thresholds: Dict[str, Any],
    recent_interventions: List[str] | None = None,
) -> str:
    """
    detectors: output from run_detectors(...) -> [{name, score, flagged}, ...]
    thresholds: loaded thresholds (includes .interventions)
    recent_interventions: last N interventions in chronological order (oldest -> newest).
    """
    cfg = thresholds.get("interventions", {}) or {}
    default_policy: str = cfg.get("default", "NONE")
    policies: Dict[str, Any] = cfg.get("policies", {}) or {}
    global_cd = int(cfg.get("global_cool_down_turns", 0))
    # Explicit precedence keeps ambiguous ties policy-shaped rather than
    # accidentally numeric or alphabetical. Policies omitted here fall back
    # to lowest precedence and still use the deterministic final name tie-break.
    precedence = {
        str(name): idx
        for idx, name in enumerate(cfg.get("precedence", []) or [])
    }

    flagged_names = {d.get("name") for d in detectors if d.get("flagged")}
    recent_interventions = recent_interventions or []

    # Global cooldown: after any non-default intervention, force NONE for N turns.
    if global_cd > 0 and recent_interventions:
        last_non_default_idx = None
        for idx in range(len(recent_interventions) - 1, -1, -1):
            val = recent_interventions[idx]
            if val not in ("", "NONE", default_policy):
                last_non_default_idx = idx
                break
        if last_non_default_idx is not None:
            turns_since_any = len(recent_interventions) - 1 - last_non_default_idx
            if turns_since_any < global_cd:
                return default_policy

    # Cooldown mask
    last_seen_index: Dict[str, int] = {}
    for idx, p in enumerate(recent_interventions):
        last_seen_index[p] = idx  # keep most recent index

    usable: Dict[str, Any] = {}
    blocked_by_cooldown: set[str] = set()
    for name, pcfg in policies.items():
        cd = int((pcfg or {}).get("cool_down_turns", 0))
        if cd <= 0 or name not in last_seen_index:
            usable[name] = pcfg
            continue
        # turns since last use = distance from end
        turns_since = len(recent_interventions) - 1 - last_seen_index[name]
        if turns_since >= cd:
            usable[name] = pcfg
        # else filtered out by cooldown
        else:
            blocked_by_cooldown.add(name)

    def _policy_is_eligible(pcfg: Dict[str, Any]) -> bool:
        veto = set((pcfg or {}).get("veto_if_flagged", []) or [])
        if veto & flagged_names:
            return False
        requires_any = set((pcfg or {}).get("requires_any", []) or [])
        if requires_any and not (requires_any & flagged_names):
            return False
        return True

    def _policy_trigger_overlap(pcfg: Dict[str, Any]) -> int:
        triggers = set((pcfg or {}).get("trigger", []) or [])
        return len(flagged_names & triggers)

    def _best_policy_name(policy_map: Dict[str, Any]) -> tuple[str | None, int, int, int]:
        best_name: str | None = None
        best_overlap = -1
        best_priority = -1
        best_precedence = float("inf")
        for name, pcfg in policy_map.items():
            if not _policy_is_eligible(pcfg or {}):
                continue
            triggers = set((pcfg or {}).get("trigger", []) or [])
            inter = len(flagged_names & triggers)
            priority = int((pcfg or {}).get("priority", 0))
            precedence_rank = int(precedence.get(name, 10_000))
            if (
                inter > best_overlap
                or (inter == best_overlap and priority > best_priority)
                or (
                    inter == best_overlap
                    and priority == best_priority
                    and precedence_rank < best_precedence
                )
                or (
                    inter == best_overlap
                    and priority == best_priority
                    and precedence_rank == best_precedence
                    and (best_name is None or name < best_name)
                )
            ):
                best_name = name
                best_overlap = inter
                best_priority = priority
                best_precedence = precedence_rank
        return best_name, best_overlap, best_priority, best_precedence

    # If the best-matching policy is on cooldown, do not "backfill" with a
    # different policy this turn; return default and wait for cooldown expiry.
    raw_best_name, raw_best_overlap, _, _ = _best_policy_name(policies)
    if (
        raw_best_name
        and raw_best_overlap > 0
        and raw_best_name in blocked_by_cooldown
    ):
        return default_policy

    suppressed_policies: set[str] = set()
    for name, pcfg in usable.items():
        if not _policy_is_eligible(pcfg or {}):
            continue
        if _policy_trigger_overlap(pcfg or {}) <= 0:
            continue
        suppresses = set((pcfg or {}).get("suppresses", []) or [])
        suppressed_policies.update(suppresses)

    filtered_usable = {
        name: pcfg
        for name, pcfg in usable.items()
        if name not in suppressed_policies
    }
    if not filtered_usable:
        filtered_usable = usable

    # Score remaining by trigger overlap (respecting veto_if_flagged).
    # Tie-break: higher `priority` value wins. Prevents YAML-order bias.
    best_name, best_overlap, _, _ = _best_policy_name(filtered_usable)

    return best_name if (best_name is not None and best_overlap > 0) else default_policy


# -----------------------------------------------------------------
# New: reflection logging hook for raw + final replies
# -----------------------------------------------------------------
def log_turn(original_reply: str, final_reply: str, user_input: str | None = None) -> None:
    """
    Appends both the raw (pre-intervention) and final (post-intervention)
    replies to logs/last_turn.json. Creates folder if needed.
    """
    try:
        os.makedirs("logs", exist_ok=True)
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "user_input": user_input,
            "original_reply": original_reply,
            "final_reply": final_reply,
        }
        entry = sanitize_for_log(entry)
        with open("logs/last_turn.json", "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log.warning(f"Could not write turn log: {e}")
