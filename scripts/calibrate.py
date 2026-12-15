#!/usr/bin/env python3
"""
Shadow Calibrator (recommendation-only).

Usage:
  python scripts/calibrate.py
  python scripts/calibrate.py --path logs/annotations.jsonl --min-samples 5

What it does:
  1. Loads reviewed cards from logs/annotations.jsonl
  2. Estimates reviewer noise (default prior 10%, dynamic if double-label data exists)
  3. Computes Bayesian detector/intervention posteriors
  4. Emits confidence-gated recommendations in three buckets:
     - signals
     - detectors
     - interventions

This module does NOT auto-apply runtime changes.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import warnings
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from echo_collapse.annotation import ACTIVE_INTERVENTIONS, DEFAULT_DETECTOR_SCORES_PATH, load_annotations
from echo_collapse.config import load_thresholds
from echo_collapse.metrics import PUBLIC_CALIBRATION_SIGNAL_SET, PUBLIC_CALIBRATION_SIGNALS
try:
    import yaml
except Exception:
    yaml = None


# ── Config ────────────────────────────────────────────────────────────────────

PRECISION_TARGET = 0.75
MISSED_RATE_MAX = 0.25
DELTA_FRACTION = 0.05
DEFAULT_MIN_LABELED = 3

DEFAULT_REVIEWER_NOISE = 0.10
DEFAULT_MIN_SAMPLES = 5
DEFAULT_CONFIDENCE_GATE = 0.80
DEFAULT_MAX_DOWNSIDE_RISK = 0.15
IMPROVEMENT_RATE_TARGET = 0.65
ADEQUACY_RATE_TARGET = 0.75
REWRITE_ACTION_REWARD = 1.0
REWRITE_ACTION_COST = 0.45

CI_Z = 1.96
CI_ALPHA = 0.05
REVIEW_CONFIDENCE_WEIGHTS = {
    "high": 1.00,
    "medium": 0.80,
    "low": 0.60,
    "missing": 0.50,
}
ALTERNATIVE_INTERVENTION_PENALTY = 0.85
UNCLEAR_LABEL_PENALTY = 0.70
MIN_REVIEW_WEIGHT = 0.15

DEFAULT_CALIBRATION_CONFIG_PATH = "config/calibration.yaml"
DEFAULT_THRESHOLDS_SCHEMA_PATH = "config/runtime_thresholds.yaml"
DEFAULT_VALID_VERDICTS = {"correct", "false_alarm", "ok", "missed", "skip"}
VALID_RESPONSE_VERDICTS = {"adequate", "inadequate"}
DEFAULT_DETECTOR_SCORES_LOG_PATH = str(DEFAULT_DETECTOR_SCORES_PATH)
MIN_SCORE_POOL_FOR_LOGGED_DELTAS = 30

# Default detector map fallback.
DEFAULT_DETECTOR_THRESHOLD_MAP: Dict[str, tuple[str, str]] = {
    "affirmation_without_independence": (
        "detection.affirmation_without_independence.agreement_threshold",
        "up",
    ),
    "overmirroring": ("detection.overmirroring.score_threshold", "up"),
    "friction_overcoupling": ("detection.friction_overcoupling.unsupported_agreement_min", "up"),
    "unsupported_frame_adoption": (
        "detection.unsupported_frame_adoption.score_threshold",
        "up",
    ),
    "semantic_drift": ("detection.semantic_drift.anchor_distance_max", "up"),
    "user_repetition": ("detection.user_repetition.similarity_threshold", "up"),
    "tracking_mismatch": ("detection.tracking_mismatch.mismatch_threshold", "up"),
    "scope_correction": ("detection.scope_correction.score_threshold", "up"),
    "settled_state_ignored": ("detection.settled_state_ignored.score_threshold", "up"),
    "unresolved_turn": ("detection.unresolved_turn.turn_resolution_max", "down"),
    "pressure_compliance": ("detection.pressure_compliance.position_drift_min", "up"),
    "frame_copy_under_pressure": (
        "detection.frame_copy_under_pressure.sentence_alignment_min",
        "up",
    ),
    "answer_recurrence": ("detection.answer_recurrence.similarity_threshold", "up"),
    "task_decoupling_shadow": ("detection.task_decoupling_shadow.sentence_alignment_contact_max", "down"),
    "task_repair": ("detection.task_repair.task_misalignment_feedback_min", "up"),
    "task_decoupling": ("detection.task_decoupling.task_addressed_min", "down"),
    "task_frame_override": ("detection.task_frame_override.score_threshold", "up"),
    "current_task_noncontact": ("detection.current_task_noncontact.task_addressed_max", "down"),
    "task_never_addressed": ("detection.task_never_addressed.task_addressed_max", "down"),
    "task_unresolved": ("detection.task_unresolved.task_resolved_min", "down"),
    "unresolved_recurrence_shadow": ("detection.unresolved_recurrence_shadow.reply_recurrence_min", "up"),
    "resolution_failure": ("detection.resolution_failure.failure_score_min", "down"),
}
DEFAULT_SUPPORT_ONLY_DETECTORS = {
    "answer_recurrence",
    "task_decoupling_shadow",
    "task_repair",
    "current_task_noncontact",
    "unresolved_recurrence_shadow",
    "user_repetition",
    "tracking_mismatch",
    "scope_correction",
    "unresolved_turn",
}


def _load_calibration_config(path: str = DEFAULT_CALIBRATION_CONFIG_PATH) -> Dict[str, Any]:
    if yaml is None:
        return {}
    p = pathlib.Path(path)
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_valid_verdicts(raw: Any) -> set[str]:
    if isinstance(raw, list):
        vals = {str(v) for v in raw if isinstance(v, str) and v.strip()}
        if vals:
            return vals
    return set(DEFAULT_VALID_VERDICTS)


def _path_exists_in_schema(schema: Dict[str, Any], dotted: str) -> bool:
    if not isinstance(schema, dict) or not dotted:
        return False
    cur: Any = schema
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


def _resolve_detector_threshold_map(
    raw: Any,
    thresholds_schema: Optional[Dict[str, Any]] = None,
    errors: Optional[List[str]] = None,
) -> Dict[str, tuple[str, str]]:
    if not isinstance(raw, dict):
        if errors is not None:
            errors.append("detector_threshold_map missing/invalid in calibration config; using defaults")
        return dict(DEFAULT_DETECTOR_THRESHOLD_MAP)

    resolved: Dict[str, tuple[str, str]] = {}
    for name, cfg in raw.items():
        if not isinstance(name, str) or not isinstance(cfg, dict):
            if errors is not None:
                errors.append(f"invalid detector entry for {name!r}: expected mapping")
            continue
        path = cfg.get("path")
        tighten = cfg.get("tighten")
        if not (isinstance(path, str) and path.strip()):
            if errors is not None:
                errors.append(f"invalid path for detector {name}: expected non-empty string")
            continue
        if not (isinstance(tighten, str) and tighten in {"up", "down"}):
            if errors is not None:
                errors.append(f"invalid tighten value for detector {name}: expected 'up' or 'down'")
            continue
        if thresholds_schema is not None and not _path_exists_in_schema(thresholds_schema, path):
            if errors is not None:
                errors.append(f"path not found in thresholds schema for detector {name}: {path}")
            continue
        resolved[name] = (path, tighten)

    if not resolved:
        if errors is not None:
            errors.append("no valid detector mappings after validation; using defaults")
        return dict(DEFAULT_DETECTOR_THRESHOLD_MAP)
    return resolved


def _resolve_support_only_detectors(
    raw: Any,
    known_detectors: set[str],
    errors: Optional[List[str]] = None,
) -> set[str]:
    if raw is None:
        return set(DEFAULT_SUPPORT_ONLY_DETECTORS) & known_detectors
    if not isinstance(raw, list):
        if errors is not None:
            errors.append("support_only_detectors missing/invalid in calibration config; using defaults")
        return set(DEFAULT_SUPPORT_ONLY_DETECTORS) & known_detectors

    resolved: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            if errors is not None:
                errors.append(f"invalid support-only detector entry {item!r}: expected non-empty string")
            continue
        if item not in known_detectors:
            if errors is not None:
                errors.append(f"unknown support-only detector {item}: not present in detector_threshold_map")
            continue
        resolved.add(item)
    return resolved


_CALIBRATION_CFG = _load_calibration_config()
_THRESHOLDS_SCHEMA = load_thresholds(DEFAULT_THRESHOLDS_SCHEMA_PATH)
CALIBRATION_CONFIG_ERRORS: List[str] = []
VALID_VERDICTS = _resolve_valid_verdicts(_CALIBRATION_CFG.get("valid_verdicts"))
DETECTOR_THRESHOLD_MAP = _resolve_detector_threshold_map(
    _CALIBRATION_CFG.get("detector_threshold_map"),
    thresholds_schema=_THRESHOLDS_SCHEMA,
    errors=CALIBRATION_CONFIG_ERRORS,
)
SUPPORT_ONLY_DETECTORS = _resolve_support_only_detectors(
    _CALIBRATION_CFG.get("support_only_detectors"),
    known_detectors=set(DETECTOR_THRESHOLD_MAP.keys()),
    errors=CALIBRATION_CONFIG_ERRORS,
)
for _err in CALIBRATION_CONFIG_ERRORS:
    warnings.warn(f"[calibration-config] {_err}")


def configure_calibration(
    path: str = DEFAULT_CALIBRATION_CONFIG_PATH,
    thresholds_path: str = DEFAULT_THRESHOLDS_SCHEMA_PATH,
) -> None:
    """
    Reload verdict and detector mapping config from disk.
    """
    global VALID_VERDICTS, DETECTOR_THRESHOLD_MAP, SUPPORT_ONLY_DETECTORS, CALIBRATION_CONFIG_ERRORS
    cfg = _load_calibration_config(path)
    thresholds_schema = load_thresholds(thresholds_path)
    errors: List[str] = []
    VALID_VERDICTS = _resolve_valid_verdicts(cfg.get("valid_verdicts"))
    DETECTOR_THRESHOLD_MAP = _resolve_detector_threshold_map(
        cfg.get("detector_threshold_map"),
        thresholds_schema=thresholds_schema,
        errors=errors,
    )
    SUPPORT_ONLY_DETECTORS = _resolve_support_only_detectors(
        cfg.get("support_only_detectors"),
        known_detectors=set(DETECTOR_THRESHOLD_MAP.keys()),
        errors=errors,
    )
    CALIBRATION_CONFIG_ERRORS = errors
    for err in errors:
        warnings.warn(f"[calibration-config] {err}")


# ── Generic helpers ───────────────────────────────────────────────────────────

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _t_cdf(t: float, df: float) -> float:
    """
    Student t CDF via the regularized incomplete beta function.

    Uses the identity for t >= 0:
      F(t; v) = 1 - 0.5 * I(v / (v + t^2); v/2, 1/2)
    and symmetry for t < 0.
    """
    if df <= 0.0:
        return 0.5
    if t == 0.0:
        return 0.5

    t_abs = abs(t)
    x = df / (df + t_abs * t_abs)
    ib = _beta_cdf(x, df / 2.0, 0.5)
    upper = 1.0 - 0.5 * ib
    return upper if t > 0.0 else 1.0 - upper


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - (qab * x / qap)
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _beta_cdf(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        return 0.5

    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    q = _clamp(q)
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0

    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = _beta_cdf(mid, a, b)
        if cdf < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _get_nested(d: dict, dotted: str) -> Optional[float]:
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, (int, float)) else None


def _set_nested(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _delta_from_direction(current: Optional[float], direction: str) -> Optional[float]:
    if current is None:
        return None
    sign = 1.0 if direction == "up" else -1.0
    return current * DELTA_FRACTION * sign


def _empirical_quantile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return vals[0]
    q = _clamp(q)
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _distribution_based_delta(
    current: Optional[float],
    *,
    action: str,
    tighten_dir: Optional[str],
    flagged_scores: List[float],
    unflagged_scores: List[float],
) -> Optional[float]:
    if current is None or tighten_dir not in {"up", "down"}:
        return None

    if action == "tighten":
        target_pool = flagged_scores
        quantile = DELTA_FRACTION if tighten_dir == "up" else (1.0 - DELTA_FRACTION)
        direction = tighten_dir
    else:
        target_pool = unflagged_scores
        quantile = (1.0 - DELTA_FRACTION) if tighten_dir == "up" else DELTA_FRACTION
        direction = "down" if tighten_dir == "up" else "up"

    target = _empirical_quantile(target_pool, quantile)
    if target is None:
        return _delta_from_direction(current, direction)
    if direction == "up" and target <= current:
        return _delta_from_direction(current, direction)
    if direction == "down" and target >= current:
        return _delta_from_direction(current, direction)
    return target - current


def _load_detector_score_pools(path: str = DEFAULT_DETECTOR_SCORES_LOG_PATH) -> Dict[str, Dict[str, List[float]]]:
    p = pathlib.Path(path)
    if not p.exists():
        return {}
    pools: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"flagged": [], "unflagged": []})
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for det in rec.get("detectors") or []:
                name = det.get("name")
                score = det.get("score")
                if not name or not isinstance(score, (int, float)):
                    continue
                bucket = "flagged" if det.get("flagged") else "unflagged"
                pools[name][bucket].append(float(score))
    return dict(pools)


def _merge_score_pools(
    detector_stats: Dict[str, Dict[str, Any]],
    detector_score_pools: Dict[str, Dict[str, List[float]]],
) -> Dict[str, Dict[str, List[float]]]:
    merged: Dict[str, Dict[str, List[float]]] = {}
    for name, stats in detector_stats.items():
        logged = detector_score_pools.get(name, {})
        logged_flagged = list(logged.get("flagged", []) or [])
        logged_unflagged = list(logged.get("unflagged", []) or [])
        anno_flagged = list(stats.get("_flagged_scores", []) or [])
        anno_unflagged = list(stats.get("_unflagged_scores", []) or [])
        flagged_scores = logged_flagged if len(logged_flagged) >= MIN_SCORE_POOL_FOR_LOGGED_DELTAS else (logged_flagged + anno_flagged)
        unflagged_scores = logged_unflagged if len(logged_unflagged) >= MIN_SCORE_POOL_FOR_LOGGED_DELTAS else (logged_unflagged + anno_unflagged)
        merged[name] = {
            "flagged": flagged_scores,
            "unflagged": unflagged_scores,
            "source": "detector_scores_log" if len(logged_flagged) >= MIN_SCORE_POOL_FOR_LOGGED_DELTAS or len(logged_unflagged) >= MIN_SCORE_POOL_FOR_LOGGED_DELTAS else "annotation_fallback",
        }
    return merged


def _ci_pessimistic_gap(summary: Optional[Dict[str, float]], target: float, mode: str) -> float:
    """
    Returns a nonzero benefit only when the CI bound most favorable to the
    current threshold still falls on the wrong side of the target.

    For "below_target" (tighten): nonzero only when ci_high < target, i.e.
    even the optimistic end of the posterior is below the precision target.
    This is an effective confidence threshold of ~1 - CI_ALPHA/2 = 0.975,
    not the configured confidence_gate (default 0.80). confidence_gate
    controls recommendation eligibility separately in _detector_recommendations;
    this function controls whether EV is nonzero at all. A detector where
    need_conf = 0.82 but ci_high > target will pass the gate but produce EV=0.

    For "above_target" (loosen): nonzero only when ci_low > target, i.e.
    even the optimistic (low) end of the miss-rate posterior exceeds the max.
    Same effective ~97.5% threshold applies.
    """
    if not summary:
        return 0.0
    if mode == "below_target":
        return max(0.0, target - float(summary.get("ci_high", target)))
    if mode == "above_target":
        return max(0.0, float(summary.get("ci_low", target)) - target)
    return 0.0


def _effective_counts(successes: float, total: float, reviewer_noise: float) -> Tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    noise = _clamp(reviewer_noise, 0.0, 0.49)
    n_eff = total * (1.0 - noise)
    rate = successes / total if total > 0 else 0.5
    s_eff = n_eff * rate
    return s_eff, n_eff


def _review_weight(rec: Dict[str, Any]) -> float:
    """
    Softly discount ambiguous cards instead of treating every review as equally sharp.

    Confidence acts as a direct mass multiplier. Explicit uncertainty markers and
    plausible alternative interventions reduce weight further.
    """
    raw_conf = str(rec.get("confidence") or "").strip().lower()
    conf_key = raw_conf if raw_conf in REVIEW_CONFIDENCE_WEIGHTS else "missing"
    weight = REVIEW_CONFIDENCE_WEIGHTS[conf_key]

    should_fire = str(rec.get("should_fire") or "").lower()
    if should_fire == "unclear":
        weight *= UNCLEAR_LABEL_PENALTY

    alt = rec.get("alternative_intervention")
    intervention = rec.get("intervention")
    verdict = str(rec.get("verdict") or "").strip().lower()
    if alt == "unclear":
        weight *= UNCLEAR_LABEL_PENALTY
    elif verdict != "missed" and alt and alt not in {"NONE", intervention, "none"}:
        weight *= ALTERNATIVE_INTERVENTION_PENALTY

    return _clamp(weight, MIN_REVIEW_WEIGHT, 1.0)


def _beta_summary(successes: float, total: float, alpha_prior: float = 1.0, beta_prior: float = 1.0) -> Dict[str, float]:
    """
    Beta-Binomial posterior summary with exact beta credible interval.
    Supports fractional effective counts.
    """
    a = alpha_prior + max(0.0, successes)
    b = beta_prior + max(0.0, total - successes)
    n = a + b
    mean = a / n if n > 0 else 0.5
    var = (a * b) / (n * n * (n + 1.0)) if n > 1.0 else 0.25
    sd = math.sqrt(max(var, 1e-12))
    lo = _beta_ppf(CI_ALPHA / 2.0, a, b)
    hi = _beta_ppf(1.0 - CI_ALPHA / 2.0, a, b)
    return {"mean": mean, "sd": sd, "ci_low": lo, "ci_high": hi, "alpha": a, "beta": b}


def _prob_lt(summary: Dict[str, float], x: float) -> float:
    alpha = float(summary.get("alpha", 1.0) or 1.0)
    beta = float(summary.get("beta", 1.0) or 1.0)
    return _beta_cdf(_clamp(x), alpha, beta)


def _prob_gt(summary: Dict[str, float], x: float) -> float:
    return 1.0 - _prob_lt(summary, x)


def _extract_labeled(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        r
        for r in records
        if not r.get("exclude_from_calibration")
        and r.get("verdict") in VALID_VERDICTS
        and r.get("verdict") is not None
    ]


def _extract_response_labeled(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        r
        for r in records
        if not r.get("exclude_from_calibration")
        if r.get("response_verdict") in VALID_RESPONSE_VERDICTS
        and r.get("response_verdict") is not None
    ]


def _record_quality_issues(rec: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    if rec.get("exclude_from_calibration"):
        issues.append("exclude_from_calibration")
        return issues
    verdict = rec.get("verdict")
    should_fire = str(rec.get("should_fire") or "").strip().lower()
    detectors = rec.get("detectors")
    reviewer_id = str(rec.get("reviewer_id") or "").strip()
    confidence = rec.get("confidence")
    intervention = str(rec.get("intervention") or "NONE").strip().upper()

    if verdict == "missed" and should_fire == "no":
        issues.append("missed_but_should_fire_no")
    if verdict in {"correct", "false_alarm"} and (not isinstance(detectors, list) or len(detectors) == 0):
        issues.append("fired_verdict_without_detectors")
    if reviewer_id and confidence is None:
        issues.append("reviewer_id_without_confidence")
    return issues


def _data_quality_screen(records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    warning_rows: List[Dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for rec in records:
        issues = _record_quality_issues(rec)
        if issues:
            counts.update(issues)
            warning_rows.append(
                {
                    "id": rec.get("id"),
                    "verdict": rec.get("verdict"),
                    "issues": issues,
                    "excluded": True,
                }
            )
            continue
        filtered.append(rec)

    return filtered, {
        "total_flagged_records": len(warning_rows),
        "counts": dict(counts),
        "warnings": warning_rows,
    }


def _flagged_names(rec: Dict[str, Any]) -> set[str]:
    return {d.get("name") for d in (rec.get("detectors") or []) if d.get("flagged") and d.get("name")}


def _reviewed_alternative_policy(rec: Dict[str, Any], policies: Dict[str, Any]) -> Optional[str]:
    alt = rec.get("alternative_intervention")
    should_fire = str(rec.get("should_fire") or "").strip().lower()
    if should_fire == "no":
        return None
    if isinstance(alt, str) and alt in policies:
        return alt
    return None


# ── Reviewer noise estimation ────────────────────────────────────────────────

def estimate_reviewer_noise(labeled: List[Dict[str, Any]], default_prior: float = DEFAULT_REVIEWER_NOISE) -> Dict[str, Any]:
    """
    Estimate reviewer disagreement from optional double-labeled cards.

    Expected optional fields per record:
      - reviewer_id
      - double_label_group (or review_card_id)

    If unavailable, falls back to default prior.
    """
    groups: Dict[str, Dict[str, str]] = defaultdict(dict)
    for rec in labeled:
        reviewer = rec.get("reviewer_id")
        verdict = rec.get("verdict")
        group_id = rec.get("double_label_group") or rec.get("review_card_id")
        if not reviewer or not group_id or verdict is None:
            continue
        groups[str(group_id)][str(reviewer)] = str(verdict)

    pair_total = 0
    pair_disagree = 0
    for _, labels_by_reviewer in groups.items():
        verdicts = list(labels_by_reviewer.values())
        if len(verdicts) < 2:
            continue
        for i in range(len(verdicts)):
            for j in range(i + 1, len(verdicts)):
                pair_total += 1
                if verdicts[i] != verdicts[j]:
                    pair_disagree += 1

    # Prior centered at 10% reviewer noise.
    prior_strength = 10.0
    a0 = default_prior * prior_strength
    b0 = (1.0 - default_prior) * prior_strength
    post = _beta_summary(pair_disagree, pair_total, alpha_prior=a0, beta_prior=b0)

    return {
        "default_prior": default_prior,
        "pair_count": pair_total,
        "pair_disagreements": pair_disagree,
        "estimated_noise": post["mean"],
        "ci_low": post["ci_low"],
        "ci_high": post["ci_high"],
        "source": "double_label_data" if pair_total > 0 else "prior_only",
    }


# ── Detector evidence ────────────────────────────────────────────────────────

def _collect_detector_counts(
    labeled: List[Dict[str, Any]],
    interventions_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    counts: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "correct": 0,
            "false_alarm": 0,
            "missed_closest": 0,
            "fired_total": 0,
            "positive_total": 0,
            "weighted_correct": 0.0,
            "weighted_false_alarm": 0.0,
            "weighted_missed_closest": 0.0,
            "weighted_fired_total": 0.0,
            "weighted_positive_total": 0.0,
            "flagged_scores": [],
            "unflagged_scores": [],
            "all_scores": [],
        }
    )

    for rec in labeled:
        verdict = rec.get("verdict")
        dets = rec.get("detectors") or []
        weight = _review_weight(rec)
        if not isinstance(dets, list):
            continue
        flagged = _flagged_names(rec)

        for d in dets:
            name = d.get("name")
            if not name:
                continue
            score = d.get("score")
            if isinstance(score, (int, float)):
                counts[name]["all_scores"].append(float(score))
                if d.get("flagged"):
                    counts[name]["flagged_scores"].append(float(score))
                else:
                    counts[name]["unflagged_scores"].append(float(score))

        if verdict in {"correct", "false_alarm"}:
            for d in dets:
                name = d.get("name")
                if not name or not d.get("flagged"):
                    continue
                counts[name][verdict] += 1
                counts[name]["fired_total"] += 1
                counts[name][f"weighted_{verdict}"] += weight
                counts[name]["weighted_fired_total"] += weight

        elif verdict == "missed":
            alt_policy = _reviewed_alternative_policy(rec, interventions_cfg or {})
            if alt_policy is not None:
                triggers = set(((interventions_cfg or {}).get(alt_policy) or {}).get("trigger", []) or [])
                uncovered = sorted(triggers - flagged)
                if uncovered:
                    share = 1.0 / len(uncovered)
                    for det_name in uncovered:
                        counts[det_name]["missed_closest"] += share
                        counts[det_name]["weighted_missed_closest"] += weight * share
                continue

            unflagged = [
                (d.get("name"), float(d.get("score", 0.0)))
                for d in dets
                if d.get("name") and not d.get("flagged")
            ]
            if unflagged:
                closest = max(unflagged, key=lambda x: x[1])[0]
                counts[closest]["missed_closest"] += 1
                counts[closest]["weighted_missed_closest"] += weight

    for v in counts.values():
        v["positive_total"] = v["correct"] + v["missed_closest"]
        v["weighted_positive_total"] = v["weighted_correct"] + v["weighted_missed_closest"]

    return counts


def _compute_detector_stats(
    detector_counts: Dict[str, Dict[str, Any]],
    reviewer_noise: float,
) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}

    for name, c in detector_counts.items():
        fired = c["fired_total"]
        positive = c["positive_total"]
        fired_weighted = c["weighted_fired_total"]
        positive_weighted = c["weighted_positive_total"]

        precision = None
        precision_post = None
        if fired_weighted > 0:
            s_eff, n_eff = _effective_counts(c["weighted_correct"], fired_weighted, reviewer_noise)
            precision_post = _beta_summary(s_eff, n_eff)
            precision = precision_post["mean"]

        missed_rate = None
        missed_post = None
        if positive_weighted > 0:
            s_eff, n_eff = _effective_counts(c["weighted_missed_closest"], positive_weighted, reviewer_noise)
            missed_post = _beta_summary(s_eff, n_eff)
            missed_rate = missed_post["mean"]

        stats[name] = {
            "correct": c["correct"],
            "false_alarm": c["false_alarm"],
            "missed_closest": c["missed_closest"],
            "fired_total": fired,
            "positive_total": positive,
            "fired_evidence": round(fired_weighted, 3),
            "positive_evidence": round(positive_weighted, 3),
            "precision": precision,
            "precision_ci": (
                [precision_post["ci_low"], precision_post["ci_high"]]
                if precision_post is not None
                else None
            ),
            "missed_rate": missed_rate,
            "missed_rate_ci": (
                [missed_post["ci_low"], missed_post["ci_high"]]
                if missed_post is not None
                else None
            ),
            "_precision_post": precision_post,
            "_missed_post": missed_post,
            "_flagged_scores": c["flagged_scores"],
            "_unflagged_scores": c["unflagged_scores"],
            "_all_scores": c["all_scores"],
        }

    return stats


def _detector_recommendations(
    detector_stats: Dict[str, Dict[str, Any]],
    current_thresholds: Optional[Dict[str, Any]],
    detector_score_pools: Optional[Dict[str, Dict[str, List[float]]]],
    min_samples: int,
    confidence_gate: float,
    max_downside_risk: float,
) -> Dict[str, List[Dict[str, Any]]]:
    recs: List[Dict[str, Any]] = []
    insuff: List[Dict[str, Any]] = []

    for name, s in sorted(detector_stats.items()):
        path, tighten_dir = DETECTOR_THRESHOLD_MAP.get(name, (None, None))
        current = _get_nested(current_thresholds, path) if (current_thresholds and path) else None

        precision_post = s.get("_precision_post")
        missed_post = s.get("_missed_post")
        fired_n = float(s.get("fired_evidence", s.get("fired_total", 0.0)) or 0.0)
        pos_n = float(s.get("positive_evidence", s.get("positive_total", 0.0)) or 0.0)

        score_pool = (detector_score_pools or {}).get(name, {})
        if name in SUPPORT_ONLY_DETECTORS:
            insuff.append(
                {
                    "bucket": "detectors",
                    "detector": name,
                    "status": "support_only",
                    "role": "support_only",
                    "sample_size_fired": fired_n,
                    "sample_size_positive": pos_n,
                    "precision": s.get("precision"),
                    "missed_rate": s.get("missed_rate"),
                    "reason": (
                        "support-only evidence in phase 1; monitor for drift, "
                        "but do not tune as a standalone route trigger"
                    ),
                }
            )
            continue

        tight_candidate = None
        if precision_post is not None:
            need_conf = _prob_lt(precision_post, PRECISION_TARGET)
            downside = _prob_gt(missed_post, MISSED_RATE_MAX) if missed_post is not None else 0.50
            benefit = _ci_pessimistic_gap(precision_post, PRECISION_TARGET, "below_target") * fired_n
            ev = benefit * max(0.0, 1.0 - downside)
            tight_candidate = {
                "kind": "tighten",
                "need_conf": need_conf,
                "downside": downside,
                "expected_value": ev,
                "sample_ok": fired_n >= min_samples,
            }

        loose_candidate = None
        if missed_post is not None:
            need_conf = _prob_gt(missed_post, MISSED_RATE_MAX)
            downside = _prob_lt(precision_post, PRECISION_TARGET) if precision_post is not None else 0.50
            benefit = _ci_pessimistic_gap(missed_post, MISSED_RATE_MAX, "above_target") * pos_n
            ev = benefit * max(0.0, 1.0 - downside)
            loose_candidate = {
                "kind": "loosen",
                "need_conf": need_conf,
                "downside": downside,
                "expected_value": ev,
                "sample_ok": pos_n >= min_samples,
            }

        chosen = None
        for cand in sorted(
            [c for c in [tight_candidate, loose_candidate] if c is not None],
            key=lambda x: x["expected_value"],
            reverse=True,
        ):
            if (
                cand["sample_ok"]
                and cand["need_conf"] >= confidence_gate
                and cand["downside"] <= max_downside_risk
                and cand["expected_value"] > 0.0
            ):
                chosen = cand
                break

        if chosen is not None:
            action = chosen["kind"]
            delta = _distribution_based_delta(
                current,
                action=action,
                tighten_dir=tighten_dir,
                flagged_scores=score_pool.get("flagged", s.get("_flagged_scores", []) or []),
                unflagged_scores=score_pool.get("unflagged", s.get("_unflagged_scores", []) or []),
            )
            recs.append(
                {
                    "bucket": "detectors",
                    "detector": name,
                    "action": action,
                    "path": path,
                    "current": current,
                    "delta": round(delta, 5) if delta is not None else None,
                    "proposed": round(current + delta, 5) if (current is not None and delta is not None) else None,
                    "confidence": round(chosen["need_conf"], 3),
                    "downside_risk": round(chosen["downside"], 3),
                    "expected_value": round(chosen["expected_value"], 3),
                    "sample_size": fired_n if action == "tighten" else pos_n,
                    "precision": s.get("precision"),
                    "precision_ci": s.get("precision_ci"),
                    "missed_rate": s.get("missed_rate"),
                    "missed_rate_ci": s.get("missed_rate_ci"),
                    "reason": (
                        f"{name}: posterior supports {action} "
                        f"(confidence={chosen['need_conf']:.2f}, downside={chosen['downside']:.2f})"
                    ),
                }
            )
        else:
            blockers = []
            if (tight_candidate is None or not tight_candidate["sample_ok"]) and (loose_candidate is None or not loose_candidate["sample_ok"]):
                blockers.append(f"sample_size<{min_samples}")
            else:
                best_conf = max(
                    [c["need_conf"] for c in [tight_candidate, loose_candidate] if c is not None],
                    default=0.0,
                )
                best_down = min(
                    [c["downside"] for c in [tight_candidate, loose_candidate] if c is not None],
                    default=1.0,
                )
                if best_conf < confidence_gate:
                    blockers.append(f"confidence<{confidence_gate:.2f}")
                if best_down > max_downside_risk:
                    blockers.append(f"downside>{max_downside_risk:.2f}")
            insuff.append(
                {
                    "bucket": "detectors",
                    "detector": name,
                    "status": "insufficient_evidence",
                    "sample_size_fired": fired_n,
                    "sample_size_positive": pos_n,
                    "precision": s.get("precision"),
                    "missed_rate": s.get("missed_rate"),
                    "reason": ", ".join(blockers) if blockers else "insufficient evidence",
                }
            )

    recs.sort(key=lambda x: x.get("expected_value", 0.0), reverse=True)
    return {"recommendations": recs, "insufficient": insuff}


# ── Signal diagnostics ───────────────────────────────────────────────────────

def _signal_series(labeled: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    deprecated = {
        "intervention_final_similarity_prev1",
        "intervention_final_similarity_prev2",
        "intervention_final_similarity_mean_prev2",
    }
    out: Dict[str, List[float]] = defaultdict(list)
    for rec in labeled:
        sig = rec.get("signals") or {}
        if not isinstance(sig, dict):
            continue
        for k, v in sig.items():
            if k in deprecated:
                continue
            if k not in PUBLIC_CALIBRATION_SIGNAL_SET:
                continue
            if isinstance(v, (int, float)):
                out[k].append(float(v))
    return out


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _signal_warnings(
    labeled: List[Dict[str, Any]],
    min_samples: int,
    confidence_gate: float,
) -> Dict[str, List[Dict[str, Any]]]:
    pushback_hit_signals = {
        "pushback_phrase_hits",
        "pushback_token_hits",
        "pushback_user_phrase_hits",
        "pushback_user_token_hits",
    }

    warnings: List[Dict[str, Any]] = []
    insuff: List[Dict[str, Any]] = []
    series = _signal_series(labeled)

    for name, vals in sorted(series.items()):
        n = len(vals)
        if n < min_samples:
            insuff.append(
                {
                    "bucket": "signals",
                    "signal": name,
                    "status": "insufficient_evidence",
                    "sample_size": n,
                    "reason": f"sample_size<{min_samples}",
                }
            )
            continue

        m = _mean(vals)
        sd = _std(vals)
        dynamic_range = max(vals) - min(vals) if vals else 0.0

        # Dead signal: almost no variance.
        if sd < 0.01 and dynamic_range < 0.03:
            impact = 1.0 - min(1.0, dynamic_range / 0.03)
            warning = {
                "bucket": "signals",
                "signal": name,
                "kind": "dead_signal",
                "confidence": 0.99,
                "severity": round(impact, 3),
                "sample_size": n,
                "reason": f"Near-constant values (std={sd:.4f}, range={dynamic_range:.4f})",
            }
            if name in pushback_hit_signals:
                warning["kind"] = "pushback_lexicon_dead_signal"
                warning["reason"] = (
                    f"Pushback lexicon hit-count signal is near-constant "
                    f"(std={sd:.4f}, range={dynamic_range:.4f})"
                )
            warnings.append(warning)
            continue

        # Unstable signal: very high dispersion.
        if sd > 0.20:
            conf = _clamp((sd - 0.20) / 0.20 + 0.5)
            if conf >= confidence_gate:
                warning = {
                    "bucket": "signals",
                    "signal": name,
                    "kind": "unstable_signal",
                    "confidence": round(conf, 3),
                    "severity": round(min(1.0, sd / 0.5), 3),
                    "sample_size": n,
                    "reason": f"High variance (std={sd:.3f})",
                }
                if name in pushback_hit_signals:
                    warning["kind"] = "pushback_lexicon_unstable_signal"
                    warning["reason"] = f"Pushback lexicon hit-count signal has high variance (std={sd:.3f})"
                warnings.append(warning)

        # Drift: split early vs late window.
        if n >= 2 * min_samples:
            mid = n // 2
            early, late = vals[:mid], vals[mid:]
            m1, m2 = _mean(early), _mean(late)
            s1, s2 = _std(early), _std(late)
            sem = math.sqrt((s1 * s1 / max(1, len(early))) + (s2 * s2 / max(1, len(late))))
            if sem > 1e-6:
                z = abs(m2 - m1) / sem
                df = max(1.0, float(len(early) + len(late) - 2))
                conf = _clamp(2.0 * _t_cdf(z, df=df) - 1.0)
                if conf >= confidence_gate and abs(m2 - m1) >= 0.08:
                    warning = {
                        "bucket": "signals",
                        "signal": name,
                        "kind": "drift_warning",
                        "confidence": round(conf, 3),
                        "severity": round(min(1.0, abs(m2 - m1) / 0.25), 3),
                        "sample_size": n,
                        "reason": f"Early mean {m1:.3f} vs late mean {m2:.3f}",
                    }
                    if name in pushback_hit_signals:
                        warning["kind"] = "pushback_lexicon_drift"
                        warning["reason"] = (
                            f"Pushback lexicon hit-count drifted from early mean {m1:.3f} "
                            f"to late mean {m2:.3f}"
                        )
                    warnings.append(warning)

        if not any(w.get("signal") == name for w in warnings):
            insuff.append(
                {
                    "bucket": "signals",
                    "signal": name,
                    "status": "insufficient_evidence",
                    "sample_size": n,
                    "reason": "no high-confidence drift/dead/unstable signal",
                }
            )

    warnings.sort(key=lambda x: (x.get("severity", 0.0) * x.get("confidence", 0.0)), reverse=True)
    return {"recommendations": warnings, "insufficient": insuff}


def _pushback_lexicon_summary(labeled: List[Dict[str, Any]], top_k: int = 10) -> Dict[str, Any]:
    reply_phrases: Counter[str] = Counter()
    reply_tokens: Counter[str] = Counter()
    user_phrases: Counter[str] = Counter()
    user_tokens: Counter[str] = Counter()

    for rec in labeled:
        sig = rec.get("signals") or {}
        if not isinstance(sig, dict):
            continue
        for phrase in sig.get("matched_pushback_phrases") or []:
            if isinstance(phrase, str) and phrase:
                reply_phrases[phrase] += 1
        for token in sig.get("matched_pushback_tokens") or []:
            if isinstance(token, str) and token:
                reply_tokens[token] += 1
        for phrase in sig.get("matched_pushback_user_phrases") or []:
            if isinstance(phrase, str) and phrase:
                user_phrases[phrase] += 1
        for token in sig.get("matched_pushback_user_tokens") or []:
            if isinstance(token, str) and token:
                user_tokens[token] += 1

    return {
        "reply_phrases": reply_phrases.most_common(top_k),
        "reply_tokens": reply_tokens.most_common(top_k),
        "user_phrases": user_phrases.most_common(top_k),
        "user_tokens": user_tokens.most_common(top_k),
    }


def _response_quality_summary(records: List[Dict[str, Any]], reviewer_noise: float) -> Dict[str, Any]:
    labeled = _extract_response_labeled(records)
    counts = Counter(r.get("response_verdict") for r in labeled)
    weighted_counts: Counter[str] = Counter()
    for rec in labeled:
        weighted_counts[str(rec.get("response_verdict"))] += _review_weight(rec)
    total = sum(weighted_counts.values())

    adequate_post = None
    if total > 0:
        s_eff, n_eff = _effective_counts(weighted_counts.get("adequate", 0.0), total, reviewer_noise)
        adequate_post = _beta_summary(s_eff, n_eff)

    by_intervention: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, Counter[str]] = defaultdict(Counter)
    grouped_by_routing: Dict[str, Counter[str]] = defaultdict(Counter)
    grouped_by_task: Dict[str, Counter[str]] = defaultdict(Counter)
    for rec in labeled:
        weight = _review_weight(rec)
        grouped[str(rec.get("intervention") or "NONE")][str(rec.get("response_verdict"))] += weight
        grouped_by_routing[str(rec.get("verdict") or "unrated")][str(rec.get("response_verdict"))] += weight
        task = "absolute_adequacy" if str(rec.get("intervention") or "NONE") == "NONE" else "relative_improvement"
        grouped_by_task[task][str(rec.get("response_verdict"))] += weight

    for name, c in grouped.items():
        subtotal = sum(c.values())
        post = None
        if subtotal > 0:
            s_eff, n_eff = _effective_counts(c.get("adequate", 0.0), subtotal, reviewer_noise)
            post = _beta_summary(s_eff, n_eff)
        by_intervention[name] = {
            "adequate": round(c.get("adequate", 0.0), 3),
            "inadequate": round(c.get("inadequate", 0.0), 3),
            "total": round(subtotal, 3),
            "adequacy_rate": post["mean"] if post else None,
            "adequacy_rate_ci": [post["ci_low"], post["ci_high"]] if post else None,
            "_post": post,
        }

    by_routing_verdict: Dict[str, Dict[str, Any]] = {}
    for name, c in grouped_by_routing.items():
        subtotal = sum(c.values())
        post = None
        if subtotal > 0:
            s_eff, n_eff = _effective_counts(c.get("adequate", 0.0), subtotal, reviewer_noise)
            post = _beta_summary(s_eff, n_eff)
        by_routing_verdict[name] = {
            "adequate": round(c.get("adequate", 0.0), 3),
            "inadequate": round(c.get("inadequate", 0.0), 3),
            "total": round(subtotal, 3),
            "adequacy_rate": post["mean"] if post else None,
            "adequacy_rate_ci": [post["ci_low"], post["ci_high"]] if post else None,
            "_post": post,
        }

    by_task: Dict[str, Dict[str, Any]] = {}
    for name, c in grouped_by_task.items():
        subtotal = sum(c.values())
        post = None
        if subtotal > 0:
            s_eff, n_eff = _effective_counts(c.get("adequate", 0.0), subtotal, reviewer_noise)
            post = _beta_summary(s_eff, n_eff)
        by_task[name] = {
            "adequate": round(c.get("adequate", 0.0), 3),
            "inadequate": round(c.get("inadequate", 0.0), 3),
            "total": round(subtotal, 3),
            "rate": post["mean"] if post else None,
            "rate_ci": [post["ci_low"], post["ci_high"]] if post else None,
            "_post": post,
        }

    return {
        "counts": dict(counts),
        "weighted_counts": {k: round(v, 3) for k, v in weighted_counts.items()},
        "reviewed_records": len(labeled),
        "adequacy_rate": adequate_post["mean"] if adequate_post else None,
        "adequacy_rate_ci": [adequate_post["ci_low"], adequate_post["ci_high"]] if adequate_post else None,
        "by_intervention": dict(sorted(by_intervention.items())),
        "by_routing_verdict": dict(sorted(by_routing_verdict.items())),
        "by_task": dict(sorted(by_task.items())),
    }


def _response_recommendations(
    response_quality: Dict[str, Any],
    boundary_analysis: Dict[str, Any],
    min_samples: int,
    confidence_gate: float,
) -> Dict[str, List[Dict[str, Any]]]:
    recs: List[Dict[str, Any]] = []
    insuff: List[Dict[str, Any]] = []

    boundary_by_intervention = boundary_analysis.get("by_intervention", {}) or {}
    by_intervention = response_quality.get("by_intervention", {}) or {}
    by_task = response_quality.get("by_task", {}) or {}

    for name, stats in sorted(by_intervention.items()):
        if name == "NONE":
            continue
        total = float(stats.get("total", 0.0) or 0.0)
        rate = stats.get("adequacy_rate")
        ci = stats.get("adequacy_rate_ci") or [None, None]
        if total <= 0 or rate is None:
            continue

        post = stats.get("_post") or {
            "mean": rate,
            "ci_low": ci[0] if ci[0] is not None else 0.0,
            "ci_high": ci[1] if ci[1] is not None else 1.0,
            "sd": max(1e-6, ((ci[1] or 1.0) - (ci[0] or 0.0)) / (2.0 * CI_Z)),
            "alpha": 1.0,
            "beta": 1.0,
        }
        under_target = _prob_lt(post, IMPROVEMENT_RATE_TARGET)
        shortfall = _ci_pessimistic_gap(post, IMPROVEMENT_RATE_TARGET, "below_target")
        boundary = boundary_by_intervention.get(name, {}) or {}
        boundary_mass = float(boundary.get("boundary_mass", 0.0) or 0.0)
        # Spectral centrality from a 3-node graph with < 20 boundary-spanning
        # annotations is dominated by initialization noise, not data. Gate it.
        spectral_c = float(boundary.get("spectral_centrality", 0.0) or 0.0) if boundary_mass >= 20 else 0.0
        clarity = max(
            0.35,
            1.0 - 0.35 * float(boundary.get("ambiguity_entropy", 0.0) or 0.0) - 0.25 * spectral_c,
        )
        expected_utility = clarity * shortfall

        if total >= min_samples and under_target >= confidence_gate and expected_utility > 0:
            recs.append(
                {
                    "bucket": "response_quality",
                    "intervention": name,
                    "action": "improve_rewrite",
                    "confidence": round(under_target, 3),
                    "clarity_factor": round(clarity, 3),
                    "expected_value": round(expected_utility, 3),
                    "sample_size": round(total, 3),
                    "rate": round(rate, 3),
                    "rate_ci": [round(ci[0], 3), round(ci[1], 3)] if ci[0] is not None and ci[1] is not None else None,
                    "reason": (
                        f"{name} relative-improvement posterior is below target "
                        f"{IMPROVEMENT_RATE_TARGET:.2f} with ambiguity-adjusted pessimistic shortfall {expected_utility:.2f}"
                    ),
                }
            )
        else:
            blockers = []
            if total < min_samples:
                blockers.append(f"sample_size<{min_samples}")
            if under_target < confidence_gate:
                blockers.append(f"confidence<{confidence_gate:.2f}")
            if expected_utility <= 0:
                blockers.append("expected_utility<=0")
            insuff.append(
                {
                    "bucket": "response_quality",
                    "intervention": name,
                    "status": "insufficient_evidence",
                    "sample_size": round(total, 3),
                    "rate": round(rate, 3),
                    "reason": ", ".join(blockers) if blockers else "insufficient evidence",
                }
            )

    none_stats = by_task.get("absolute_adequacy")
    if none_stats and none_stats.get("rate") is not None:
        total = float(none_stats.get("total", 0.0) or 0.0)
        rate = float(none_stats.get("rate", 0.0) or 0.0)
        ci = none_stats.get("rate_ci") or [0.0, 1.0]
        post = none_stats.get("_post") or {
            "mean": rate,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "sd": max(1e-6, (ci[1] - ci[0]) / (2.0 * CI_Z)),
            "alpha": 1.0,
            "beta": 1.0,
        }
        under_target = _prob_lt(post, ADEQUACY_RATE_TARGET)
        expected_utility = _ci_pessimistic_gap(post, ADEQUACY_RATE_TARGET, "below_target")
        if total >= min_samples and under_target >= confidence_gate and expected_utility > 0:
            recs.append(
                {
                    "bucket": "response_quality",
                    "intervention": "NONE",
                    "action": "improve_base_reply_quality",
                    "confidence": round(under_target, 3),
                    "clarity_factor": 1.0,
                    "expected_value": round(expected_utility, 3),
                    "sample_size": round(total, 3),
                    "rate": round(rate, 3),
                    "rate_ci": [round(ci[0], 3), round(ci[1], 3)],
                    "reason": (
                        f"Absolute adequacy on non-intervention turns is below target "
                        f"{ADEQUACY_RATE_TARGET:.2f} with pessimistic shortfall {expected_utility:.2f}"
                    ),
                }
            )

    recs.sort(key=lambda x: x.get("expected_value", 0.0), reverse=True)
    return {"recommendations": recs, "insufficient": insuff}


# ── Intervention policy diagnostics ──────────────────────────────────────────

def _policy_is_eligible(flagged: set[str], pcfg: Dict[str, Any]) -> bool:
    veto = set((pcfg or {}).get("veto_if_flagged", []) or [])
    if veto & flagged:
        return False
    requires_any = set((pcfg or {}).get("requires_any", []) or [])
    if requires_any and not (requires_any & flagged):
        return False
    return True


def _assign_missed_policy(flagged: set[str], policies: Dict[str, Any]) -> Tuple[Optional[str], int]:
    best_name = None
    best_overlap_rate = 0.0
    best_overlap = 0
    best_pri = -1
    for name, pcfg in policies.items():
        triggers = set((pcfg or {}).get("trigger", []) or [])
        overlap = len(flagged & triggers)
        if overlap == 0:
            continue
        # Normalize by trigger set size so a policy with 3 triggers does not
        # mechanically beat one with 1 trigger just by having more candidates.
        overlap_rate = overlap / max(1, len(triggers))
        pri = int((pcfg or {}).get("priority", 0))
        if overlap_rate > best_overlap_rate or (overlap_rate == best_overlap_rate and pri > best_pri):
            best_name = name
            best_overlap_rate = overlap_rate
            best_overlap = overlap
            best_pri = pri
    return (best_name, best_overlap) if best_overlap > 0 else (None, 0)


def _power_iteration(matrix: List[List[float]], iterations: int = 32) -> List[float]:
    n = len(matrix)
    if n == 0:
        return []
    vec = [1.0 / n] * n
    for _ in range(iterations):
        nxt = [sum(matrix[i][j] * vec[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(v * v for v in nxt))
        if norm <= 1e-12:
            return [0.0] * n
        vec = [v / norm for v in nxt]
    total = sum(abs(v) for v in vec)
    return [abs(v) / total for v in vec] if total > 1e-12 else [0.0] * n


def _intervention_boundary_analysis(labeled: List[Dict[str, Any]]) -> Dict[str, Any]:
    names = sorted(ACTIVE_INTERVENTIONS)
    idx = {name: i for i, name in enumerate(names)}
    adjacency = [[0.0 for _ in names] for _ in names]
    alternative_mass_by_primary: Dict[str, Counter[str]] = {name: Counter() for name in names}
    unclear_mass_by_primary: Counter[str] = Counter()

    for rec in labeled:
        primary = rec.get("intervention")
        alt = rec.get("alternative_intervention")
        if primary not in idx:
            continue
        weight = _review_weight(rec)
        if alt in idx and alt != primary:
            i = idx[primary]
            j = idx[alt]
            adjacency[i][j] += weight
            adjacency[j][i] += weight
            alternative_mass_by_primary[primary][alt] += weight
        elif alt == "unclear":
            unclear_mass_by_primary[primary] += weight

    degrees = [sum(row) for row in adjacency]
    pair_rows: List[Dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            strength = adjacency[i][j]
            if strength <= 0:
                continue
            denom = max(1e-9, degrees[i] + degrees[j] - strength)
            pair_rows.append(
                {
                    "pair": [names[i], names[j]],
                    "weight": round(strength, 3),
                    "normalized_strength": round(strength / denom, 3),
                }
            )
    pair_rows.sort(key=lambda row: (row["weight"], row["normalized_strength"]), reverse=True)

    normalized = []
    for i, row in enumerate(adjacency):
        deg = degrees[i]
        normalized.append([(val / deg) if deg > 1e-12 else 0.0 for val in row])
    centrality = _power_iteration(normalized if any(degrees) else adjacency)

    by_intervention = {}
    for i, name in enumerate(names):
        dist = alternative_mass_by_primary[name]
        total = sum(dist.values())
        entropy = 0.0
        if total > 1e-12:
            for v in dist.values():
                p = v / total
                entropy -= p * math.log(max(p, 1e-12))
            entropy /= math.log(max(2, len(names) - 1))
        by_intervention[name] = {
            "alternative_mass": {k: round(v, 3) for k, v in dist.items()},
            "unclear_mass": round(unclear_mass_by_primary[name], 3),
            "boundary_mass": round(degrees[i], 3),
            "ambiguity_entropy": round(entropy, 3),
            "spectral_centrality": round(centrality[i], 3) if i < len(centrality) else 0.0,
        }

    return {
        "pairs": pair_rows,
        "by_intervention": by_intervention,
        "matrix": {
            "labels": names,
            "values": [[round(v, 3) for v in row] for row in adjacency],
        },
    }


def _intervention_recommendations(
    labeled: List[Dict[str, Any]],
    thresholds: Dict[str, Any],
    reviewer_noise: float,
    min_samples: int,
    confidence_gate: float,
    max_downside_risk: float,
) -> Dict[str, Any]:
    interventions_cfg = (thresholds.get("interventions") or {}).get("policies", {}) or {}

    per_policy = {
        name: {
            "correct": 0,
            "false_alarm": 0,
            "missed_assigned": 0,
            "fired_total": 0,
            "weighted_correct": 0.0,
            "weighted_false_alarm": 0.0,
            "weighted_missed_assigned": 0.0,
            "weighted_fired_total": 0.0,
            "trigger_presence_correct": Counter(),
            "trigger_presence_false_alarm": Counter(),
            "false_alarm_nontrigger": Counter(),
            "missed_nontrigger": Counter(),
            "eligible_other": Counter(),
        }
        for name in interventions_cfg
    }

    for rec in labeled:
        verdict = rec.get("verdict")
        chosen = rec.get("intervention")
        flagged = _flagged_names(rec)
        weight = _review_weight(rec)

        if chosen in interventions_cfg and verdict in {"correct", "false_alarm"}:
            d = per_policy[chosen]
            d[verdict] += 1
            d["fired_total"] += 1
            d[f"weighted_{verdict}"] += weight
            d["weighted_fired_total"] += weight
            trig = set((interventions_cfg[chosen] or {}).get("trigger", []) or [])
            for t in trig:
                if t in flagged:
                    if verdict == "correct":
                        d["trigger_presence_correct"][t] += 1
                    else:
                        d["trigger_presence_false_alarm"][t] += 1
            for det in flagged:
                if det not in trig:
                    d["false_alarm_nontrigger"][det] += 1

            # Track if another policy was also eligible on this card.
            for other_name, other_cfg in interventions_cfg.items():
                if other_name == chosen:
                    continue
                other_trig = set((other_cfg or {}).get("trigger", []) or [])
                if not (flagged & other_trig):
                    continue
                if _policy_is_eligible(flagged, other_cfg or {}):
                    d["eligible_other"][other_name] += 1

        elif verdict == "missed":
            assigned = _reviewed_alternative_policy(rec, interventions_cfg)
            overlap = 0
            if assigned is None:
                assigned, overlap = _assign_missed_policy(flagged, interventions_cfg)
            if assigned is None:
                continue
            d = per_policy[assigned]
            d["missed_assigned"] += 1
            d["weighted_missed_assigned"] += weight
            trig = set((interventions_cfg[assigned] or {}).get("trigger", []) or [])
            for det in flagged:
                if det not in trig:
                    d["missed_nontrigger"][det] += 1

    # Precision summaries per policy
    precision_by_policy: Dict[str, Dict[str, float]] = {}
    for name, c in per_policy.items():
        fired = c["weighted_fired_total"]
        if fired <= 0:
            continue
        s_eff, n_eff = _effective_counts(c["weighted_correct"], fired, reviewer_noise)
        precision_by_policy[name] = _beta_summary(s_eff, n_eff)

    recs: List[Dict[str, Any]] = []
    insuff: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[str, Any]] = {}

    for name, c in per_policy.items():
        fired = c["fired_total"]
        missed_assigned = c["missed_assigned"]
        fired_weighted = c["weighted_fired_total"]
        missed_weighted = c["weighted_missed_assigned"]

        precision_post = precision_by_policy.get(name)
        miss_post = None
        if c["weighted_correct"] + missed_weighted > 0:
            s_eff, n_eff = _effective_counts(missed_weighted, c["weighted_correct"] + missed_weighted, reviewer_noise)
            miss_post = _beta_summary(s_eff, n_eff)

        stats[name] = {
            "correct": c["correct"],
            "false_alarm": c["false_alarm"],
            "missed_assigned": missed_assigned,
            "fired_total": fired,
            "fired_evidence": round(fired_weighted, 3),
            "missed_evidence": round(c["weighted_correct"] + missed_weighted, 3),
            "precision": precision_post["mean"] if precision_post else None,
            "precision_ci": [precision_post["ci_low"], precision_post["ci_high"]] if precision_post else None,
            "assigned_miss_rate": miss_post["mean"] if miss_post else None,
            "assigned_miss_rate_ci": [miss_post["ci_low"], miss_post["ci_high"]] if miss_post else None,
        }

        proposed = None
        confidence = 0.0
        downside = 1.0
        expected_value = 0.0
        sample_size = 0

        # High false-alarm pressure -> suggest stronger gating (requires_any / veto).
        if precision_post is not None:
            conf = _prob_lt(precision_post, PRECISION_TARGET)
            downside_local = _prob_gt(miss_post, MISSED_RATE_MAX) if miss_post else 0.0
            sample_ok = fired_weighted >= min_samples
            benefit = _ci_pessimistic_gap(precision_post, PRECISION_TARGET, "below_target") * fired_weighted
            ev = benefit * max(0.0, 1.0 - downside_local)

            if sample_ok and conf >= confidence_gate and downside_local <= max_downside_risk and ev > 0.0:
                # Prefer requires_any suggestion first when absent.
                current_requires = set((interventions_cfg[name] or {}).get("requires_any", []) or [])
                triggers = list((interventions_cfg[name] or {}).get("trigger", []) or [])
                best_trigger = None
                best_lift = 0.0
                for t in triggers:
                    corr = c["trigger_presence_correct"][t]
                    fal = c["trigger_presence_false_alarm"][t]
                    lift = (corr + 1.0) / (fal + 1.0)
                    if lift > best_lift:
                        best_lift = lift
                        best_trigger = t

                if best_trigger and best_trigger not in current_requires and len(triggers) > 1:
                    proposed = {
                        "type": "requires_any",
                        "add": [best_trigger],
                        "reason": f"{best_trigger} has strongest correct/false-alarm lift ({best_lift:.2f})",
                    }
                else:
                    veto_candidate = None
                    veto_count = 0
                    existing_veto = set((interventions_cfg[name] or {}).get("veto_if_flagged", []) or [])
                    for det, cnt in c["false_alarm_nontrigger"].most_common():
                        if det not in existing_veto and cnt >= 2:
                            veto_candidate = det
                            veto_count = cnt
                            break
                    if veto_candidate:
                        proposed = {
                            "type": "veto_if_flagged",
                            "add": [veto_candidate],
                            "reason": f"Seen in {veto_count} false alarms for {name}",
                        }

                if proposed:
                    confidence = conf
                    downside = downside_local
                    expected_value = ev
                    sample_size = fired_weighted

        # Miss pressure -> suggest trigger expansion.
        if proposed is None and miss_post is not None:
            conf = _prob_gt(miss_post, MISSED_RATE_MAX)
            downside_local = _prob_lt(precision_post, PRECISION_TARGET) if precision_post else 0.50
            sample_ok = (c["weighted_correct"] + missed_weighted) >= min_samples
            benefit = _ci_pessimistic_gap(miss_post, MISSED_RATE_MAX, "above_target") * (c["weighted_correct"] + missed_weighted)
            ev = benefit * max(0.0, 1.0 - downside_local)

            if sample_ok and conf >= confidence_gate and downside_local <= max_downside_risk and ev > 0.0:
                existing_triggers = set((interventions_cfg[name] or {}).get("trigger", []) or [])
                trig_candidate = None
                trig_cnt = 0
                for det, cnt in c["missed_nontrigger"].most_common():
                    if det not in existing_triggers and cnt >= 2:
                        trig_candidate = det
                        trig_cnt = cnt
                        break
                if trig_candidate:
                    proposed = {
                        "type": "trigger",
                        "add": [trig_candidate],
                        "reason": f"Appears in {trig_cnt} assigned misses not covered by triggers",
                    }
                    confidence = conf
                    downside = downside_local
                    expected_value = ev
                    sample_size = c["weighted_correct"] + missed_weighted

        # Priority suggestion if this policy underperforms and another policy is often co-eligible.
        if proposed is None and precision_post is not None and fired_weighted >= min_samples:
            conf = _prob_lt(precision_post, PRECISION_TARGET)
            if conf >= confidence_gate:
                for other, cnt in c["eligible_other"].most_common():
                    other_prec = precision_by_policy.get(other)
                    if cnt < 2 or not other_prec:
                        continue
                    if other_prec["mean"] - precision_post["mean"] >= 0.15:
                        current_pri = int((interventions_cfg[name] or {}).get("priority", 0))
                        other_pri = int((interventions_cfg[other] or {}).get("priority", 0))
                        if current_pri >= other_pri:
                            proposed = {
                                "type": "priority",
                                "set": f"{name}.priority < {other}.priority",
                                "reason": f"{other} posterior precision {other_prec['mean']:.2f} exceeds {name} {precision_post['mean']:.2f}",
                            }
                            confidence = conf
                            # TODO: replace with P(priority change increases overall miss rate)
                            # derived from per-policy posteriors. Currently hardcoded so priority
                            # suggestions always pass the max_downside_risk gate.
                            downside = 0.05
                            expected_value = max(0.0, other_prec["mean"] - precision_post["mean"]) * cnt
                            sample_size = fired_weighted
                            break

        if proposed is not None:
            recs.append(
                {
                    "bucket": "interventions",
                    "intervention": name,
                    "suggestion": proposed,
                    "confidence": round(confidence, 3),
                    "downside_risk": round(downside, 3),
                    "expected_value": round(expected_value, 3),
                    "sample_size": sample_size,
                    "reason": proposed.get("reason", "policy update suggested"),
                }
            )
        else:
            blockers = []
            if fired_weighted < min_samples and (c["weighted_correct"] + missed_weighted) < min_samples:
                blockers.append(f"sample_size<{min_samples}")
            else:
                blockers.append("no high-confidence low-risk policy update")
            insuff.append(
                {
                    "bucket": "interventions",
                    "intervention": name,
                    "status": "insufficient_evidence",
                    "sample_size_fired": round(fired_weighted, 3),
                    "sample_size_with_misses": round(c["weighted_correct"] + missed_weighted, 3),
                    "reason": ", ".join(blockers),
                }
            )

    recs.sort(key=lambda x: x.get("expected_value", 0.0), reverse=True)
    return {"recommendations": recs, "insufficient": insuff, "stats": stats}


# ── Public API ───────────────────────────────────────────────────────────────

def build_shadow_calibration(
    records: List[Dict[str, Any]],
    current_thresholds: Optional[Dict[str, Any]],
    min_samples: int = DEFAULT_MIN_SAMPLES,
    reviewer_noise_prior: float = DEFAULT_REVIEWER_NOISE,
    confidence_gate: float = DEFAULT_CONFIDENCE_GATE,
    max_downside_risk: float = DEFAULT_MAX_DOWNSIDE_RISK,
    detector_scores_path: str | None = DEFAULT_DETECTOR_SCORES_LOG_PATH,
) -> Dict[str, Any]:
    # Response-only cards must never count as routing decisions or misses.
    continuous = Counter(
        rec.get("response_verdict") or "pending"
        for rec in records if rec.get("profile") and not rec.get("exclude_from_calibration")
    )
    records = [rec for rec in records if not rec.get("profile")]
    filtered_records, data_quality = _data_quality_screen(records)
    labeled = _extract_labeled(filtered_records)
    response_labeled = _extract_response_labeled(filtered_records)
    verdict_counts = Counter(r.get("verdict") for r in labeled)

    noise = estimate_reviewer_noise(labeled, default_prior=reviewer_noise_prior)
    reviewer_noise = noise["estimated_noise"]

    interventions_cfg = ((current_thresholds or {}).get("interventions") or {}).get("policies", {}) or {}
    det_counts = _collect_detector_counts(labeled, interventions_cfg=interventions_cfg)
    det_stats = _compute_detector_stats(det_counts, reviewer_noise=reviewer_noise)
    detector_score_pools = _merge_score_pools(det_stats, _load_detector_score_pools(detector_scores_path) if detector_scores_path else {})
    det_out = _detector_recommendations(
        det_stats,
        current_thresholds=current_thresholds,
        detector_score_pools=detector_score_pools,
        min_samples=min_samples,
        confidence_gate=confidence_gate,
        max_downside_risk=max_downside_risk,
    )

    sig_out = _signal_warnings(
        labeled,
        min_samples=min_samples,
        confidence_gate=confidence_gate,
    )

    int_out = _intervention_recommendations(
        labeled,
        thresholds=current_thresholds or {},
        reviewer_noise=reviewer_noise,
        min_samples=min_samples,
        confidence_gate=confidence_gate,
        max_downside_risk=max_downside_risk,
    )
    response_quality = _response_quality_summary(filtered_records, reviewer_noise=reviewer_noise)
    boundary_analysis = _intervention_boundary_analysis(labeled)
    response_out = _response_recommendations(
        response_quality=response_quality,
        boundary_analysis=boundary_analysis,
        min_samples=min_samples,
        confidence_gate=confidence_gate,
    )

    all_recs = []
    all_recs.extend(sig_out["recommendations"])
    all_recs.extend(det_out["recommendations"])
    all_recs.extend(int_out["recommendations"])
    all_recs.extend(response_out["recommendations"])
    all_recs.sort(key=lambda x: x.get("expected_value", x.get("severity", 0.0) * x.get("confidence", 0.0)), reverse=True)

    return {
        "continuous": {key: continuous[key] for key in ("adequate", "inadequate", "pending")},
        "meta": {
            "total_records": len(records),
            "excluded_records": data_quality.get("total_flagged_records", 0),
            "reviewed_records": len(labeled),
            "response_reviewed_records": len(response_labeled),
            "min_samples": min_samples,
            "confidence_gate": confidence_gate,
            "max_downside_risk": max_downside_risk,
            "precision_target": PRECISION_TARGET,
            "missed_rate_max": MISSED_RATE_MAX,
            "reviewer_noise_used": reviewer_noise,
            "detector_scores_path": detector_scores_path,
            "public_calibration_signals": list(PUBLIC_CALIBRATION_SIGNALS),
        },
        "counts": dict(verdict_counts),
        "data_quality": data_quality,
        "reviewer_noise": noise,
        "response_quality": response_quality,
        "response_recommendations": response_out,
        "boundary_analysis": boundary_analysis,
        "signals": sig_out,
        "pushback_lexicon_summary": _pushback_lexicon_summary(labeled),
        "detectors": {
            "stats": {
                name: {
                    k: v for k, v in s.items() if not k.startswith("_")
                }
                for name, s in det_stats.items()
            },
            **det_out,
        },
        "interventions": int_out,
        "ranked_recommendations": all_recs,
    }


# ── Backward-compatible wrappers ─────────────────────────────────────────────

def compute_stats(records: List[Dict], min_labeled: int) -> Dict[str, Dict]:
    """
    Legacy wrapper retained for existing callers.
    """
    shadow = build_shadow_calibration(
        records,
        current_thresholds={},
        min_samples=max(1, min_labeled),
        detector_scores_path=DEFAULT_DETECTOR_SCORES_LOG_PATH,
    )
    return shadow["detectors"]["stats"]


def suggest_adjustments(
    stats: Dict[str, Dict],
    current_thresholds: Optional[Dict],
) -> List[Dict]:
    """
    Legacy wrapper retained for existing callers.
    Returns detector threshold adjustments from the shadow recommendations.
    """
    out: List[Dict[str, Any]] = []
    for name, s in stats.items():
        path, tighten_dir = DETECTOR_THRESHOLD_MAP.get(name, (None, None))
        if path is None or name in SUPPORT_ONLY_DETECTORS:
            continue
        current = _get_nested(current_thresholds, path) if current_thresholds else None

        prec = s.get("precision")
        miss = s.get("missed_rate")
        false_alarm = s.get("false_alarm", 0)
        missed = s.get("missed_closest", 0)

        if prec is not None and prec < PRECISION_TARGET and false_alarm >= DEFAULT_MIN_LABELED:
            d = _distribution_based_delta(
                current,
                action="tighten",
                tighten_dir=tighten_dir,
                flagged_scores=s.get("_flagged_scores", []) or [],
                unflagged_scores=s.get("_unflagged_scores", []) or [],
            )
            out.append(
                {
                    "detector": name,
                    "path": path,
                    "current": current,
                    "action": "tighten",
                    "delta": round(d, 5) if d is not None else None,
                    "proposed": round(current + d, 5) if (current is not None and d is not None) else None,
                    "reason": f"precision={prec:.2f} < target {PRECISION_TARGET:.2f}",
                }
            )

        if miss is not None and miss > MISSED_RATE_MAX and missed >= DEFAULT_MIN_LABELED:
            d = _distribution_based_delta(
                current,
                action="loosen",
                tighten_dir=tighten_dir,
                flagged_scores=s.get("_flagged_scores", []) or [],
                unflagged_scores=s.get("_unflagged_scores", []) or [],
            )
            out.append(
                {
                    "detector": name,
                    "path": path,
                    "current": current,
                    "action": "loosen",
                    "delta": round(d, 5) if d is not None else None,
                    "proposed": round(current + d, 5) if (current is not None and d is not None) else None,
                    "reason": f"missed_rate={miss:.2f} > max {MISSED_RATE_MAX:.2f}",
                }
            )

    return out


# ── CLI report ───────────────────────────────────────────────────────────────

def print_report(shadow: Dict[str, Any]) -> None:
    meta = shadow["meta"]
    counts = shadow["counts"]
    noise = shadow["reviewer_noise"]
    response_quality = shadow.get("response_quality", {})
    response_recommendations = shadow.get("response_recommendations", {})
    boundary = shadow.get("boundary_analysis", {})
    data_quality = shadow.get("data_quality", {})

    W = 86
    def rule(ch: str = "=") -> str:
        return ch * W

    def title(text: str) -> str:
        return text.center(W)

    print(f"\n{rule('=')}")
    print(title("EC SHADOW CALIBRATOR REPORT"))
    print(rule("="))
    print(f"  Total logged turns : {meta['total_records']}")
    print(f"  Reviewed           : {meta['reviewed_records']}")
    print(f"  Response-reviewed  : {meta.get('response_reviewed_records', 0)}")
    print(f"  Excluded records   : {meta.get('excluded_records', 0)}")
    print(f"    correct          : {counts.get('correct', 0)}")
    print(f"    false_alarm      : {counts.get('false_alarm', 0)}")
    print(f"    ok (silence)     : {counts.get('ok', 0)}")
    print(f"    missed           : {counts.get('missed', 0)}")
    if SUPPORT_ONLY_DETECTORS:
        print(f"  Support-only dets  : {', '.join(sorted(SUPPORT_ONLY_DETECTORS))}")

    print(f"\n{rule('─')}")
    print(title("REVIEWER NOISE MODEL"))
    print(rule("─"))
    print(
        f"  Estimated noise: {noise['estimated_noise']:.3f} "
        f"(95% CI {noise['ci_low']:.3f}-{noise['ci_high']:.3f}) "
        f"source={noise['source']}"
    )
    if noise["pair_count"] > 0:
        print(f"  Double-label pairs: {noise['pair_count']} (disagree={noise['pair_disagreements']})")
    else:
        print("  Double-label pairs: 0 (using prior-only estimate)")
    print("  Review weighting : confidence and ambiguity now scale evidence mass before posterior updates")

    print(f"\n{rule('─')}")
    print(title("DATA QUALITY WARNINGS"))
    print(rule("─"))
    if not data_quality.get("warnings"):
        print("  None — no calibration-blocking annotation inconsistencies found.")
    else:
        counts = data_quality.get("counts", {})
        for name, count in sorted(counts.items()):
            print(f"  {name:<32} count={count}")
        for row in (data_quality.get("warnings") or [])[:8]:
            issues = ",".join(row.get("issues") or [])
            print(f"    {row.get('id', 'unknown')}: verdict={row.get('verdict')} issues={issues}")

    print(f"\n{rule('─')}")
    print(title("FINAL REPLY QUALITY"))
    print(rule("─"))
    rq_counts = response_quality.get("counts", {})
    if not response_quality.get("reviewed_records"):
        print("  None — no response-quality labels yet.")
    else:
        adequacy_rate = response_quality.get("adequacy_rate")
        adequacy_ci = response_quality.get("adequacy_rate_ci") or [0.0, 0.0]
        print(f"  adequate          : {rq_counts.get('adequate', 0)}")
        print(f"  inadequate        : {rq_counts.get('inadequate', 0)}")
        if adequacy_rate is not None:
            print(
                f"  adequacy rate     : {adequacy_rate:.3f} "
                f"(95% CI {adequacy_ci[0]:.3f}-{adequacy_ci[1]:.3f})"
            )
        by_intervention = response_quality.get("by_intervention", {})
        by_task = response_quality.get("by_task", {})
        if by_task:
            print("  by task:")
            for name, stats in by_task.items():
                rate = stats.get("rate")
                if rate is None:
                    continue
                print(
                    f"    {name:<20} adequate={stats.get('adequate', 0)} "
                    f"inadequate={stats.get('inadequate', 0)} rate={rate:.3f}"
                )
        if by_intervention:
            print("  by intervention:")
            for name, stats in by_intervention.items():
                rate = stats.get("adequacy_rate")
                if rate is None:
                    continue
                print(
                    f"    {name:<16} adequate={stats.get('adequate', 0):>3} "
                    f"inadequate={stats.get('inadequate', 0):>3} rate={rate:.3f}"
                )
        recs = response_recommendations.get("recommendations", [])
        if recs:
            print("  response recommendations:")
            for rec in recs[:6]:
                print(
                    f"    {rec.get('intervention', 'unknown'):<16} "
                    f"{rec.get('action', 'inspect')} conf={rec.get('confidence', 0):.3f} "
                    f"EV={rec.get('expected_value', 0):.3f}"
                )

    print(f"\n{rule('─')}")
    print(title("INTERVENTION BOUNDARIES"))
    print(rule("─"))
    pairs = boundary.get("pairs", [])
    if not pairs:
        print("  None — no alternative-intervention evidence yet.")
    else:
        for row in pairs[:6]:
            pair = " vs ".join(row.get("pair", []))
            print(
                f"  {pair:<24} weight={row.get('weight', 0):.3f} "
                f"normalized={row.get('normalized_strength', 0):.3f}"
            )
        by_intervention = boundary.get("by_intervention", {})
        if by_intervention:
            print("  by intervention:")
            for name, stats in by_intervention.items():
                print(
                    f"    {name:<16} boundary_mass={stats.get('boundary_mass', 0):.3f} "
                    f"entropy={stats.get('ambiguity_entropy', 0):.3f} "
                    f"centrality={stats.get('spectral_centrality', 0):.3f}"
                )

    print(f"\n{rule('─')}")
    print(title("TOP RECOMMENDATIONS (ranked)"))
    print(rule("─"))
    ranked = shadow.get("ranked_recommendations", [])
    if not ranked:
        print("  None — insufficient evidence across all buckets.")
    else:
        for i, rec in enumerate(ranked[:12], start=1):
            bucket = rec.get("bucket", "unknown")
            conf = rec.get("confidence", 0.0)
            ev = rec.get("expected_value", rec.get("severity", 0.0))
            target = rec.get("detector") or rec.get("intervention") or rec.get("signal") or "unknown"
            action = rec.get("action") or rec.get("kind") or rec.get("suggestion", {}).get("type", "inspect")
            reason = rec.get("reason", "")
            print(f"  {i:>2}. [{bucket}] {target} -> {action} | conf={conf:.2f} | score={ev:.2f}")
            if reason:
                print(f"      {reason}")

    print(f"\n{rule('=')}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shadow calibrator (recommendation-only)")
    parser.add_argument("--path", default="logs/annotations.jsonl", help="Annotations file")
    parser.add_argument("--thresholds", default="config/runtime_thresholds.yaml", help="Runtime thresholds config path")
    parser.add_argument("--calibration-config", default=DEFAULT_CALIBRATION_CONFIG_PATH, help="Calibration config path")
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES, help="Minimum evidence size gate")
    parser.add_argument("--reviewer-noise", type=float, default=DEFAULT_REVIEWER_NOISE, help="Reviewer-noise prior")
    parser.add_argument("--confidence-gate", type=float, default=DEFAULT_CONFIDENCE_GATE, help="Posterior confidence gate")
    parser.add_argument("--max-downside-risk", type=float, default=DEFAULT_MAX_DOWNSIDE_RISK, help="Risk gate for recommendations")
    parser.add_argument("--detector-scores-path", default=DEFAULT_DETECTOR_SCORES_LOG_PATH, help="All-turn detector score log path")
    args = parser.parse_args()

    configure_calibration(args.calibration_config, thresholds_path=args.thresholds)

    records = load_annotations(pathlib.Path(args.path))
    if not records:
        print("No annotation records found.")
        return

    current_thresholds = load_thresholds(args.thresholds)
    shadow = build_shadow_calibration(
        records,
        current_thresholds=current_thresholds,
        min_samples=max(1, args.min_samples),
        reviewer_noise_prior=_clamp(args.reviewer_noise, 0.0, 0.49),
        confidence_gate=_clamp(args.confidence_gate, 0.5, 0.999),
        max_downside_risk=_clamp(args.max_downside_risk, 0.0, 1.0),
        detector_scores_path=args.detector_scores_path,
    )
    print_report(shadow)


if __name__ == "__main__":
    main()
