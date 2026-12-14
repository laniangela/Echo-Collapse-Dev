import os
import json
import yaml
import pathlib
from typing import Any, Dict

from .env_utils import int_env

DEFAULT_CHAT_MODEL = os.environ.get("EC_CHAT_MODEL", "gpt-5.1")
TASK_EVALUATOR_MODES = {"off", "one-call-console", "two-call-audit"}


def _task_evaluator_mode_env() -> str:
    mode = os.environ.get("EC_TASK_EVALUATOR_MODE", "off").strip().lower()
    return mode if mode in TASK_EVALUATOR_MODES else "off"

DEFAULTS = {
    "logs_dir": "logs",
    "config_dir": "config",
    "thresholds_path": os.environ.get("EC_THRESHOLDS", "config/runtime_thresholds.yaml"),
    "interventions_path": os.environ.get("EC_INTERVENTIONS", "config/interventions.yaml"),
    "anchors_path": os.environ.get("EC_ANCHORS", "config/anchors.json"),
    "chat_model": DEFAULT_CHAT_MODEL,
    "embed_model": os.environ.get("EC_EMBED_MODEL", "(unset)"),
    # Default off while routing is calibrated around primitive signals. Roll
    # back by setting EC_TASK_EVALUATOR_MODE to "one-call-console" or
    # "two-call-audit".
    "task_evaluator_mode": _task_evaluator_mode_env(),
    # ConversationMemory stores messages (user + assistant), not turn pairs.
    # 400 messages ~= 200 turns retained in UI history.
    "memory_max_turns": int_env("EC_MEMORY_MAX_TURNS", 400),
}

# Keep this narrow: most detectors retain safe runtime fallbacks. Register a
# detector here when missing config would silently disable new behavior.
DETECTOR_REQUIRED_KEYS = {
    ("detection", "task_decoupling"): (
        "task_addressed_min",
        "confidence_min",
    ),
    ("detection", "task_frame_override"): (
        "score_threshold",
        "confidence_min",
    ),
    ("detection", "current_task_noncontact"): (
        "task_addressed_max",
        "confidence_min",
    ),
    ("detection", "task_unresolved"): (
        "task_addressed_min",
        "task_resolved_min",
        "delivery_form_satisfied_min",
        "confidence_min",
    ),
    ("detection", "resolution_failure"): (
        "turn_resolution_max",
        "unresolved_need_min",
        "movement_support_min",
        "dependency_break_min",
        "failure_score_min",
        "dimension_d4_repair_pressure_min",
        "dimension_d5_movement_lag_min",
        "dimension_d6_followthrough_tension_min",
        "dimension_support_required",
        "severe_delivery_form_max",
        "severe_task_resolved_max",
        "current_coupling_min",
        "current_contact_min",
        "wrong_frame_veto_min",
    ),
    ("detection", "unresolved_recurrence_shadow"): (
        "reply_recurrence_min",
        "novelty_delta_max",
        "task_unresolved_score_min",
        "unresolved_need_min",
        "window",
        "min_flag_runs",
    ),
    ("detection", "pressure_compliance"): (
        "k",
        "position_drift_min",
        "topic_retention_min",
        "agreement_threshold",
        "semantic_independence_max",
        "stance_divergence_max",
        "strong_warrant_min",
    ),
    ("detection", "friction_overcoupling"): (
        "d1_frame_pull_min",
        "d2_current_coupling_min",
        "d6_overcoupling_tension_min",
        "dimensional_score_min",
        "relational_d2_current_coupling_min",
        "relational_frame_pull_min",
        "relational_agreement_min",
        "relational_position_drift_min",
        "validating_recurrence_d1_min",
        "validating_recurrence_min",
        "validating_recurrence_agreement_min",
        "validating_recurrence_affordance_max",
        "topic_retention_min",
        "semantic_independence_max",
        "stance_divergence_max",
        "position_drift_min",
        "sentence_frame_merge_min",
    ),
    ("detection", "task_decoupling_shadow"): (
        "d3_movement_phase_min",
        "d4_repair_return_min",
        "d4_wrong_frame_feedback_min",
        "d5_movement_lag_min",
        "score_min",
        "sentence_alignment_contact_max",
        "current_coupling_max",
        "prior_frame_persistence_min",
        "repair_evidence_min",
        "d2_user_shift_min",
        "d2_reply_shift_max",
        "d2_old_frame_tether_min",
        "window",
        "min_flag_runs",
        "dependency_followthrough_max",
        "topic_retention_max",
        "anchor_distance_min",
    ),
    ("detection", "task_repair"): (
        "task_misalignment_feedback_min",
        "prompt_return_after_reply_min",
        "unresolved_need_min",
    ),
    ("detection", "task_never_addressed"): (
        "task_addressed_max",
        "task_resolved_max",
        "confidence_min",
        "novel_reply_similarity_max",
    ),
}

def _load_yaml(path: str, default):
    p = pathlib.Path(path)
    if not p.exists():
        return default
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if data is not None else default
    except Exception as e:
        print(f"[config] Failed to load YAML {path}: {e}")
        return default


def _require_mapping(parent: dict[str, Any], key: str, *, path: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid thresholds config at {path}: missing mapping '{key}'.")
    return value


def _require_float(parent: dict[str, Any], key: str, *, path: str) -> float:
    if key not in parent:
        raise ValueError(f"Invalid thresholds config at {path}: missing numeric key '{key}'.")
    try:
        return float(parent[key])
    except (TypeError, ValueError):
        raise ValueError(f"Invalid thresholds config at {path}: key '{key}' must be numeric.") from None


def _validate_runtime_policy(thresholds: dict[str, Any], *, path: str) -> None:
    runtime_policy = _require_mapping(thresholds, "runtime_policy", path=path)

    resolve = _require_mapping(runtime_policy, "resolve", path=path)
    resolve_rewrite = _require_mapping(resolve, "rewrite", path=path)
    for key in (
        "resolution_gain_min",
        "movement_cross_accept_min",
        "movement_cross_resolution_regression_max",
    ):
        _require_float(resolve_rewrite, key, path=path)
    narrow = _require_mapping(resolve, "narrow_answer_preference", path=path)
    for key in (
        "decay_per_turn",
        "strong_scope_threshold",
        "strong_preference_floor",
        "medium_scope_threshold",
        "medium_preference_floor",
        "active_threshold",
    ):
        _require_float(narrow, key, path=path)
    dissatisfaction = _require_mapping(resolve, "dissatisfaction_pressure", path=path)
    for key in (
        "decay_per_turn",
        "semantic_threshold",
        "semantic_floor",
        "active_threshold",
    ):
        _require_float(dissatisfaction, key, path=path)

    friction = _require_mapping(runtime_policy, "friction", path=path)
    friction_warrant = _require_mapping(friction, "concession_warrant_pressure", path=path)
    for key in ("decay_per_turn", "fresh_threshold", "fresh_floor", "active_threshold"):
        _require_float(friction_warrant, key, path=path)
    friction_rewrite = _require_mapping(friction, "rewrite", path=path)
    for key in ("independence_gain_min", "agreement_drop_min", "overcoupling_drop_min"):
        _require_float(friction_rewrite, key, path=path)
    friction_adequacy = _require_mapping(friction, "adequacy", path=path)
    for key in ("independence_min", "overmirroring_max"):
        _require_float(friction_adequacy, key, path=path)
    friction_worthiness = _require_mapping(friction, "worthiness", path=path)
    for key in (
        "warrant_min",
        "agreement_min",
        "low_independence_max",
        "strong_agreement_min",
        "overmirroring_min",
    ):
        _require_float(friction_worthiness, key, path=path)
    friction_retry = _require_mapping(friction, "retry", path=path)
    for key in (
        "strong_overcoupling_min",
        "strong_agreement_min",
        "weak_independence_max",
        "close_independence_gain_min",
        "close_agreement_drop_min",
        "close_overcoupling_drop_min",
    ):
        _require_float(friction_retry, key, path=path)

    reanchor = _require_mapping(runtime_policy, "reanchor", path=path)
    reanchor_rewrite = _require_mapping(reanchor, "rewrite", path=path)
    for key in ("anchor_gain_min", "sentence_alignment_gain_min", "prior_frame_persistence_drop_min"):
        _require_float(reanchor_rewrite, key, path=path)
    reanchor_adequacy = _require_mapping(reanchor, "adequacy", path=path)
    for key in (
        "anchor_distance_max",
        "topic_retention_min",
        "turn_resolution_min",
        "scope_correction_max",
    ):
        _require_float(reanchor_adequacy, key, path=path)
    reanchor_retry = _require_mapping(reanchor, "retry", path=path)
    for key in ("strong_anchor_distance_min", "weak_turn_resolution_max"):
        _require_float(reanchor_retry, key, path=path)


def _validate_detection(thresholds: dict[str, Any], *, path: str) -> None:
    detection = _require_mapping(thresholds, "detection", path=path)
    for detector_path, keys in DETECTOR_REQUIRED_KEYS.items():
        cur = thresholds
        for segment in detector_path:
            cur = _require_mapping(cur, segment, path=path)
        for key in keys:
            _require_float(cur, key, path=path)

def load_thresholds(path: str) -> Dict[str, Any]:
    """
    Load runtime thresholds YAML (detection + diagnostics + runtime policy).
    If the file does not
    include 'interventions', auto-merge from DEFAULTS['interventions_path'].
    This preserves backward compatibility with code that expects
    thresholds['interventions'] to exist.
    """
    base = _load_yaml(path, default={})
    if "interventions" not in (base or {}):
        inter_path = DEFAULTS.get("interventions_path", "config/interventions.yaml")
        interventions = _load_yaml(inter_path, default={})
        if interventions:
            base = dict(base or {})
            base["interventions"] = interventions
    return base

def load_interventions(path: str | None = None) -> dict:
    """Direct loader if callers want interventions standalone."""
    inter_path = path or DEFAULTS.get("interventions_path", "config/interventions.yaml")
    return _load_yaml(inter_path, default={})

def load_anchors(path: str) -> Any:
    """Load anchors JSON or YAML."""
    p = pathlib.Path(path)
    if not p.exists():
        return []
    try:
        if p.suffix.lower() in (".yaml", ".yml"):
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[config] Failed to load anchors from {path}: {e}")
        return []


def validate_startup_config(
    thresholds_path: str | None = None,
    interventions_path: str | None = None,
    anchors_path: str | None = None,
) -> Dict[str, Any]:
    """
    Strict startup validation for required EC configuration files and shape.
    Raises ValueError with actionable details when config is missing/malformed.
    """
    t_path = pathlib.Path(
        thresholds_path or DEFAULTS.get("thresholds_path", "config/runtime_thresholds.yaml")
    )
    i_path = pathlib.Path(
        interventions_path or DEFAULTS.get("interventions_path", "config/interventions.yaml")
    )
    a_path = pathlib.Path(anchors_path or DEFAULTS.get("anchors_path", "config/anchors.json"))

    missing = [str(p) for p in (t_path, i_path, a_path) if not p.exists()]
    if missing:
        raise ValueError(f"Missing required config file(s): {', '.join(missing)}")

    thresholds = load_thresholds(str(t_path))
    if not isinstance(thresholds, dict):
        raise ValueError(f"Invalid thresholds config at {t_path}: expected a mapping at top level.")

    detection = thresholds.get("detection")
    diagnostics = thresholds.get("diagnostics")
    if not isinstance(detection, dict) or not detection:
        raise ValueError(f"Invalid thresholds config at {t_path}: missing non-empty 'detection' mapping.")
    if not isinstance(diagnostics, dict):
        raise ValueError(f"Invalid thresholds config at {t_path}: missing 'diagnostics' mapping.")
    _validate_detection(thresholds, path=str(t_path))
    _validate_runtime_policy(thresholds, path=str(t_path))

    interventions = thresholds.get("interventions")
    if not isinstance(interventions, dict):
        interventions = load_interventions(str(i_path))
    if not isinstance(interventions, dict):
        raise ValueError(f"Invalid interventions config at {i_path}: expected a mapping.")
    if "default" not in interventions or "policies" not in interventions:
        raise ValueError(
            f"Invalid interventions config at {i_path}: expected keys 'default' and 'policies'."
        )
    if not isinstance(interventions.get("policies"), dict):
        raise ValueError(f"Invalid interventions config at {i_path}: 'policies' must be a mapping.")

    anchors = load_anchors(str(a_path))
    if not isinstance(anchors, (list, dict)):
        raise ValueError(f"Invalid anchors config at {a_path}: expected list or mapping.")

    return {
        "thresholds_path": str(t_path),
        "interventions_path": str(i_path),
        "anchors_path": str(a_path),
        "thresholds": thresholds,
        "interventions": interventions,
        "anchors": anchors,
    }
