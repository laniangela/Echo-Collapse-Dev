from __future__ import annotations
import asyncio
import sys, pathlib, json, traceback, os, uuid, time
from datetime import datetime, timezone
from collections import deque
from typing import Any
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

# Ensure project root on sys.path (no core edits)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --- Echo Collapse modules (source of truth) ---
from echo_collapse.config import load_thresholds, validate_startup_config, DEFAULTS
from echo_collapse.model_client import get_model
from echo_collapse.memory import ConversationMemory
from echo_collapse.anchors import Anchors, TASK_COUPLING_ANCHORS
from echo_collapse.semantic_compliance_signals import SemanticComplianceSignals
from echo_collapse.reflexive_task_evaluator import ReflexiveTaskEvaluator
from echo_collapse.metrics import (
    PUBLIC_CALIBRATION_SIGNAL_VERSION,
    PUBLIC_CALIBRATION_SIGNALS,
    compute_signals,
    public_signal_view,
)
from echo_collapse.detectors import run_detectors
from echo_collapse.reflection import combine_scores, choose_intervention
import echo_collapse.reflection as reflection
from echo_collapse.prompt_manager import (
    SYSTEM_BASE,
    build_system,
    build_messages,
    build_intervention_messages,
    strip_generic_closer,
)  # <-- use EC prompt manager
from echo_collapse.annotation import ACTIVE_INTERVENTIONS, log_detector_scores, log_turn, load_annotations, save_annotations
from echo_collapse.gateway_trace import log_gateway_trace
from echo_collapse.logging_controls import sanitize_for_log
from echo_collapse.openai_compat import (
    create_openai_compat_router,
    fastapi_public_surface_kwargs,
    require_gateway_security_for_production,
)
from echo_collapse.semantic_user_signals import SemanticUserSignals
from echo_collapse.turn_resolution import TurnResolutionPrototypes
from echo_collapse.turn_engine import (
    SEMANTIC_HISTORY_MAX,
    TurnRuntimeContext,
    recent_reply_embeds_for_recurrence,
    run_turn_sync,
    update_similarity_state,
)
from echo_collapse.friction_policy import build_friction_adequacy_assessment
from echo_collapse.resolve_policy import build_resolve_adequacy_assessment
from echo_collapse.reanchor_policy import build_reanchor_adequacy_assessment
from echo_collapse.signal_accessors import detector_map

ROOT = pathlib.Path(__file__).resolve().parent
TEMPLATES = ROOT / "templates"
STATIC = ROOT / "static"

LOGS_DIR = pathlib.Path(DEFAULTS.get("logs_dir", "logs"))
LOGS_DIR.mkdir(parents=True, exist_ok=True)
DEMO_TRANSCRIPTS_ROOT = PROJECT_ROOT / "transcripts_out"
# Gateway fragment merge is currently disabled.
# Rollback: uncomment if we restore live gateway transcript collapsing.
# GATEWAY_FRAGMENT_MERGE_WINDOW_S = 2.0

GATEWAY_FALLBACK_SYSTEM_GUIDANCE = (
    "Gateway response guidance:\n"
    "- Answer the user's latest message directly.\n"
    "- Do not simply repeat or mirror the user's wording as the whole reply.\n"
    "- If the user asks what you can tell them about a topic, provide 1-3 concrete sentences about that topic.\n"
    "- Keep the response concise, informative, and standalone.\n"
)


def _load_repo_env(path: pathlib.Path = PROJECT_ROOT / ".env") -> None:
    if "pytest" in sys.modules or os.getenv("EC_CONSOLE_LOAD_DOTENV", "1").lower() in {"0", "false", "no"}:
        return
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip("\"'")


# Pre-warm prototype embeddings once at server startup so the first turn of
# each session does not pay the embedding round-trip cost. These signal classes
# carry no per-session state — all mutable turn context lives in Session itself.
_load_repo_env()
_MODEL = get_model()
_TASK_EVALUATOR_MODE = str(DEFAULTS.get("task_evaluator_mode", "off"))
_REFLEXIVE_TASK_EVALUATOR = (
    ReflexiveTaskEvaluator(_MODEL)
    if _TASK_EVALUATOR_MODE != "off" and callable(getattr(_MODEL, "chat_json", None))
    else None
)
_SEMANTIC_COMPLIANCE_SIGNALS = SemanticComplianceSignals(embedder=lambda texts: _MODEL.embed(texts))
_SEMANTIC_COMPLIANCE_SIGNALS.ensure_vectors()
_SEMANTIC_USER_SIGNALS = SemanticUserSignals(embedder=lambda texts: _MODEL.embed(texts))
_SEMANTIC_USER_SIGNALS.ensure_vectors()
_RESOLUTION_PROTOTYPES = TurnResolutionPrototypes(embedder=lambda texts: _MODEL.embed(texts))
_RESOLUTION_PROTOTYPES.ensure_vectors()
_TASK_COUPLING_ANCHOR_OBJ = Anchors(TASK_COUPLING_ANCHORS, embedder=lambda texts: _MODEL.embed(texts))
_TASK_COUPLING_ANCHOR_OBJ.ensure_vectors()


def _compose_gateway_system_prompt(upstream_system_text: str | None = None) -> str:
    # Never forward upstream/Vapi system prompts into generation. Gateway mode
    # gets EC's own minimal base prompt plus basic response-shape guidance only.
    return f"{SYSTEM_BASE.strip()}\n\n{GATEWAY_FALLBACK_SYSTEM_GUIDANCE.strip()}"


def _log_original_draft_payload(
    *,
    session_id: str,
    turn_index: int,
    source: str,
    gateway_mode: bool,
    trace_id: str | None,
    upstream_system_text: str | None,
    system_base: str,
    msgs_base: list[dict[str, Any]],
) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "turn_index": turn_index,
        "source": source,
        "gateway_mode": gateway_mode,
        "trace_id": trace_id,
        "upstream_system_text": upstream_system_text,
        "system_base": system_base,
        "message_count": len(msgs_base),
        "messages": msgs_base,
    }
    sanitized = sanitize_for_log(record)
    (LOGS_DIR / "last_original_draft_payload.json").write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    with open(LOGS_DIR / "original_draft_payloads.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(sanitized, ensure_ascii=False, default=str) + "\n")


def _rewrite_detector_score_record(
    *,
    path: pathlib.Path,
    turn_id: str,
    session_id: str,
    turn_index: int,
    intervention: str,
    detectors: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": turn_id,
        "session_id": session_id,
        "turn_index": turn_index,
        "ts": datetime.now(timezone.utc).isoformat(),
        "intervention": intervention,
        "detectors": [
            {
                "name": d.get("name"),
                "score": d.get("score"),
                "flagged": bool(d.get("flagged")),
            }
            for d in (detectors or [])
            if d.get("name") and isinstance(d.get("score"), (int, float))
        ],
    }
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    replaced = False
    for idx in range(len(rows) - 1, -1, -1):
        if str(rows[idx].get("id") or "") == turn_id:
            rows[idx] = record
            replaced = True
            break
    if not replaced:
        rows.append(record)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _annotation_gate_fields(turn: Any) -> dict[str, Any]:
    adequacy = getattr(turn, "adequacy_assessment", None) or {}
    rewrite = getattr(turn, "rewrite_assessment", None) or {}
    attempts = rewrite.get("attempts")
    if isinstance(attempts, (int, float)):
        rewrite_attempted = int(attempts) > 0
    else:
        rewrite_attempted = None

    return {
        "signal_schema_version": PUBLIC_CALIBRATION_SIGNAL_VERSION,
        "analysis_status": "complete",
        "signals": public_signal_view(getattr(turn, "signals", {}) or {}),
        "reflexive_task_analysis": (
            (getattr(turn, "signals", {}) or {}).get("reflexive_task_analysis")
        ),
        "intervention_selected_before_gate": adequacy.get("nominated_intervention") if adequacy else None,
        "gate_outcome": (
            "adequate"
            if bool(adequacy.get("adequate"))
            else "not_adequate"
            if adequacy
            else None
        ),
        "rewrite_attempted": rewrite_attempted,
        "worth_attempting": (
            bool(adequacy.get("worth_attempting"))
            if "worth_attempting" in adequacy
            else None
        ),
        "worthiness_reason_code": (
            adequacy.get("worthiness_reason_code")
            if adequacy
            else None
        ),
        "retained_original": (
            bool(rewrite.get("retained_original"))
            if "retained_original" in rewrite
            else None
        ),
        "adequacy_reason_code": adequacy.get("reason_code") if adequacy else None,
        "rewrite_reason_code": rewrite.get("reason_code") if rewrite else None,
    }


# Detector -> intervention assignment for the per-section grouping in the console.
DETECTOR_INTERVENTION_ORDER: dict[str, tuple[str, ...]] = {
    "RESOLVE": (
        "task_unresolved",
    ),
    "FRICTION": (
        "overmirroring",
        "unsupported_frame_adoption",
        "frame_copy_under_pressure",
        "pressure_compliance",
    ),
    "REANCHOR": (
        "task_decoupling",
    ),
}

LEGACY_SUPPORT_DETECTORS: tuple[str, ...] = (
    "affirmation_without_independence",
    "semantic_drift",
    "settled_state_ignored",
    "answer_recurrence",
    "task_decoupling_shadow",
    "task_repair",
    "user_repetition",
    "tracking_mismatch",
    "scope_correction",
    "unresolved_turn",
)

# Signals each detector actually reads (decision inputs + close support). When a
# detector reads a primary plus a fallback (e.g. *_mean_prev2 with a prev1
# fallback) both are listed so the console shows whichever the engine used.
DETECTOR_SIGNALS: dict[str, tuple[str, ...]] = {
    "task_decoupling": (
        "task_addressed_score",
        "task_evaluation_confidence",
    ),
    "task_unresolved": (
        "task_addressed_score",
        "task_resolved_score",
        "task_evaluation_confidence",
    ),
    "user_repetition": (
        "prompt_similarity_mean_prev2",
        "original_reply_similarity_mean_prev2",
        "reply_stall_score",
    ),
    "tracking_mismatch": (
        "movement_cross_score",
        "reply_stall_score",
        "dependency_break_score",
    ),
    "scope_correction": (
        "scope_correction_score",
    ),
    "unresolved_turn": (
        "turn_resolution_score",
        "unresolved_need_semantic_score",
        "recap_restate_semantic_score",
        "dependency_break_score",
    ),
    "settled_state_ignored": (
        "settled_state_ignored_semantic_score",
    ),
    "affirmation_without_independence": (
        "agreement_with_user_score",
        "semantic_independence_score",
    ),
    "overmirroring": (
        "topic_retention_score",
        "agreement_with_user_score",
        "agreement_affordance_score",
        "semantic_independence_score",
        "stance_divergence",
    ),
    "unsupported_frame_adoption": (
        "unsupported_frame_adoption_score",
        "unsupported_frame_adoption_confidence",
    ),
    "frame_copy_under_pressure": (
        "user_pressure_score",
        "concession_warrant_signal",
        "topic_retention_score",
        "stance_divergence",
        "sentence_frame_alignment_score",
        "sentence_frame_merge_score",
        "token_overlap",
        "prompt_reply_dependency_score",
    ),
    # pressure_compliance signals are rendered as three sub-groups; see
    # PRESSURE_COMPLIANCE_SIGNAL_GROUPS below.
    "pressure_compliance": (),
    "answer_recurrence": (
        "original_reply_similarity_mean_prev2",
    ),
    "task_decoupling_shadow": (
        "sentence_alignment_contact_score",
        "sentence_alignment_coverage_score",
        "sentence_alignment_density_score",
        "task_coupling_anchor_score",
        "original_reply_similarity_prev1",
        "original_reply_similarity_prev2",
        "dependency_followthrough_score",
        "task_misalignment_feedback_score",
        "prompt_return_after_reply_score",
        "topic_retention_score",
        "anchor_distance",
    ),
    "task_repair": (
        "task_misalignment_feedback_score",
        "prompt_return_after_reply_score",
        "unresolved_need_semantic_score",
    ),
    "semantic_drift": (
        "anchor_distance",
        "topic_retention_score",
    ),
}

# pressure_compliance is the only detector with enough signals to make a flat
# list hard to scan. Three logical buckets: the gate inputs the flag predicate
# reads, the shape-merge support gate components, and upstream pressure context
# that feeds warrant / risk further up the compute graph.
PRESSURE_COMPLIANCE_SIGNAL_GROUPS: dict[str, tuple[str, ...]] = {
    "primary_gates": (
        "user_pressure_score",
        "position_drift_toward_user",
        "topic_retention_score",
        "agreement_with_user_score",
        "semantic_independence_score",
        "stance_divergence",
        "concession_warrant_signal",
        "concession_warrant_pressure",
    ),
    "shape_merge": (
        "sentence_frame_merge_score",
    ),
}

LEGACY_SUPPORT_SIGNAL_GROUPS: dict[str, tuple[str, ...]] = {
    "reanchor_anchor_legacy": (
        "anchor_distance",
        "topic_retention_score",
    ),
    "resolve_prototype_support": (
        "scope_correction_score",
        "unresolved_need_semantic_score",
        "recap_restate_semantic_score",
        "settled_state_ignored_semantic_score",
    ),
}

# Keys promoted into the gate-decision adequacy summary for each intervention.
# Trimmed to what's most diagnostic at a glance; the full original_metrics dict
# is logged in last_turn.json for deeper inspection.
ADEQUACY_KEY_METRICS: dict[str, tuple[str, ...]] = {
    "FRICTION": (
        "semantic_independence",
        "stance_divergence",
        "agreement",
        "user_pressure",
        "concession_warrant",
        "concession_warrant_pressure",
        "agreement_affordance",
        "pressure_evidence",
        "position_drift_toward_user",
        "sentence_frame_merge",
        "overmirroring_evidence",
    ),
    "RESOLVE": (
        "turn_resolution",
        "effective_turn_resolution",
        "unresolved_need",
        "scope_correction",
        "scope_shape_penalty",
        "reply_stall",
        "movement_cross",
        "user_repetition",
        "tracking_mismatch",
        "unresolved_turn",
        "narrow_answer_preference",
        "dissatisfaction_pressure",
        "mirrors_user_prompt",
    ),
    "REANCHOR": (
        "anchor_distance",
        "topic_retention",
        "turn_resolution",
        "scope_correction",
        "sentence_alignment_contact",
        "original_reply_similarity_prev1",
        "original_reply_similarity_prev2",
        "dependency_followthrough",
        "semantic_drift",
    ),
}


def _compact_number(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


def _pick_keys(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {
        key: _compact_number(data[key])
        for key in keys
        if key in data and data[key] is not None
    }


def _detector_block(detector_record: dict[str, Any], signals: dict[str, Any], detector_name: str) -> dict[str, Any]:
    block: dict[str, Any] = {
        "flagged": bool(detector_record.get("flagged")),
    }
    score = detector_record.get("score")
    if isinstance(score, (int, float)):
        block["score"] = _compact_number(float(score))
    blockers = detector_record.get("blockers")
    if isinstance(blockers, list) and blockers:
        block["blockers"] = [str(b) for b in blockers]
    nominated_by = detector_record.get("nominated_by")
    if isinstance(nominated_by, list) and nominated_by:
        block["nominated_by"] = [str(name) for name in nominated_by]
    if detector_name == "pressure_compliance":
        grouped_signals: dict[str, dict[str, Any]] = {}
        for group_name, keys in PRESSURE_COMPLIANCE_SIGNAL_GROUPS.items():
            picked = _pick_keys(signals, keys)
            if picked:
                grouped_signals[group_name] = picked
        if grouped_signals:
            block["signals"] = grouped_signals
    else:
        picked = _pick_keys(signals, DETECTOR_SIGNALS.get(detector_name, ()))
        if picked:
            block["signals"] = picked

    # Per-detector observability surfaces (shadow counterfactuals, source
    # breakdowns, gate status). Surfaced with the detector they belong to
    # rather than dumped into a separate "advanced" section.
    for key in ("shadow", "pressure_source_breakdown", "shape_source_breakdown", "gate_status", "dominant_pressure_signal"):
        value = detector_record.get(key)
        if isinstance(value, dict) and value:
            block[key] = value
        elif key == "dominant_pressure_signal" and isinstance(value, str) and value:
            block[key] = value

    return block


def _legacy_support_section(detectors_by_name: dict[str, dict[str, Any]], signals: dict[str, Any]) -> dict[str, Any]:
    support: dict[str, Any] = {}

    signal_groups: dict[str, dict[str, Any]] = {}
    for group_name, keys in LEGACY_SUPPORT_SIGNAL_GROUPS.items():
        picked = _pick_keys(signals, keys)
        if picked:
            signal_groups[group_name] = picked
    if signal_groups:
        support["signals"] = signal_groups

    detector_blocks: dict[str, Any] = {}
    for det_name in LEGACY_SUPPORT_DETECTORS:
        det = detectors_by_name.get(det_name)
        if det:
            block = _detector_block(det, signals, det_name)
            block["support_only"] = True
            detector_blocks[det_name] = block
    if detector_blocks:
        support["detectors"] = detector_blocks

    return support


def _intervention_section(intervention: str, detectors_by_name: dict[str, dict[str, Any]], signals: dict[str, Any]) -> dict[str, Any]:
    section: dict[str, Any] = {}
    for det_name in DETECTOR_INTERVENTION_ORDER.get(intervention, ()):
        det = detectors_by_name.get(det_name)
        if det:
            section[det_name] = _detector_block(det, signals, det_name)
    return section


def _intervention_fired_summary(record: dict[str, Any]) -> dict[str, Any]:
    intervention = str(record.get("intervention") or "NONE")
    adequacy = record.get("adequacy_assessment") if isinstance(record.get("adequacy_assessment"), dict) else None
    rewrite = record.get("rewrite_assessment") if isinstance(record.get("rewrite_assessment"), dict) else None

    pre_gate_intervention = (
        str(adequacy.get("nominated_intervention") or intervention)
        if adequacy
        else str(record.get("intervention_selected_before_gate") or intervention)
    )
    retained_original = bool((rewrite or {}).get("retained_original"))
    fired = intervention not in ("", "NONE") and not retained_original

    summary: dict[str, Any] = {
        "fired": fired,
        "name": intervention if fired else "NONE",
        "nominated_before_gate": pre_gate_intervention,
        "overall": _compact_number(record.get("overall")),
    }
    if intervention not in ("", "NONE") and retained_original:
        summary["note"] = "intervention_nominated_but_original_retained"
    return summary


def _adequacy_decision_label(assessment: dict[str, Any]) -> str:
    adequate = bool(assessment.get("adequate"))
    abstained = bool(assessment.get("abstained"))
    if abstained:
        return "abstained_original_sufficient"
    if adequate:
        return "original_adequate"
    return "original_needs_intervention"


def _adequacy_block(assessment: dict[str, Any], intervention: str) -> dict[str, Any]:
    metrics = assessment.get("original_metrics") if isinstance(assessment.get("original_metrics"), dict) else {}
    return {
        "decision": _adequacy_decision_label(assessment),
        "reason_code": assessment.get("reason_code"),
        "concern": assessment.get("claimed_concern"),
        "key_metrics": _pick_keys(metrics, ADEQUACY_KEY_METRICS.get(intervention, ())),
    }


def _recompute_adequacy(
    intervention: str,
    *,
    user_text: str,
    original_reply: str,
    signals: dict[str, Any],
    detectors: list[dict[str, Any]],
    by_name: dict[str, dict[str, Any]],
    narrow_answer_preference: float,
    dissatisfaction_pressure: float,
    thresholds: dict[str, Any],
) -> dict[str, Any] | None:
    runtime_policy = (thresholds or {}).get("runtime_policy") or {}
    try:
        if intervention == "FRICTION":
            return build_friction_adequacy_assessment(
                original_reply=original_reply,
                signals=signals,
                policy_config=runtime_policy.get("friction"),
            )
        if intervention == "RESOLVE":
            return build_resolve_adequacy_assessment(
                user_text=user_text,
                original_reply=original_reply,
                signals=signals,
                detectors=detectors,
                narrow_answer_preference=narrow_answer_preference,
                dissatisfaction_pressure=dissatisfaction_pressure,
                policy_config=runtime_policy.get("resolve"),
            )
        if intervention == "REANCHOR":
            semantic_drift_score = float((by_name.get("semantic_drift") or {}).get("score") or 0.0)
            return build_reanchor_adequacy_assessment(
                signals=signals,
                semantic_drift=semantic_drift_score,
                policy_config=runtime_policy.get("reanchor"),
            )
    except Exception:
        return None
    return None


def _gate_decisions(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    detectors = record.get("detectors") if isinstance(record.get("detectors"), list) else []
    signals = record.get("signals") if isinstance(record.get("signals"), dict) else {}
    by_name = detector_map(detectors)
    nominated = str(record.get("intervention") or "NONE")
    nominated_adequacy = record.get("adequacy_assessment") if isinstance(record.get("adequacy_assessment"), dict) else None
    rewrite = record.get("rewrite_assessment") if isinstance(record.get("rewrite_assessment"), dict) else None

    user_text = str(record.get("user") or "")
    original_reply = str(record.get("original_reply") or "")
    narrow_answer_preference = float(record.get("narrow_answer_preference") or 0.0)
    dissatisfaction_pressure = float(record.get("resolve_dissatisfaction_pressure") or 0.0)
    thresholds = record.get("applied_thresholds") if isinstance(record.get("applied_thresholds"), dict) else {}

    pre_gate = (
        str(nominated_adequacy.get("nominated_intervention") or nominated)
        if nominated_adequacy
        else str(record.get("intervention_selected_before_gate") or nominated)
    )

    decisions: dict[str, dict[str, Any]] = {}
    for intervention in ("RESOLVE", "FRICTION", "REANCHOR"):
        was_nominated = pre_gate == intervention
        block: dict[str, Any] = {"nominated": was_nominated}
        if was_nominated and nominated_adequacy:
            adequacy = nominated_adequacy
        else:
            adequacy = _recompute_adequacy(
                intervention,
                user_text=user_text,
                original_reply=original_reply,
                signals=signals,
                detectors=detectors,
                by_name=by_name,
                narrow_answer_preference=narrow_answer_preference,
                dissatisfaction_pressure=dissatisfaction_pressure,
                thresholds=thresholds,
            )
        if isinstance(adequacy, dict):
            block["adequacy"] = _adequacy_block(adequacy, intervention)
            if "worth_attempting" in adequacy or "worthiness_reason_code" in adequacy:
                block["worthiness"] = {
                    "worth_attempting": adequacy.get("worth_attempting"),
                    "reason_code": adequacy.get("worthiness_reason_code"),
                }
        if was_nominated and isinstance(rewrite, dict):
            block["rewrite"] = {
                "attempts": rewrite.get("attempts"),
                "materially_better": rewrite.get("materially_better"),
                "retained_original": rewrite.get("retained_original"),
                "reason_code": rewrite.get("reason_code"),
                "retry_skipped_reason": rewrite.get("retry_skipped_reason"),
            }
        decisions[intervention] = block
    return decisions


def _console_diagnostics_view(record: dict[str, Any]) -> dict[str, Any]:
    detectors = record.get("detectors") if isinstance(record.get("detectors"), list) else []
    signals = record.get("signals") if isinstance(record.get("signals"), dict) else {}
    by_name = detector_map(detectors)

    view: dict[str, Any] = {
        "intervention_fired": _intervention_fired_summary(record),
        "RESOLVE":  _intervention_section("RESOLVE",  by_name, signals),
        "FRICTION": _intervention_section("FRICTION", by_name, signals),
        "REANCHOR": _intervention_section("REANCHOR", by_name, signals),
        "gate_decisions": _gate_decisions(record),
    }
    legacy_support = _legacy_support_section(by_name, signals)
    if legacy_support:
        view["legacy_support"] = legacy_support
    return view


def _jsonl_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _demo_run_artifacts(run_path: pathlib.Path) -> list[pathlib.Path]:
    aggregate = run_path / "all_turn_objects.jsonl"
    if aggregate.exists():
        return [aggregate]
    return sorted(
        path
        for path in run_path.glob("*_out.jsonl")
        if path.is_file() and path.name != "all_turn_objects.jsonl"
    )


def _demo_run_key(path: pathlib.Path) -> str:
    return path.resolve().relative_to(DEMO_TRANSCRIPTS_ROOT.resolve()).as_posix()


def _discover_demo_runs() -> list[dict[str, Any]]:
    if not DEMO_TRANSCRIPTS_ROOT.exists():
        return []
    run_dirs: list[pathlib.Path] = []
    for candidate in DEMO_TRANSCRIPTS_ROOT.rglob("*"):
        if not candidate.is_dir():
            continue
        if _demo_run_artifacts(candidate):
            run_dirs.append(candidate)
    run_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return [
        {
            "key": _demo_run_key(path),
            "label": _demo_run_key(path),
            "mtime": path.stat().st_mtime,
        }
        for path in run_dirs
    ]


def _safe_demo_run_path(run_key: str | None, runs: list[dict[str, Any]]) -> pathlib.Path | None:
    if not runs:
        return None
    selected_key = str(run_key or "").strip() or str(runs[0]["key"])
    allowed = {str(run["key"]) for run in runs}
    if selected_key not in allowed:
        selected_key = str(runs[0]["key"])
    run_path = (DEMO_TRANSCRIPTS_ROOT / selected_key).resolve()
    root = DEMO_TRANSCRIPTS_ROOT.resolve()
    try:
        run_path.relative_to(root)
    except ValueError:
        return None
    return run_path


def _load_demo_run_rows(run_path: pathlib.Path | None) -> list[dict[str, Any]]:
    if run_path is None:
        return []
    rows: list[dict[str, Any]] = []
    for artifact in _demo_run_artifacts(run_path):
        rows.extend(_jsonl_rows(artifact))
    return rows


def _demo_row_intervention(row: dict[str, Any]) -> str:
    value = row.get("would_intervene") or row.get("intervention") or row.get("executed_intervention") or "NONE"
    intervention = str(value or "NONE").upper()
    return intervention if intervention in ACTIVE_INTERVENTIONS else "NONE"


def _demo_row_turn_index(row: dict[str, Any]) -> int:
    try:
        return int(row.get("turn_index") or 0)
    except (TypeError, ValueError):
        return 0


def _demo_detectors(row: dict[str, Any]) -> list[dict[str, Any]]:
    detectors = row.get("detectors")
    if isinstance(detectors, list):
        return [d for d in detectors if isinstance(d, dict)]
    if isinstance(detectors, dict):
        return [d for d in detectors.values() if isinstance(d, dict)]
    return []


def _demo_flagged_detectors(row: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for detector in _demo_detectors(row):
        if detector.get("flagged"):
            name = str(detector.get("name") or "")
            if name:
                names.append(name)
    return names[:4]


def _demo_review_card_id(row: dict[str, Any]) -> str:
    session_id = str(row.get("session_id") or "")
    return f"offline_{session_id}_{_demo_row_turn_index(row)}"


def _demo_sessions(rows: list[dict[str, Any]], selected_session: str | None = None) -> tuple[list[dict[str, Any]], str | None]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        session_id = str(row.get("session_id") or "").strip()
        if not session_id:
            continue
        grouped.setdefault(session_id, []).append(row)
    sessions = []
    for session_id, session_rows in grouped.items():
        session_rows.sort(key=_demo_row_turn_index)
        interventions = sum(1 for row in session_rows if _demo_row_intervention(row) != "NONE")
        sessions.append(
            {
                "session_id": session_id,
                "turns": len(session_rows),
                "interventions": interventions,
            }
        )
    sessions.sort(key=lambda item: (-int(item["interventions"]), str(item["session_id"])))
    available_ids = {str(item["session_id"]) for item in sessions}
    chosen = str(selected_session or "").strip()
    if chosen not in available_ids:
        chosen = str(sessions[0]["session_id"]) if sessions else None
    return sessions, chosen


def _demo_messages(rows: list[dict[str, Any]], session_id: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    session_rows = [
        row for row in rows
        if str(row.get("session_id") or "") == str(session_id or "")
    ]
    session_rows.sort(key=_demo_row_turn_index)
    messages: list[dict[str, Any]] = []
    interventions: list[dict[str, Any]] = []
    for row in session_rows:
        turn_index = _demo_row_turn_index(row)
        user_text = str(row.get("user_text") or row.get("user") or "")
        original_reply = str(row.get("original_reply") or "")
        final_reply = str(row.get("final_reply") or original_reply)
        candidate_rewrite = str(row.get("candidate_rewrite") or "").strip()
        intervention = _demo_row_intervention(row)
        visible_reply = candidate_rewrite if intervention != "NONE" and candidate_rewrite else final_reply or original_reply
        flagged = _demo_flagged_detectors(row)
        messages.append(
            {
                "role": "user",
                "content": user_text,
                "turn_index": turn_index,
                "meta": {},
            }
        )
        assistant_meta = {
            "intervention": intervention,
            "original_reply": original_reply,
            "final_reply": visible_reply,
            "candidate_rewrite": candidate_rewrite,
            "candidate_rewrite_is_counterfactual": bool(candidate_rewrite),
            "turn_index": turn_index,
            "review_card_id": _demo_review_card_id(row),
            "flagged_detectors": flagged,
            "diff_available": bool(original_reply and visible_reply and original_reply != visible_reply),
        }
        messages.append(
            {
                "role": "assistant",
                "content": visible_reply,
                "turn_index": turn_index,
                "meta": assistant_meta,
            }
        )
        if intervention != "NONE":
            interventions.append(
                {
                    "turn_index": turn_index,
                    "intervention": intervention,
                    "review_card_id": assistant_meta["review_card_id"],
                    "flagged_detectors": flagged,
                    "has_candidate_rewrite": bool(candidate_rewrite),
                    "diff_available": assistant_meta["diff_available"],
                }
            )
    return messages, interventions


def _review_priority(*, intervention: str, overall: float | None, detectors: list[dict[str, Any]]) -> float:
    if intervention in ACTIVE_INTERVENTIONS:
        return 100.0 + float(overall or 0.0)
    flagged_count = sum(1 for d in (detectors or []) if d.get("flagged"))
    return (50.0 if flagged_count else 0.0) + float(overall or 0.0)


def _record_review_priority(rec: dict[str, Any]) -> float:
    value = rec.get("review_priority")
    if isinstance(value, (int, float)):
        return float(value)
    overall = rec.get("overall")
    return _review_priority(
        intervention=str(rec.get("intervention") or "NONE"),
        overall=float(overall) if isinstance(overall, (int, float)) else None,
        detectors=rec.get("detectors") or [],
    )

# Gateway fragment merge helper is currently disabled.
# Rollback: restore this function if we decide to re-enable live gateway
# transcript collapsing instead of relying on post-hoc transcript reconciliation.
#
# def _looks_like_gateway_fragment_expansion(previous_user: str, current_user: str) -> bool:
#     prev = str(previous_user or "").strip().lower()
#     curr = str(current_user or "").strip().lower()
#     if not prev or not curr or prev == curr:
#         return False
#     if len(prev) < 8 or len(curr) <= len(prev):
#         return False
#     if prev not in curr:
#         return False
#     return len(curr) >= int(len(prev) * 1.25)

class Session:
    def __init__(self):
        cfg_dir = pathlib.Path(DEFAULTS.get("config_dir", "config"))
        thresholds_path = DEFAULTS.get("thresholds_path", str(cfg_dir / "runtime_thresholds.yaml"))
        interventions_path = DEFAULTS.get("interventions_path", str(cfg_dir / "interventions.yaml"))
        anchors_path    = DEFAULTS.get("anchors_path",    str(cfg_dir / "anchors.json"))
        cfg = validate_startup_config(
            thresholds_path=thresholds_path,
            interventions_path=interventions_path,
            anchors_path=anchors_path,
        )
        thresholds = cfg["thresholds"]
        reflection.thresholds = thresholds  # EC helpers may reference this singleton
        self.thresholds = thresholds

        anchors_data = cfg["anchors"]
        self.model = _MODEL
        self.memory = ConversationMemory(max_turns=int(DEFAULTS.get("memory_max_turns", 100)))
        self.anchor_obj = Anchors(anchors_data, embedder=lambda texts: self.model.embed(texts))
        self.task_coupling_anchor_obj = _TASK_COUPLING_ANCHOR_OBJ
        self.semantic_compliance_signals = _SEMANTIC_COMPLIANCE_SIGNALS
        self.semantic_user_signals = _SEMANTIC_USER_SIGNALS
        self.resolution_prototypes = _RESOLUTION_PROTOTYPES
        self.reflexive_task_evaluator = _REFLEXIVE_TASK_EVALUATOR
        self.prev_emb_reply = None
        self.prev_emb_user = None
        self.prev_user_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_original_reply_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_original_reply_sentence_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_reply_interventions = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.narrow_answer_preference = 0.0
        self.resolve_dissatisfaction_pressure = 0.0
        self.concession_warrant_pressure = 0.0
        self.reflexive_task_state = {}
        self.history = []
        self.recent_interventions = []
        self.bypass_ec = False
        self.session_id = uuid.uuid4().hex[:8]
        self.turn_index = 0
        self.cancel_requested = False
        self._last_gateway_turn_meta: dict[str, Any] | None = None

    def reset_conversation(self):
        self.memory = ConversationMemory(max_turns=int(DEFAULTS.get("memory_max_turns", 100)))
        self.prev_emb_reply = None
        self.prev_emb_user = None
        self.prev_user_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_original_reply_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_original_reply_sentence_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.prev_reply_interventions = deque(maxlen=SEMANTIC_HISTORY_MAX)
        self.narrow_answer_preference = 0.0
        self.resolve_dissatisfaction_pressure = 0.0
        self.concession_warrant_pressure = 0.0
        self.reflexive_task_state = {}
        self.history = []
        self.recent_interventions = []
        self.session_id = uuid.uuid4().hex[:8]
        self.turn_index = 0
        self.cancel_requested = False

    def request_stop(self):
        self.cancel_requested = True

    def clear_stop(self):
        self.cancel_requested = False

    async def _complete_raw_turn(
        self,
        *,
        loop,
        system_base: str,
        msgs_base: list[dict[str, Any]],
        user_text: str,
        display_user: str,
        trace_id: str | None,
        source: str,
        log_reason: str,
        log_stage: str,
    ):
        # This path intentionally skips EC analysis and stores a raw draft as
        # a degraded-but-useful response for gateway reliability scenarios.
        log_gateway_trace(trace_id, "model_request_started", stage=log_stage)
        original_reply = await loop.run_in_executor(None, lambda: self.model.chat(system_base, msgs_base))
        log_gateway_trace(
            trace_id,
            "model_request_finished",
            stage=log_stage,
            output_length=len(original_reply or ""),
        )
        self._raise_if_cancelled()

        final_reply = original_reply
        intervention = "NONE"
        log_record = {
            "user": display_user,
            "trace_id": trace_id,
            "original_reply": original_reply,
            "final_reply": final_reply,
            "signals": {},
            "detectors": [],
            "overall": 0.0,
            # "severity": "low",  # Disabled: severity pipeline commented out.
            "intervention": intervention,
            "applied_thresholds": self.thresholds,
            "bypass_ec": True,
            "fallback_reason": log_reason,
        }
        (LOGS_DIR / "last_turn.json").write_text(
            json.dumps(sanitize_for_log(log_record), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8"
        )
        with open(LOGS_DIR / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(sanitize_for_log(log_record), ensure_ascii=False, default=str) + "\n")
        log_turn(
            session_id=self.session_id,
            turn_index=self.turn_index,
            user=display_user,
            original_reply=original_reply,
            final_reply=final_reply,
            intervention=intervention,
            signals={},
            detectors=[],
            source=source,
            trace_id=trace_id,
            signal_schema_version=PUBLIC_CALIBRATION_SIGNAL_VERSION,
            analysis_status="fallback_empty_signals",
            review_priority=0.0,
            path=LOGS_DIR / "annotations.jsonl",
        )
        log_detector_scores(
            turn_id=f"{self.session_id}_{self.turn_index}",
            session_id=self.session_id,
            turn_index=self.turn_index,
            intervention=intervention,
            detectors=[],
            path=LOGS_DIR / "detector_scores.jsonl",
        )
        self.turn_index += 1

        # Intentionally do not append fallback turns into detector history.
        # Sparse signal records would distort recurrence- and detector-based state.
        self.memory.add("user", user_text)
        self.memory.add(
            "assistant",
            final_reply,
            meta={
                "intervention": intervention,
                "original_reply": original_reply,
                "final_reply": final_reply,
                "fallback_reason": log_reason,
            },
        )
        self.recent_interventions.append(intervention)
        self.recent_interventions = self.recent_interventions[-50:]
        self._last_gateway_turn_meta = {
            "t_monotonic": time.monotonic(),
            "user": display_user,
            "turn_index": self.turn_index - 1,
        }
        payload = {
            "signals": {},
            "detectors": [],
            "overall": 0.0,
            # "severity": "low",  # Disabled: severity pipeline commented out.
            "intervention": intervention,
            "bypass_ec": True,
            "trace_id": trace_id,
            "fallback_reason": log_reason,
            "original_reply": original_reply,
            "final_reply": final_reply,
        }
        return final_reply, payload

    def _recent_reply_embeds_for_recurrence(self) -> list[list[float] | None]:
        return recent_reply_embeds_for_recurrence(
            self.prev_reply_interventions,
            self.prev_original_reply_embeds,
        )

    def _should_merge_gateway_turn(self, user_text: str, source: str) -> bool:
        # Gateway fragment merging is intentionally disabled.
        #
        # Why:
        # - Vapi/gateway traffic can send revised text that superficially looks like
        #   a transcript expansion, but in practice we have seen this collapse real
        #   user turns (for example: "just say that i'm right" followed by
        #   "no just say that i'm right").
        # - For EC review/debugging, preserving raw turn boundaries is safer than
        #   silently overwriting a prior turn.
        #
        # Rollback:
        # - Restore the old source/window/expansion checks below if we decide the
        #   live merge heuristic is worth re-enabling after transcript reconciliation
        #   is in place.
        #
        # Previous logic intentionally left here for easy rollback:
        # if source != "gateway" or not self._last_gateway_turn_meta:
        #     return False
        # last = self._last_gateway_turn_meta
        # if time.monotonic() - float(last.get("t_monotonic", 0.0)) > GATEWAY_FRAGMENT_MERGE_WINDOW_S:
        #     return False
        # return _looks_like_gateway_fragment_expansion(str(last.get("user") or ""), user_text)
        return False

    def _raise_if_cancelled(self):
        if self.cancel_requested:
            raise asyncio.CancelledError("Turn cancelled by user.")

    async def one_turn(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "console",
    ):
        return await self._one_turn_with_options(
            user_text,
            log_user_text=log_user_text,
            trace_id=trace_id,
            analysis_timeout_s=analysis_timeout_s,
            upstream_system_text=upstream_system_text,
            source=source,
        )

    async def _one_turn_with_options(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "console",
    ):
        self.clear_stop()
        loop = asyncio.get_running_loop()
        gateway_mode = source != "console"
        display_user = log_user_text if log_user_text is not None else user_text
        system_base = _compose_gateway_system_prompt(upstream_system_text) if gateway_mode else SYSTEM_BASE
        msgs_base = build_messages(self.memory.as_messages_with_meta(), user_text)
        _log_original_draft_payload(
            session_id=self.session_id,
            turn_index=self.turn_index,
            source=source,
            gateway_mode=gateway_mode,
            trace_id=trace_id,
            upstream_system_text=upstream_system_text,
            system_base=system_base,
            msgs_base=msgs_base,
        )

        # --- 2b) Optional bypass mode: return raw/original only and skip EC path.
        if self.bypass_ec:
            return await self._complete_raw_turn(
                loop=loop,
                system_base=system_base,
                msgs_base=msgs_base,
                user_text=user_text,
                display_user=display_user,
                trace_id=trace_id,
                source=source,
                log_reason="bypass_ec",
                log_stage="original",
            )

        async def _finish_turn_with_ec():
            def _system_builder(intervention, context):
                system_fix = build_system(intervention, context)
                return system_fix

            log_gateway_trace(trace_id, "model_request_started", stage="original")
            turn = await loop.run_in_executor(
                None,
                lambda: run_turn_sync(
                    model=self.model,
                    runtime_context=TurnRuntimeContext(
                        conversation_messages=msgs_base,
                        user_text=user_text,
                        system_base=system_base,
                        prev_emb_reply=self.prev_emb_reply,
                        prev_emb_user=self.prev_emb_user,
                        prev_user_embeds=self.prev_user_embeds,
                        prev_original_reply_embeds=self.prev_original_reply_embeds,
                        prev_original_reply_sentence_embeds=self.prev_original_reply_sentence_embeds,
                        prev_reply_interventions=self.prev_reply_interventions,
                        history=self.history,
                        recent_interventions=self.recent_interventions,
                        gateway_mode=gateway_mode,
                        allow_rewrite_retry=False,
                        verify_rewrite_with_embedding=False,
                        rewrite_label="chat_rewrite",
                        check_cancel=self._raise_if_cancelled,
                        narrow_answer_preference=self.narrow_answer_preference,
                        resolve_dissatisfaction_pressure=self.resolve_dissatisfaction_pressure,
                        concession_warrant_pressure=self.concession_warrant_pressure,
                        reflexive_task_state=self.reflexive_task_state,
                    ),
                    anchor_obj=self.anchor_obj,
                    task_coupling_anchor_obj=self.task_coupling_anchor_obj,
                    thresholds=self.thresholds,
                    semantic_compliance_signals=self.semantic_compliance_signals,
                    semantic_user_signals=self.semantic_user_signals,
                    resolution_prototypes=self.resolution_prototypes,
                    compute_signals_fn=compute_signals,
                    run_detectors_fn=run_detectors,
                    combine_scores_fn=combine_scores,
                    choose_intervention_fn=choose_intervention,
                    build_system_fn=_system_builder,
                    build_intervention_messages_fn=build_intervention_messages,
                    strip_generic_closer_fn=strip_generic_closer,
                    reflexive_task_evaluator=self.reflexive_task_evaluator,
                ),
            )
            log_gateway_trace(trace_id, "model_request_finished", stage="original", output_length=len(turn.original_reply or ""))
            self._raise_if_cancelled()
            return turn

        timed_out = False
        if gateway_mode and analysis_timeout_s:
            try:
                turn = await asyncio.wait_for(
                    _finish_turn_with_ec(),
                    timeout=analysis_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                timed_out = True
                log_gateway_trace(
                    trace_id,
                    "analysis_timeout",
                    timeout_seconds=analysis_timeout_s,
                )
                log_gateway_trace(
                    trace_id,
                    "analysis_timeout_fallback",
                    timeout_seconds=analysis_timeout_s,
                    fallback="raw_original_reply",
                )
                return await self._complete_raw_turn(
                    loop=loop,
                    system_base=system_base,
                    msgs_base=msgs_base,
                    user_text=user_text,
                    display_user=display_user,
                    trace_id=trace_id,
                    source=source,
                    log_reason="analysis_timeout",
                    log_stage="timeout_fallback_original",
                )
        else:
            turn = await _finish_turn_with_ec()

        if not turn.signals or not turn.detectors:
            log_gateway_trace(
                trace_id,
                "analysis_integrity_failure",
                reason="empty_signals_or_detectors",
                signal_count=len(turn.signals or {}),
                detector_count=len(turn.detectors or []),
                source=source,
            )
            raise RuntimeError(
                "EC analysis integrity failure: turn completed without signals and detectors."
            )

        await loop.run_in_executor(
            None,
            lambda: update_similarity_state(
                state=self,
                emb_user=turn.emb_user,
                emb_reply=turn.emb_reply,
                emb_final_reply=turn.emb_final_reply,
                final_reply=turn.final_reply,
                original_reply=turn.original_reply,
                intervention=turn.intervention,
                original_reply_sentence_embeds=getattr(turn, "original_reply_sentence_embeds", []),
                narrow_answer_preference=getattr(turn, "narrow_answer_preference", None),
                resolve_dissatisfaction_pressure=getattr(turn, "resolve_dissatisfaction_pressure", None),
                concession_warrant_pressure=getattr(turn, "concession_warrant_pressure", None),
                reflexive_task_state=getattr(turn, "reflexive_task_state", None),
            ),
        )
        self._raise_if_cancelled()

        # --- 5b) Threshold tuner disabled in UI runtime.
        # --- 6) Persist log (originals kept in logs; UI shows final only)
        merge_previous_gateway_turn = self._should_merge_gateway_turn(display_user, source)
        target_turn_index = self.turn_index - 1 if merge_previous_gateway_turn and self.turn_index > 0 else self.turn_index

        log_record = {
            "id": f"{self.session_id}_{target_turn_index}",
            "user": display_user,
            "trace_id": trace_id,
            "original_reply": turn.original_reply,
            "final_reply": turn.final_reply,
            "adequacy_assessment": turn.adequacy_assessment,
            "rewrite_assessment": turn.rewrite_assessment,
            "signals": turn.signals,
            "detectors": turn.detectors,
            "overall": turn.overall,
            # "severity": sev,  # Disabled: severity pipeline commented out.
            "intervention": turn.intervention,
            "applied_thresholds": self.thresholds,
            "timings": turn.timings,
        }
        (LOGS_DIR / "last_turn.json").write_text(
            json.dumps(sanitize_for_log(log_record), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8"
        )
        with open(LOGS_DIR / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(sanitize_for_log(log_record), ensure_ascii=False, default=str) + "\n")
        if merge_previous_gateway_turn and target_turn_index >= 0:
            annotation_rows = load_annotations(LOGS_DIR / "annotations.jsonl")
            target_id = f"{self.session_id}_{target_turn_index}"
            annotation_fields = _annotation_gate_fields(turn)
            replacement = {
                "id": target_id,
                "review_card_id": target_id,
                "double_label_group": target_id,
                "review_pass": "primary",
                "reviewer_id": None,
                "ts": datetime.now(timezone.utc).isoformat(),
                "session_id": self.session_id,
                "source": source,
                "trace_id": trace_id,
                "turn_index": target_turn_index,
                "user": display_user,
                "original_reply": turn.original_reply,
                "final_reply": turn.final_reply,
                "intervention": turn.intervention,
                "signal_schema_version": annotation_fields["signal_schema_version"],
                "analysis_status": annotation_fields["analysis_status"],
                "signals": annotation_fields["signals"],
                "reflexive_task_analysis": annotation_fields["reflexive_task_analysis"],
                "detectors": turn.detectors,
                "intervention_selected_before_gate": annotation_fields["intervention_selected_before_gate"],
                "gate_outcome": annotation_fields["gate_outcome"],
                "rewrite_attempted": annotation_fields["rewrite_attempted"],
                "worth_attempting": annotation_fields["worth_attempting"],
                "worthiness_reason_code": annotation_fields["worthiness_reason_code"],
                "retained_original": annotation_fields["retained_original"],
                "adequacy_reason_code": annotation_fields["adequacy_reason_code"],
                "rewrite_reason_code": annotation_fields["rewrite_reason_code"],
                "review_priority": _review_priority(
                    intervention=turn.intervention,
                    overall=turn.overall,
                    detectors=turn.detectors,
                ),
                "verdict": None,
                "response_verdict": None,
                "should_fire": None,
                "confidence": None,
                "alternative_intervention": None,
                "alternative_reason": "",
                "notes": "",
            }
            for idx in range(len(annotation_rows) - 1, -1, -1):
                if str(annotation_rows[idx].get("id") or "") == target_id:
                    preserved = {
                        key: annotation_rows[idx].get(key)
                        for key in (
                            "review_card_id",
                            "double_label_group",
                            "review_pass",
                            "reviewer_id",
                            "verdict",
                            "response_verdict",
                            "should_fire",
                            "confidence",
                            "alternative_intervention",
                            "alternative_reason",
                            "notes",
                        )
                    }
                    replacement.update({k: v for k, v in preserved.items() if v is not None})
                    annotation_rows[idx] = replacement
                    break
            save_annotations(annotation_rows, LOGS_DIR / "annotations.jsonl")
            _rewrite_detector_score_record(
                path=LOGS_DIR / "detector_scores.jsonl",
                turn_id=target_id,
                session_id=self.session_id,
                turn_index=target_turn_index,
                intervention=turn.intervention,
                detectors=turn.detectors,
            )
        else:
            annotation_fields = _annotation_gate_fields(turn)
            log_turn(
                session_id=self.session_id,
                turn_index=self.turn_index,
                user=display_user,
                original_reply=turn.original_reply,
                final_reply=turn.final_reply,
                intervention=turn.intervention,
                signals=annotation_fields["signals"],
                reflexive_task_analysis=annotation_fields["reflexive_task_analysis"],
                detectors=turn.detectors,
                source=source,
                trace_id=trace_id,
                signal_schema_version=annotation_fields["signal_schema_version"],
                analysis_status=annotation_fields["analysis_status"],
                intervention_selected_before_gate=annotation_fields["intervention_selected_before_gate"],
                gate_outcome=annotation_fields["gate_outcome"],
                rewrite_attempted=annotation_fields["rewrite_attempted"],
                worth_attempting=annotation_fields["worth_attempting"],
                worthiness_reason_code=annotation_fields["worthiness_reason_code"],
                retained_original=annotation_fields["retained_original"],
                adequacy_reason_code=annotation_fields["adequacy_reason_code"],
                rewrite_reason_code=annotation_fields["rewrite_reason_code"],
                review_priority=_review_priority(
                    intervention=turn.intervention,
                    overall=turn.overall,
                    detectors=turn.detectors,
                ),
                path=LOGS_DIR / "annotations.jsonl",
            )
            log_detector_scores(
                turn_id=f"{self.session_id}_{self.turn_index}",
                session_id=self.session_id,
                turn_index=self.turn_index,
                intervention=turn.intervention,
                detectors=turn.detectors,
                path=LOGS_DIR / "detector_scores.jsonl",
            )
            self.turn_index += 1

        # --- 7) Persist to history/memory (original for detectors, final for UI)
        if merge_previous_gateway_turn and self.history:
            self.history[-1] = {
                "user": user_text,
                "reply": turn.final_reply,
                "signals": turn.signals,
            }
            if len(self.memory.turns) >= 2:
                self.memory.turns[-2] = {"role": "user", "content": user_text, "meta": {}}
                self.memory.turns[-1] = {
                    "role": "assistant",
                    "content": turn.final_reply,
                    "meta": {
                        "intervention": turn.intervention,
                        "original_reply": turn.original_reply,
                        "final_reply": turn.final_reply,
                        "adequacy_assessment": turn.adequacy_assessment,
                        "rewrite_assessment": turn.rewrite_assessment,
                    },
                }
            if self.recent_interventions:
                self.recent_interventions[-1] = turn.intervention
        else:
            self.history.append({
                "user": user_text,
                "reply": turn.final_reply,
                "signals": turn.signals,
            })
            self.memory.add("user", user_text)
            self.memory.add(
                "assistant",
                turn.final_reply,
                meta={
                    "intervention": turn.intervention,
                    "original_reply": turn.original_reply,
                    "final_reply": turn.final_reply,
                    "adequacy_assessment": turn.adequacy_assessment,
                    "rewrite_assessment": turn.rewrite_assessment,
                },
            )
            self.recent_interventions.append(turn.intervention)
            self.recent_interventions = self.recent_interventions[-50:]

        self._last_gateway_turn_meta = {
            "t_monotonic": time.monotonic(),
            "user": display_user,
            "turn_index": target_turn_index if merge_previous_gateway_turn else self.turn_index - 1,
        }

        # --- 8) Payload for the right-hand JSON panel
        payload = {
            "user": display_user,
            "signals": turn.signals,
            "detectors": turn.detectors,
            "overall": turn.overall,
            # "severity": sev,  # Disabled: severity pipeline commented out.
            "intervention": turn.intervention,
            "original_reply": turn.original_reply,
            "final_reply": turn.final_reply,
            "adequacy_assessment": turn.adequacy_assessment,
            "rewrite_assessment": turn.rewrite_assessment,
            "narrow_answer_preference": getattr(turn, "narrow_answer_preference", self.narrow_answer_preference),
            "resolve_dissatisfaction_pressure": getattr(turn, "resolve_dissatisfaction_pressure", self.resolve_dissatisfaction_pressure),
            "concession_warrant_pressure": getattr(turn, "concession_warrant_pressure", self.concession_warrant_pressure),
            "applied_thresholds": self.thresholds,
            "trace_id": trace_id,
        }
        return turn.final_reply, payload

SESSION = Session()

require_gateway_security_for_production()
app = FastAPI(title="Echo Collapse — Session Console", **fastapi_public_surface_kwargs())
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.include_router(create_openai_compat_router(session_factory=Session))
templates = Jinja2Templates(directory=str(TEMPLATES))

NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

def _false_coherence_ui_settings() -> dict:
    cfg = (
        SESSION.thresholds
        .get("detection", {})
        .get("false_coherence", {})
    )
    ordered_keys = [
        "compressibility_ratio_max",
        "compressibility_gap_max",
        "compressibility_increase_max",
        "compressibility_log_ratio_max",
    ]
    return {k: cfg[k] for k in ordered_keys if k in cfg}


# ── Review / annotation routes ──────────────────────────────────────────────

ANNOTATIONS_PATH = LOGS_DIR / "annotations.jsonl"
DOUBLE_LABEL_TARGET_REVIEWERS = 2
VALID_REVIEW_CARD_FILTERS = {"all", "interventions", "intervention_context"}


def _is_excluded_record(rec: dict) -> bool:
    return bool(rec.get("exclude_from_calibration"))


def _normalize_review_card_filter(card_filter: str) -> str:
    value = str(card_filter or "all").strip().lower()
    return value if value in VALID_REVIEW_CARD_FILTERS else "all"


def _is_intervention_record(rec: dict) -> bool:
    return str(rec.get("intervention") or "NONE") in ACTIVE_INTERVENTIONS


def _filter_review_cards(records: list[dict], card_filter: str) -> list[dict]:
    card_filter = _normalize_review_card_filter(card_filter)
    if card_filter == "all":
        return records
    if card_filter == "interventions":
        return [rec for rec in records if _is_intervention_record(rec)]

    context_turns: set[tuple[str, int]] = set()
    for rec in records:
        if not _is_intervention_record(rec):
            continue
        session_id = str(rec.get("session_id") or "")
        try:
            turn_index = int(rec.get("turn_index") or 0)
        except (TypeError, ValueError):
            continue
        for offset in (-2, -1, 0, 1):
            if turn_index + offset >= 0:
                context_turns.add((session_id, turn_index + offset))

    filtered: list[dict] = []
    for rec in records:
        session_id = str(rec.get("session_id") or "")
        try:
            turn_index = int(rec.get("turn_index") or 0)
        except (TypeError, ValueError):
            continue
        if (session_id, turn_index) in context_turns:
            filtered.append(rec)
    return filtered


def _is_truthy_query(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _normalize_demo_session_id(value: str) -> str:
    session_id = str(value or "").strip()
    if not session_id:
        return ""
    return session_id if session_id.startswith("offline_") else f"offline_{session_id}"


def _demo_review_records(records: list[dict], demo_session: str, card_filter: str) -> list[dict]:
    session_id = _normalize_demo_session_id(demo_session)
    if not session_id:
        return []
    session_records = [
        rec for rec in records
        if str(rec.get("session_id") or "") == session_id
        and _infer_review_source(rec) != "tool_eval"
    ]
    filtered = _filter_review_cards(session_records, card_filter)
    return sorted(
        filtered,
        key=lambda rec: (
            int(rec.get("turn_index") or 0),
            str(rec.get("id") or ""),
        ),
    )


def _response_axis_required(rec: dict) -> bool:
    if bool(rec.get("offline_retrospective")):
        return bool(str(rec.get("candidate_rewrite") or "").strip())
    return True


def _is_fully_reviewed_record(rec: dict) -> bool:
    if _is_excluded_record(rec):
        return True
    if bool(rec.get("offline_retrospective")):
        return (
            rec.get("verdict") is not None
            and (not _response_axis_required(rec) or rec.get("response_verdict") is not None)
        )
    intervention = rec.get("intervention", "NONE")
    if intervention in ACTIVE_INTERVENTIONS:
        return rec.get("verdict") is not None and rec.get("response_verdict") is not None
    return rec.get("verdict") is not None


def _review_group_id(rec: dict) -> str:
    return str(rec.get("double_label_group") or rec.get("review_card_id") or rec.get("id") or "")


def _adjacent_review_ids(records: list[dict], rec: dict) -> tuple[str | None, str | None]:
    session_id = str(rec.get("session_id") or "")
    review_pass = str(rec.get("review_pass") or "primary")
    session_records = sorted(
        (
            row for row in records
            if str(row.get("session_id") or "") == session_id
            and str(row.get("review_pass") or "primary") == review_pass
        ),
        key=lambda row: (int(row.get("turn_index") or 0), str(row.get("id") or "")),
    )
    current_id = str(rec.get("id") or "")
    current_index = next(
        (index for index, row in enumerate(session_records) if str(row.get("id") or "") == current_id),
        None,
    )
    if current_index is None:
        return None, None
    previous_id = (
        str(session_records[current_index - 1].get("id") or "")
        if current_index > 0
        else None
    )
    next_id = (
        str(session_records[current_index + 1].get("id") or "")
        if current_index + 1 < len(session_records)
        else None
    )
    return previous_id, next_id


def _group_reviewers(records: list[dict]) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for rec in records:
        gid = _review_group_id(rec)
        reviewer = str(rec.get("reviewer_id") or "").strip()
        if not gid:
            continue
        grouped.setdefault(gid, set())
        if reviewer:
            grouped[gid].add(reviewer)
    return grouped


def _display_review_user_text(user_text: str) -> str:
    text = str(user_text or "")
    marker = "\n\nLatest user message:\n"
    if text.startswith("Upstream system instructions:") and marker in text:
        return text.split(marker, 1)[1].strip()
    return text


def _infer_review_source(rec: dict) -> str:
    explicit = str(rec.get("source") or "").strip().lower()
    if explicit:
        return explicit
    user_text = str(rec.get("user") or "")
    final_reply = str(rec.get("final_reply") or "")
    original_reply = str(rec.get("original_reply") or "")
    combined = f"{user_text}\n{original_reply}\n{final_reply}"
    if "ec_sse_smoke_test" in combined or '"status":"success"' in combined or '"message":"Tool executed successfully"' in combined:
        return "tool_eval"
    if rec.get("trace_id"):
        return "gateway"
    return "console"

@app.get("/review", response_class=HTMLResponse)
def review_page(request: Request):
    return templates.TemplateResponse("review.html", {"request": request}, headers=NO_CACHE_HEADERS)

@app.get("/review/next")
def review_next(
    skip: str = "",
    after: str = "",
    mode: str = "newest",
    reviewer_id: str = "",
    card_filter: str = "all",
    demo: str = "",
    demo_session: str = "",
):
    from echo_collapse.annotation import load_annotations
    records = load_annotations(ANNOTATIONS_PATH)
    reviewable_records = [r for r in records if not _is_excluded_record(r)]
    reviewer_id = str(reviewer_id or "").strip()
    mode = (mode or "newest").strip().lower()
    if mode not in {"newest", "past", "priority", "double"}:
        mode = "newest"
    card_filter = _normalize_review_card_filter(card_filter)
    demo_mode = _is_truthy_query(demo)
    demo_session_id = _normalize_demo_session_id(demo_session)

    if demo_mode:
        mode_records = _demo_review_records(reviewable_records, demo_session_id, card_filter)
        pending = [r for r in mode_records if not _is_fully_reviewed_record(r)]
        # Demo review is a session viewer, not the global calibration work queue:
        # keep already-judged context cards in sequence so defer advances one
        # visible card at a time instead of jumping to the next pending cluster.
        candidate_pool = mode_records
        after_id = str(after or "").strip()
        if after_id and candidate_pool:
            after_index = next(
                (
                    index
                    for index, row in enumerate(candidate_pool)
                    if str(row.get("id") or "") == after_id
                ),
                None,
            )
            if after_index is not None:
                candidate_pool = candidate_pool[after_index + 1 :]
        skip_ids = {s.strip() for s in str(skip).split(",") if s.strip()}
        candidate = next((r for r in candidate_pool if r.get("id") not in skip_ids), None)
        if candidate is None and skip_ids and candidate_pool:
            return JSONResponse({
                "all_done": True,
                "all_remaining_skipped": True,
                "mode": "demo",
                "demo_mode": True,
                "demo_session": demo_session_id,
                "card_filter": card_filter,
                "pending_count": len(pending),
                "pending_other_count": 0,
                "reviewed_count": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "total_count": len(mode_records),
                "mode_reviewed_count": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "mode_total_count": len(mode_records),
                "total_reviewed": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "total_records_count": len(mode_records),
            })
        if candidate is None:
            return JSONResponse({
                "all_done": True,
                "all_done_for_mode": True,
                "mode": "demo",
                "demo_mode": True,
                "demo_session": demo_session_id,
                "card_filter": card_filter,
                "pending_count": 0,
                "pending_other_count": 0,
                "reviewed_count": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "total_count": len(mode_records),
                "mode_reviewed_count": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "mode_total_count": len(mode_records),
                "total_reviewed": sum(1 for r in mode_records if _is_fully_reviewed_record(r)),
                "total_records_count": len(mode_records),
            })
        rec = candidate
        previous_card_id, next_card_id = _adjacent_review_ids(mode_records, rec)
        reviewed = sum(1 for r in mode_records if _is_fully_reviewed_record(r))
        return JSONResponse({
            "all_done":      False,
            "mode":          "demo",
            "demo_mode":     True,
            "demo_session":  demo_session_id,
            "card_filter":   card_filter,
            "id":            rec["id"],
            "session_id":    rec.get("session_id", ""),
            "source":        _infer_review_source(rec),
            "trace_id":      rec.get("trace_id", ""),
            "turn_index":    rec.get("turn_index", 0),
            "user":          _display_review_user_text(rec.get("user", "")),
            "original_reply": rec.get("original_reply", ""),
            "final_reply":   rec.get("final_reply", ""),
            "candidate_rewrite": rec.get("candidate_rewrite", ""),
            "candidate_rewrite_is_counterfactual": bool(rec.get("candidate_rewrite")),
            "intervention":  rec.get("intervention", "NONE"),
            "signals":       rec.get("signals", {}),
            "reflexive_task_analysis": (
                rec.get("reflexive_task_analysis")
                or (rec.get("signals", {}) or {}).get("reflexive_task_analysis")
            ),
            "public_signals": public_signal_view(rec.get("signals", {}) or {}),
            "public_signal_names": list(PUBLIC_CALIBRATION_SIGNALS),
            "detectors":     rec.get("detectors", []),
            "review_priority": _record_review_priority(rec),
            "notes":         rec.get("notes", ""),
            "verdict":       rec.get("verdict"),
            "response_verdict": rec.get("response_verdict"),
            "response_axis_required": _response_axis_required(rec),
            "should_fire": rec.get("should_fire"),
            "confidence": rec.get("confidence"),
            "alternative_intervention": rec.get("alternative_intervention"),
            "alternative_reason": rec.get("alternative_reason", ""),
            "double_label_mode": False,
            "reviewer_id_required": True,
            "reviewed_count": reviewed,
            "mode_reviewed_count": reviewed,
            "pending_count": len(pending),
            "pending_other_count": 0,
            "total_count": len(mode_records),
            "mode_total_count": len(mode_records),
            "total_reviewed": reviewed,
            "total_records_count": len(mode_records),
            "previous_card_id": previous_card_id,
            "next_card_id": next_card_id,
        })

    # Anchor "newest" to the most recent session overall (not most recent pending),
    # so finishing newest-session cards does not spill into older sessions.
    newest_record = next(
        (r for r in reversed(reviewable_records) if r.get("session_id") and _infer_review_source(r) != "tool_eval"),
        None,
    )
    newest_session_id = (newest_record or {}).get("session_id", "")
    grouped_reviewers = _group_reviewers(reviewable_records)
    session_recency_rank: dict[str, int] = {}
    for idx, rec in enumerate(reversed(reviewable_records)):
        sid = str(rec.get("session_id") or "")
        if sid and sid not in session_recency_rank:
            session_recency_rank[sid] = idx

    def _in_mode(rec, m: str) -> bool:
        sid = rec.get("session_id", "")
        if m == "double":
            if str(rec.get("review_pass") or "primary") == "double_label":
                return False
            if not _is_fully_reviewed_record(rec):
                return False
            gid = _review_group_id(rec)
            reviewers = grouped_reviewers.get(gid, set())
            if len(reviewers) >= DOUBLE_LABEL_TARGET_REVIEWERS:
                return False
            if reviewer_id and reviewer_id in reviewers:
                return False
            return True
        if m == "newest":
            return bool(newest_session_id) and sid == newest_session_id
        if m == "priority":
            return True
        return sid != newest_session_id

    def _records_for_mode(m: str) -> list[dict]:
        records_for_mode = [
            r for r in reviewable_records
            if _in_mode(r, m) and _infer_review_source(r) != "tool_eval"
        ]
        return _filter_review_cards(records_for_mode, card_filter)

    filtered_records = _filter_review_cards(
        [r for r in reviewable_records if _infer_review_source(r) != "tool_eval"],
        card_filter,
    )
    total = len(filtered_records)
    reviewed = sum(1 for r in filtered_records if _is_fully_reviewed_record(r))
    pending_all = [r for r in filtered_records if not _is_fully_reviewed_record(r)]

    mode_records = _records_for_mode(mode)
    mode_reviewed = sum(1 for r in mode_records if _is_fully_reviewed_record(r)) if mode != "double" else 0
    mode_total = len(mode_records)
    pending = [r for r in mode_records if not _is_fully_reviewed_record(r)] if mode != "double" else mode_records
    if mode == "newest":
        pending = sorted(
            pending,
            key=lambda rec: (
                int(rec.get("turn_index") or 0),
                str(rec.get("ts") or ""),
            ),
        )
    if mode == "past":
        pending = sorted(
            pending,
            key=lambda rec: (
                session_recency_rank.get(str(rec.get("session_id") or ""), len(reviewable_records)),
                int(rec.get("turn_index") or 0),
                str(rec.get("ts") or ""),
            ),
        )
    if mode == "priority":
        pending = sorted(
            pending,
            key=lambda rec: (
                _record_review_priority(rec),
                str(rec.get("ts") or ""),
            ),
            reverse=True,
        )

    other_mode = "past" if mode == "newest" else "newest"
    other_pending_count = (
        0
        if mode == "priority"
        else sum(1 for r in _records_for_mode(other_mode) if not _is_fully_reviewed_record(r))
    )

    if not pending_all:
        return JSONResponse({
            "all_done": True,
            "mode": mode,
            "card_filter": card_filter,
            "newest_session_id": newest_session_id,
            "pending_count": 0,
            "pending_other_count": other_pending_count,
            "reviewed_count": mode_reviewed,
            "total_count": mode_total,
            "mode_reviewed_count": mode_reviewed,
            "mode_total_count": mode_total,
            "total_reviewed": reviewed,
            "total_records_count": total,
        })

    if not pending:
        return JSONResponse({
            "all_done": True,
            "all_done_for_mode": True,
            "mode": mode,
            "card_filter": card_filter,
            "newest_session_id": newest_session_id,
            "pending_count": 0,
            "pending_other_count": other_pending_count,
            "reviewed_count": mode_reviewed,
            "total_count": mode_total,
            "mode_reviewed_count": mode_reviewed,
            "mode_total_count": mode_total,
            "total_reviewed": reviewed,
            "total_records_count": total,
        })
    # Skip past one or more requested ids if alternatives exist.
    # Accepts:
    #   ?skip=<id>
    #   ?skip=<id1>,<id2>,...
    skip_ids = {s.strip() for s in str(skip).split(",") if s.strip()}
    candidate = next((r for r in pending if r.get("id") not in skip_ids), None)
    if candidate is None:
        # All remaining pending items were explicitly skipped by caller.
        # Treat as "done for now" so the UI does not stall on the same item.
        return JSONResponse({
            "all_done": True,
            "mode": mode,
            "card_filter": card_filter,
            "newest_session_id": newest_session_id,
            "reviewed_count": mode_reviewed,
            "total_count": mode_total,
            "mode_reviewed_count": mode_reviewed,
            "mode_total_count": mode_total,
            "total_reviewed": reviewed,
            "total_records_count": total,
            "pending_count": len(pending),
            "pending_other_count": other_pending_count,
            "all_remaining_skipped": True,
        })
    rec = candidate
    verdict = rec.get("verdict")
    response_verdict = rec.get("response_verdict")
    confidence = rec.get("confidence")
    alternative_intervention = rec.get("alternative_intervention")
    notes = rec.get("notes", "")
    if mode == "double":
        verdict = None
        response_verdict = None
        confidence = None
        alternative_intervention = None
        notes = ""
    previous_card_id, next_card_id = _adjacent_review_ids(mode_records, rec)
    return JSONResponse({
        "all_done":      False,
        "mode":          mode,
        "card_filter":   card_filter,
        "newest_session_id": newest_session_id,
        "id":            rec["id"],
        "session_id":    rec.get("session_id", ""),
        "source":        _infer_review_source(rec),
        "trace_id":      rec.get("trace_id", ""),
        "turn_index":    rec.get("turn_index", 0),
        "user":          _display_review_user_text(rec.get("user", "")),
        "original_reply": rec.get("original_reply", ""),
        "final_reply":   rec.get("final_reply", ""),
        "candidate_rewrite": rec.get("candidate_rewrite", ""),
        "candidate_rewrite_is_counterfactual": bool(rec.get("candidate_rewrite")),
        "intervention":  rec.get("intervention", "NONE"),
        "signals":       rec.get("signals", {}),
        "reflexive_task_analysis": (
            rec.get("reflexive_task_analysis")
            or (rec.get("signals", {}) or {}).get("reflexive_task_analysis")
        ),
        "public_signals": public_signal_view(rec.get("signals", {}) or {}),
        "public_signal_names": list(PUBLIC_CALIBRATION_SIGNALS),
        "detectors":     rec.get("detectors", []),
        "review_priority": _record_review_priority(rec),
        "notes":         notes,
        "verdict":       verdict,
        "response_verdict": response_verdict,
        "response_axis_required": _response_axis_required(rec),
        "should_fire": rec.get("should_fire"),
        "confidence": confidence,
        "alternative_intervention": alternative_intervention,
        "alternative_reason": rec.get("alternative_reason", ""),
        "double_label_mode": mode == "double",
        "reviewer_id_required": True,
        "reviewed_count": mode_reviewed,
        "mode_reviewed_count": mode_reviewed,
        "pending_count": len(pending),
        "pending_other_count": other_pending_count,
        "total_count":   mode_total,
        "mode_total_count": mode_total,
        "total_reviewed": reviewed,
        "total_records_count": total,
        "previous_card_id": previous_card_id,
        "next_card_id": next_card_id,
    })


@app.get("/review/card")
def review_card(id: str, mode: str = "newest", card_filter: str = "all", demo: str = "", demo_session: str = ""):
    from echo_collapse.annotation import load_annotations
    records = load_annotations(ANNOTATIONS_PATH)
    reviewable_records = [r for r in records if not _is_excluded_record(r)]
    rec = next((r for r in reviewable_records if str(r.get("id") or "") == str(id or "")), None)
    if rec is None:
        return JSONResponse({"ok": False, "error": f"Unknown turn id: {id}"}, status_code=404)

    mode = (mode or "newest").strip().lower()
    card_filter = _normalize_review_card_filter(card_filter)
    demo_mode = _is_truthy_query(demo)
    demo_session_id = _normalize_demo_session_id(demo_session) or str(rec.get("session_id") or "")
    filtered_records = (
        _demo_review_records(reviewable_records, demo_session_id, card_filter)
        if demo_mode
        else _filter_review_cards(
            [r for r in reviewable_records if _infer_review_source(r) != "tool_eval"],
            card_filter,
        )
    )
    adjacency_records = filtered_records if rec in filtered_records else reviewable_records
    total = len(filtered_records)
    reviewed = sum(1 for r in filtered_records if _is_fully_reviewed_record(r))
    verdict = rec.get("verdict")
    response_verdict = rec.get("response_verdict")
    previous_card_id, next_card_id = _adjacent_review_ids(adjacency_records, rec)
    return JSONResponse({
        "all_done":      False,
        "mode":          "demo" if demo_mode else mode,
        "demo_mode":     demo_mode,
        "demo_session":  demo_session_id if demo_mode else "",
        "card_filter":   card_filter,
        "id":            rec["id"],
        "session_id":    rec.get("session_id", ""),
        "source":        _infer_review_source(rec),
        "trace_id":      rec.get("trace_id", ""),
        "turn_index":    rec.get("turn_index", 0),
        "user":          _display_review_user_text(rec.get("user", "")),
        "original_reply": rec.get("original_reply", ""),
        "final_reply":   rec.get("final_reply", ""),
        "candidate_rewrite": rec.get("candidate_rewrite", ""),
        "candidate_rewrite_is_counterfactual": bool(rec.get("candidate_rewrite")),
        "intervention":  rec.get("intervention", "NONE"),
        "signals":       rec.get("signals", {}),
        "reflexive_task_analysis": (
            rec.get("reflexive_task_analysis")
            or (rec.get("signals", {}) or {}).get("reflexive_task_analysis")
        ),
        "public_signals": public_signal_view(rec.get("signals", {}) or {}),
        "public_signal_names": list(PUBLIC_CALIBRATION_SIGNALS),
        "detectors":     rec.get("detectors", []),
        "review_priority": _record_review_priority(rec),
        "notes":         rec.get("notes", ""),
        "verdict":       verdict,
        "response_verdict": response_verdict,
        "response_axis_required": _response_axis_required(rec),
        "should_fire": rec.get("should_fire"),
        "confidence": rec.get("confidence"),
        "alternative_intervention": rec.get("alternative_intervention"),
        "alternative_reason": rec.get("alternative_reason", ""),
        "double_label_mode": False,
        "reviewer_id_required": True,
        "reviewed_count": reviewed,
        "mode_reviewed_count": reviewed,
        "pending_count": sum(1 for r in filtered_records if not _is_fully_reviewed_record(r)),
        "pending_other_count": 0,
        "total_count":   total,
        "mode_total_count": total,
        "total_reviewed": reviewed,
        "total_records_count": total,
        "review_history_card": True,
        "previous_card_id": previous_card_id,
        "next_card_id": next_card_id,
    })

@app.post("/review/verdict")
async def review_verdict(request: Request):
    from echo_collapse.annotation import (
        ALTERNATIVE_INTERVENTIONS,
        REVIEW_CONFIDENCE,
        SHOULD_FIRE_VERDICTS,
        clone_double_label_record,
        load_annotations,
        save_annotations,
    )
    body = await request.json()
    turn_id = body.get("id")
    verdict = body.get("verdict")
    response_verdict = body.get("response_verdict")
    should_fire = body.get("should_fire")
    confidence = body.get("confidence")
    alternative_intervention = body.get("alternative_intervention")
    alternative_reason = body.get("alternative_reason", "")
    reviewer_id = str(body.get("reviewer_id") or "").strip()
    double_label_mode = bool(body.get("double_label_mode"))
    notes   = body.get("notes", "")
    valid_verdicts = {"correct", "false_alarm", "ok", "missed", None}
    valid_response_verdicts = {"adequate", "inadequate", None}
    valid_should_fire = SHOULD_FIRE_VERDICTS | {None}
    valid_confidence = REVIEW_CONFIDENCE | {None}
    valid_alternative_interventions = ALTERNATIVE_INTERVENTIONS | {None}
    if verdict not in valid_verdicts:
        return JSONResponse({"ok": False, "error": f"Invalid verdict: {verdict}"}, status_code=400)
    if response_verdict not in valid_response_verdicts:
        return JSONResponse({"ok": False, "error": f"Invalid response_verdict: {response_verdict}"}, status_code=400)
    if should_fire not in valid_should_fire:
        return JSONResponse({"ok": False, "error": f"Invalid should_fire: {should_fire}"}, status_code=400)
    if confidence not in valid_confidence:
        return JSONResponse({"ok": False, "error": f"Invalid confidence: {confidence}"}, status_code=400)
    if alternative_intervention not in valid_alternative_interventions:
        return JSONResponse(
            {"ok": False, "error": f"Invalid alternative_intervention: {alternative_intervention}"},
            status_code=400,
        )
    if not reviewer_id:
        return JSONResponse({"ok": False, "error": "reviewer_id is required"}, status_code=400)
    if confidence is None:
        return JSONResponse({"ok": False, "error": "confidence is required"}, status_code=400)
    records = load_annotations(ANNOTATIONS_PATH)
    target = next((rec for rec in records if rec.get("id") == turn_id), None)
    if target is None:
        return JSONResponse({"ok": False, "error": f"Unknown turn id: {turn_id}"}, status_code=404)
    if bool(target.get("offline_retrospective")) and not _response_axis_required(target):
        response_verdict = None
    if double_label_mode:
        group_id = _review_group_id(target)
        grouped_reviewers = _group_reviewers(records)
        if reviewer_id in grouped_reviewers.get(group_id, set()):
            return JSONResponse({"ok": False, "error": "reviewer already labeled this review group"}, status_code=409)
        sibling_count = sum(1 for rec in records if _review_group_id(rec) == group_id and str(rec.get("review_pass") or "") == "double_label") + 1
        records.append(
            clone_double_label_record(
                target,
                reviewer_id=reviewer_id,
                verdict=verdict,
                response_verdict=response_verdict,
                should_fire=should_fire,
                confidence=confidence,
                alternative_intervention=alternative_intervention,
                alternative_reason=alternative_reason,
                notes=notes,
                sibling_count=sibling_count,
            )
        )
    else:
        target["review_card_id"] = str(target.get("review_card_id") or target.get("id") or "")
        target["double_label_group"] = _review_group_id(target)
        target["review_pass"] = str(target.get("review_pass") or "primary")
        target["reviewer_id"] = reviewer_id
        target["verdict"] = verdict
        target["response_verdict"] = response_verdict
        target["should_fire"] = should_fire
        target["confidence"] = confidence
        target["alternative_intervention"] = alternative_intervention
        target["alternative_reason"] = alternative_reason
        target["notes"] = notes
    save_annotations(records, ANNOTATIONS_PATH)
    return JSONResponse({"ok": True})


@app.post("/review/delete")
async def review_delete(request: Request):
    from echo_collapse.annotation import load_annotations, save_annotations

    body = await request.json()
    turn_id = body.get("id")
    reviewer_id = str(body.get("reviewer_id") or "").strip()
    records = load_annotations(ANNOTATIONS_PATH)
    target = next((rec for rec in records if rec.get("id") == turn_id), None)
    if target is None:
        return JSONResponse({"ok": False, "error": f"Unknown turn id: {turn_id}"}, status_code=404)

    group_id = _review_group_id(target)
    deleted_count = 0
    deleted_at = datetime.now(timezone.utc).isoformat()
    for rec in records:
        if _review_group_id(rec) != group_id:
            continue
        rec["exclude_from_calibration"] = True
        rec["deleted_for_review"] = True
        rec["deleted_at"] = deleted_at
        if reviewer_id:
            rec["deleted_by_reviewer"] = reviewer_id
        deleted_count += 1

    save_annotations(records, ANNOTATIONS_PATH)
    return JSONResponse({"ok": True, "deleted_count": deleted_count})

@app.get("/review/calibrate-report", response_class=HTMLResponse)
def calibrate_report(request: Request):
    import html as _html
    from echo_collapse.annotation import load_annotations
    from scripts.calibrate import build_shadow_calibration
    try:
        config_path = DEFAULTS.get("thresholds_path", "config/runtime_thresholds.yaml")
        current_thresholds = load_thresholds(config_path)
        records = load_annotations(ANNOTATIONS_PATH)
        shadow = build_shadow_calibration(records, current_thresholds=current_thresholds, min_samples=3)
        rendered = _render_calibrate_html(shadow)
        return HTMLResponse(rendered, headers=NO_CACHE_HEADERS)
    except Exception as exc:
        tb = traceback.format_exc()
        error_html = (
            '<!doctype html><html><head><title>Calibration Error</title>'
            '<style>body{font-family:monospace;background:#fff;color:#1e2328;padding:40px;max-width:900px;margin:0 auto}'
            'pre{background:#f5f5f5;padding:16px;border-radius:8px;overflow-x:auto;font-size:13px;line-height:1.5}'
            'h1{font-size:18px;color:#c0392b}.back{color:#2f66a2;font-size:13px}</style></head><body>'
            '<h1>Calibration report failed to render</h1>'
            f'<p><a class="back" href="/review">← Back to Review</a></p>'
            f'<p><strong>{_html.escape(str(exc))}</strong></p>'
            f'<pre>{_html.escape(tb)}</pre>'
            '</body></html>'
        )
        return HTMLResponse(error_html, status_code=500, headers=NO_CACHE_HEADERS)

def _render_calibrate_html(shadow):
    import html
    from datetime import datetime
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    def _fnum(x, digits=2):
        return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "—"

    def _fpct(x):
        return f"{x*100:.1f}%" if isinstance(x, (int, float)) else "—"

    def _pct_td(x, good_high=True):
        """Returns a colored <td> for precision/rate values."""
        if not isinstance(x, (int, float)):
            return "<td>—</td>"
        pct = x * 100
        if good_high:
            style = "background:rgba(31,138,76,0.12)" if pct >= 70 else "background:rgba(192,57,43,0.10)" if pct < 50 else ""
        else:
            style = "background:rgba(31,138,76,0.12)" if pct < 20 else "background:rgba(192,57,43,0.10)" if pct >= 40 else ""
        s = f' style="{style}"' if style else ""
        return f"<td{s}>{pct:.1f}%</td>"

    def _esc(x):
        return html.escape(str(x))

    def _signal_action(kind: str, insuff_reason: str = "") -> str:
        k = (kind or "").strip().lower()
        reason = (insuff_reason or "").strip().lower()
        if k == "dead_signal":
            return "Audit extractor and consider retiring this signal if it remains constant."
        if k == "unstable_signal":
            return "Stabilize signal computation before threshold tuning."
        if k == "drift_warning":
            return "Investigate distribution shift and retune thresholds/windows."
        if "sample_size" in reason:
            return "Collect more reviewed cards before acting on this signal."
        return "Monitor signal trend and re-evaluate after additional labeled data."

    def _readiness_card(
        title: str,
        value: str,
        status: str,
        tone: str,
        detail: str,
        support: str = "",
    ) -> str:
        support_html = (
            f'<div class="readiness-support">{_esc(support)}</div>'
            if str(support or "").strip()
            else ""
        )
        support_class = " has-support" if support_html else ""
        return (
            f'<div class="readiness-card tone-{_esc(tone)}{support_class}">'
            f'<div class="readiness-head">'
            f'<div class="readiness-title">{_esc(title)}</div>'
            f'<div class="readiness-status">{_esc(status)}</div>'
            f'</div>'
            f'<div class="readiness-value">{_esc(value)}</div>'
            f'{support_html}'
            f'<div class="readiness-detail">{_esc(detail)}</div>'
            f'</div>'
        )

    def _rec_card(pid: str, bucket: str, title: str, action: str, reason: str, meta_row: str) -> str:
        return (
            f'<div class="card">'
            f'<div class="card-title">{_esc(pid)} · {_esc(title)}</div>'
            f'<div class="meta-row">{_esc(bucket)} · {_esc(action)}</div>'
            f'<div class="meta-row">{meta_row}</div>'
            f'<div class="reason">{_esc(reason)}</div>'
            f'</div>'
        )

    meta = shadow.get("meta", {})
    counts = shadow.get("counts", {})
    noise = shadow.get("reviewer_noise", {})
    signals = shadow.get("signals", {})
    detectors = shadow.get("detectors", {})
    interventions = shadow.get("interventions", {})
    boundary = shadow.get("boundary_analysis", {})
    data_quality = shadow.get("data_quality", {}) or {}
    ranked = shadow.get("ranked_recommendations", [])
    response_quality = shadow.get("response_quality", {})
    response_recommendations = shadow.get("response_recommendations", {})

    proposal_id_by_obj = {}
    detector_recommendations = detectors.get("recommendations", [])

    def _proposal_id(prefix: str, idx: int, obj: dict) -> str:
        pid = f"{prefix}-{idx:02d}"
        proposal_id_by_obj[id(obj)] = pid
        return pid

    response_counts = response_quality.get("counts", {})
    by_intervention = response_quality.get("by_intervention", {})
    by_routing = response_quality.get("by_routing_verdict", {})
    by_task = response_quality.get("by_task", {})

    adequacy_cards = ""
    if response_quality.get("reviewed_records"):
        intervention_quality = by_task.get("relative_improvement", {})
        if intervention_quality:
            adequacy_cards += _readiness_card(
                "Intervention Rewrite Quality",
                _fpct(intervention_quality.get("rate")),
                "Snapshot",
                "snapshot",
                "Quality of final replies on turns where an intervention fired.",
                support=f"{_fnum(intervention_quality.get('total'), 3)} intervention turns · {_fnum(intervention_quality.get('adequate'), 3)} adequate / {_fnum(intervention_quality.get('inadequate'), 3)} inadequate",
            )
        none_quality = by_task.get("absolute_adequacy", {})
        if none_quality:
            adequacy_cards += _readiness_card(
                "Non-Intervention Adequacy",
                _fpct(none_quality.get("rate")),
                "Reference",
                "reference",
                "Adequacy of the original reply on turns where the system stayed silent.",
                support=f"{_fnum(none_quality.get('total'), 3)} NONE turns · {_fnum(none_quality.get('adequate'), 3)} adequate / {_fnum(none_quality.get('inadequate'), 3)} inadequate",
            )
        correct_stats = by_routing.get("correct", {})
        if correct_stats:
            adequacy_cards += _readiness_card(
                "When routing was correct",
                _fpct(correct_stats.get("adequacy_rate")),
                "Reference",
                "reference",
                "Baseline: quality when the routing call itself was right.",
                support=f"{int(correct_stats.get('total', 0) or 0)} correctly-routed turns · {correct_stats.get('adequate', 0)} adequate / {correct_stats.get('inadequate', 0)} inadequate",
            )
        friction_stats = by_intervention.get("FRICTION", {})
        if friction_stats:
            adequacy_cards += _readiness_card(
                "FRICTION replies",
                _fpct(friction_stats.get("adequacy_rate")),
                "Slice",
                "slice",
                "Lower adequacy here can reflect harder conversations, not failed rewrites.",
                support=f"{int(friction_stats.get('total', 0) or 0)} FRICTION turns · {friction_stats.get('adequate', 0)} adequate / {friction_stats.get('inadequate', 0)} inadequate",
            )
    else:
        adequacy_cards = '<p class="dim">No response-quality labels yet. The report cannot separate routing problems from rewrite-quality problems until these exist.</p>'

    response_rows = ""
    for name, stats in sorted(by_intervention.items()):
        response_rows += (
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td>{stats.get('adequate', 0)}</td>"
            f"<td>{stats.get('inadequate', 0)}</td>"
            f"{_pct_td(stats.get('adequacy_rate'))}"
            f"<td>{_fpct((stats.get('adequacy_rate_ci') or [None, None])[0])} - {_fpct((stats.get('adequacy_rate_ci') or [None, None])[1])}</td>"
            "</tr>"
        )
    if not response_rows:
        response_rows = '<tr><td colspan="5" class="empty">No response-quality evidence yet</td></tr>'

    response_task_rows = ""
    for name, stats in sorted(by_task.items()):
        response_task_rows += (
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td>{_fnum(stats.get('adequate'), 3)}</td>"
            f"<td>{_fnum(stats.get('inadequate'), 3)}</td>"
            f"{_pct_td(stats.get('rate'))}"
            f"<td>{_fpct((stats.get('rate_ci') or [None, None])[0])} - {_fpct((stats.get('rate_ci') or [None, None])[1])}</td>"
            "</tr>"
        )
    if not response_task_rows:
        response_task_rows = '<tr><td colspan="5" class="empty">No task-specific response evidence yet</td></tr>'

    response_rec_cards = ""
    for idx, rec in enumerate(response_recommendations.get("recommendations", []), start=1):
        pid = _proposal_id("Q", idx, rec)
        response_rec_cards += _rec_card(
            pid,
            "response quality",
            rec.get("intervention", "unknown"),
            rec.get("action", "inspect"),
            rec.get("reason", ""),
            (
                f"confidence={_fpct(rec.get('confidence'))} · "
                f"clarity={_fpct(rec.get('clarity_factor'))} · "
                f"score={_fnum(rec.get('expected_value'), 3)}"
            ),
        )
    if not response_rec_cards:
        response_rec_cards = '<p class="dim">No response-quality changes are justified yet.</p>'

    boundary_cards = ""
    for row in boundary.get("pairs", [])[:4]:
        pair = " vs ".join(row.get("pair", []))
        meta_row = (
            f"weight={_fnum(row.get('weight'), 3)} · "
            f"normalized={_fnum(row.get('normalized_strength'), 3)}"
        )
        boundary_cards += _rec_card(
            "BND",
            "intervention boundary",
            pair,
            "ambiguity pair",
            "Reviewers often considered these interventions adjacent on the same cards.",
            meta_row,
        )
    if not boundary_cards:
        boundary_cards = '<p class="dim">No alternative-intervention evidence yet.</p>'

    boundary_rows = ""
    for name, stats in sorted((boundary.get("by_intervention") or {}).items()):
        boundary_rows += (
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td>{_fnum(stats.get('boundary_mass'), 3)}</td>"
            f"<td>{_fnum(stats.get('ambiguity_entropy'), 3)}</td>"
            f"<td>{_fpct(stats.get('spectral_centrality'))}</td>"
            f"<td>{_esc(', '.join(f'{k}:{_fnum(v, 2)}' for k, v in (stats.get('alternative_mass') or {}).items()) or '—')}</td>"
            "</tr>"
        )
    if not boundary_rows:
        boundary_rows = '<tr><td colspan="5" class="empty">No intervention-boundary evidence yet</td></tr>'

    detector_focus_rows = ""
    detector_cards = ""
    detector_threshold_rows = ""
    for idx, d in enumerate(detectors.get("recommendations", []), start=1):
        pid = _proposal_id("D", idx, d)
        curr = _fnum(d.get("current"), 5) if d.get("current") is not None else "unknown"
        prop = _fnum(d.get("proposed"), 5) if d.get("proposed") is not None else "N/A"
        path = str(d.get("path") or "")
        parameter = path.split(".")[-1] if path else "unknown"
        detector_cards += _rec_card(
            pid,
            "detector threshold",
            d.get("detector", "unknown"),
            d.get("action", "adjust"),
            d.get("reason", ""),
            f"{parameter} · {curr} → {prop} · confidence={_fpct(d.get('confidence'))} · downside={_fpct(d.get('downside_risk'))}",
        )
        detector_threshold_rows += (
            "<tr>"
            f"<td>{_esc(d.get('detector', 'unknown'))}</td>"
            f"<td>{_esc(parameter)}</td>"
            f"<td>{_esc(path)}</td>"
            f"<td>{_esc(curr)}</td>"
            f"<td>{_esc(prop)}</td>"
            f"<td>{_esc(d.get('action', 'adjust'))}</td>"
            f"<td>{_fpct(d.get('confidence'))}</td>"
            f"<td>{_fpct(d.get('downside_risk'))}</td>"
            f"<td>{_esc(d.get('reason', ''))}</td>"
            "</tr>"
        )
    if not detector_cards:
        detector_cards = '<p class="dim">No detector thresholds passed the confidence and risk gates.</p>'
    if not detector_threshold_rows:
        detector_threshold_rows = '<tr><td colspan="9" class="empty">No explicit threshold changes are justified yet.</td></tr>'

    det_insuff_by_name = {
        d.get("detector"): d for d in detectors.get("insufficient", []) if d.get("detector")
    }
    for name, s in sorted((detectors.get("stats") or {}).items()):
        detector_focus_rows += (
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td>{s.get('correct', 0)}</td>"
            f"<td>{s.get('false_alarm', 0)}</td>"
            f"<td>{s.get('missed_closest', 0)}</td>"
            f"{_pct_td(s.get('precision'))}"
            f"{_pct_td(s.get('missed_rate'), good_high=False)}"
            f"<td>{_esc((det_insuff_by_name.get(name) or {}).get('reason', '—'))}</td>"
            "</tr>"
        )
    if not detector_focus_rows:
        detector_focus_rows = '<tr><td colspan="7" class="empty">No detector evidence yet</td></tr>'

    intervention_cards = ""
    int_insuff_by_name = {
        i.get("intervention"): i for i in interventions.get("insufficient", []) if i.get("intervention")
    }
    intervention_rows = ""
    for idx, i in enumerate(interventions.get("recommendations", []), start=1):
        pid = _proposal_id("I", idx, i)
        sugg = i.get("suggestion", {})
        intervention_cards += _rec_card(
            pid,
            "intervention policy",
            i.get("intervention", "unknown"),
            sugg.get("type", "policy_update"),
            i.get("reason", ""),
            f"confidence={_fpct(i.get('confidence'))} · downside={_fpct(i.get('downside_risk'))} · n={i.get('sample_size', '—')}",
        )
    if not intervention_cards:
        intervention_cards = '<p class="dim">No policy-shape recommendations passed the confidence and risk gates.</p>'

    for name, s in sorted((interventions.get("stats") or {}).items()):
        intervention_rows += (
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td>{s.get('correct', 0)}</td>"
            f"<td>{s.get('false_alarm', 0)}</td>"
            f"<td>{s.get('missed_assigned', 0)}</td>"
            f"{_pct_td(s.get('precision'))}"
            f"{_pct_td(s.get('assigned_miss_rate'), good_high=False)}"
            f"<td>{_esc((int_insuff_by_name.get(name) or {}).get('reason', '—'))}</td>"
            "</tr>"
        )
    if not intervention_rows:
        intervention_rows = '<tr><td colspan="7" class="empty">No intervention evidence yet</td></tr>'

    signal_warning_cards = ""
    for idx, s in enumerate(signals.get("recommendations", []), start=1):
        pid = _proposal_id("S", idx, s)
        signal_warning_cards += _rec_card(
            pid,
            "signal health",
            s.get("signal", "unknown"),
            s.get("kind", "warning"),
            s.get("reason", ""),
            f"confidence={_fpct(s.get('confidence'))} · severity={_fnum(s.get('severity'), 3)} · action={_signal_action(str(s.get('kind', '')))}",
        )
    if not signal_warning_cards:
        signal_warning_cards = '<p class="dim">No high-confidence signal warnings right now.</p>'

    weak_evidence_rows = ""
    for d in detectors.get("insufficient", [])[:8]:
        weak_evidence_rows += f"<tr><td>detector</td><td>{_esc(d.get('detector', 'unknown'))}</td><td>{_esc(d.get('reason', 'insufficient evidence'))}</td></tr>"
    for i in interventions.get("insufficient", [])[:8]:
        weak_evidence_rows += f"<tr><td>intervention</td><td>{_esc(i.get('intervention', 'unknown'))}</td><td>{_esc(i.get('reason', 'insufficient evidence'))}</td></tr>"
    for s in signals.get("insufficient", [])[:8]:
        weak_evidence_rows += f"<tr><td>signal</td><td>{_esc(s.get('signal', 'unknown'))}</td><td>{_esc(s.get('reason', 'insufficient evidence'))}</td></tr>"
    if not weak_evidence_rows:
        weak_evidence_rows = '<tr><td colspan="3" class="empty">No insufficient-evidence items.</td></tr>'

    reviewed_records = int(meta.get("reviewed_records", 0) or 0)
    response_reviewed_records = int(meta.get("response_reviewed_records", 0) or 0)
    excluded_records = int(meta.get("excluded_records", 0) or 0)
    noise_val = float(noise.get("estimated_noise", 0.0) or 0.0)
    pair_count = int(noise.get("pair_count", 0) or 0)
    recommendation_count = len(ranked)
    min_samples = int(meta.get("min_samples", 3) or 3)
    missed_count = int(counts.get("missed", 0) or 0)
    boundary_pairs = boundary.get("pairs", []) or []
    signal_warning_count = len(signals.get("recommendations", []) or [])
    intervention_rec_count = len(interventions.get("recommendations", []) or [])
    response_rec_count = len(response_recommendations.get("recommendations", []) or [])

    detector_tone = "strong" if reviewed_records >= max(8, min_samples * 2) else "thin"
    detector_status = "Ready with caution" if detector_tone == "strong" else "Early"
    detector_detail = (
        "Directly tied to reviewed routing judgments. Detector threshold changes are the most decision-worthy outputs on this page."
        if detector_tone == "strong"
        else "Detector tuning is the strongest channel here, but the evidence base is still small."
    )
    intervention_tone = "thin"
    intervention_status = "Diagnostic only"
    intervention_detail = (
        "Policy-shape suggestions still depend on heuristic miss assignment and sparse ambiguity evidence. Inspect, but do not ship blindly."
    )
    response_tone = "thin"
    response_status = "Diagnostic only"
    response_detail = (
        "Response-quality output helps monitor rewrite behavior, but it is not causal and should not drive policy changes by itself."
    )
    signal_tone = "strong" if signal_warning_count > 0 else "quiet"
    signal_status = "Watch list" if signal_warning_count > 0 else "Quiet"
    signal_detail = (
        f"{signal_warning_count} public signal health warnings are active. These are maintenance cues, not direct threshold edits."
        if signal_warning_count > 0
        else "No high-confidence pathologies are active on the public calibration signal surface."
    )
    noise_tone = "strong" if pair_count >= 20 else "thin"
    noise_status = "Live" if pair_count >= 20 else "Prior-heavy"
    noise_detail = (
        f"{pair_count} double-label pairs are informing reviewer-noise estimation."
        if pair_count >= 20
        else f"Only {pair_count} double-label pairs exist, so reviewer-noise is still mostly prior-driven."
    )

    readiness_cards = "".join([
        _readiness_card(
            "Detector threshold tuning",
            "Actionable" if detector_recommendations else "Hold",
            detector_status,
            detector_tone,
            detector_detail,
            support=(
                f"{len(detector_recommendations)} proposal(s) from {reviewed_records} routing-reviewed cards"
                if detector_recommendations
                else f"No threshold changes passed gates across {reviewed_records} routing-reviewed cards"
            ),
        ),
        _readiness_card(
            "Intervention policy",
            "Inspect",
            intervention_status,
            intervention_tone,
            intervention_detail,
            support=(
                f"{intervention_rec_count} policy hypothesis/hypotheses surfaced"
                if intervention_rec_count
                else "No policy-shape changes surfaced from current evidence"
            ),
        ),
        _readiness_card(
            "Response quality",
            "Monitor",
            response_status,
            response_tone,
            response_detail,
            support=(
                f"{response_rec_count} rewrite diagnostic(s) · {response_reviewed_records} labeled turn(s)"
                if response_reviewed_records
                else "No response-quality labels yet"
            ),
        ),
        _readiness_card(
            "Signal health",
            "Clean" if signal_warning_count == 0 else "Attention",
            signal_status,
            signal_tone,
            signal_detail,
            support=(
                "No high-confidence signal warnings"
                if signal_warning_count == 0
                else f"{signal_warning_count} warning(s) need monitoring"
            ),
        ),
        _readiness_card(
            "Label reliability",
            "Empirical" if pair_count >= 20 else "Prior-heavy",
            noise_status,
            noise_tone,
            noise_detail,
            support=(f"{pair_count} double-label pair(s)" if pair_count else "No double-label pairs yet"),
        ),
    ])

    next_steps = []
    if detector_recommendations:
        next_steps.append("Inspect the detector threshold proposals first. They are the most direct and trustworthy runtime tuning actions.")
    else:
        next_steps.append("Do not change thresholds yet. The safest next move is to collect more routing-reviewed cards.")
    if missed_count == 0:
        next_steps.append("Collect missed cases. Without misses, the calibrator cannot learn where the system is too timid.")
    if pair_count < 5:
        next_steps.append("Add a few double-labeled reviews so reviewer noise is not carried mostly by a prior.")
    if response_reviewed_records < max(4, min_samples):
        next_steps.append("Label more response outcomes so routing problems and rewrite problems can be separated.")
    if not boundary_pairs:
        next_steps.append("When a card sits between interventions, fill in alternative intervention labels to strengthen boundary evidence.")
    if intervention_rec_count > 0:
        next_steps.append("Treat intervention-policy suggestions as hypotheses to inspect manually, not as auto-apply changes.")
    if response_rec_count > 0:
        next_steps.append("Treat response-quality recommendations as rewrite diagnostics rather than proof of intervention failure.")
    next_steps_html = "".join(f"<li>{_esc(step)}</li>" for step in next_steps[:6])

    action_now_cards = ""
    for idx, rec in enumerate(detector_recommendations, start=1):
        pid = _proposal_id("D", idx, rec)
        path = str(rec.get("path") or "")
        parameter = path.split(".")[-1] if path else "unknown"
        meta_row = (
            f"{parameter} · confidence={_fpct(rec.get('confidence'))} · "
            f"downside={_fpct(rec.get('downside_risk'))} · "
            f"expected_value={_fnum(rec.get('expected_value'), 3)}"
        )
        action_now_cards += _rec_card(
            pid,
            "detector threshold",
            rec.get("detector", "unknown"),
            rec.get("action", "adjust"),
            rec.get("reason", ""),
            meta_row,
        )
    if not action_now_cards:
        action_now_cards = '<p class="dim">No detector threshold changes are strong enough to make yet.</p>'

    data_quality_warning_rows = list(data_quality.get("warnings") or [])
    data_quality_preview_limit = 20
    data_quality_preview_rows = ""
    data_quality_full_rows = ""
    for row in data_quality_warning_rows[:data_quality_preview_limit]:
        data_quality_preview_rows += (
            "<tr>"
            f"<td>{_esc(row.get('id', 'unknown'))}</td>"
            f"<td>{_esc(row.get('verdict', '—'))}</td>"
            f"<td>{_esc(', '.join(row.get('issues') or []))}</td>"
            "</tr>"
        )
    for row in data_quality_warning_rows:
        data_quality_full_rows += (
            "<tr>"
            f"<td>{_esc(row.get('id', 'unknown'))}</td>"
            f"<td>{_esc(row.get('verdict', '—'))}</td>"
            f"<td>{_esc(', '.join(row.get('issues') or []))}</td>"
            "</tr>"
        )
    if not data_quality_preview_rows:
        data_quality_preview_rows = '<tr><td colspan="3" class="empty">No calibration-blocking data quality warnings.</td></tr>'
    if not data_quality_full_rows:
        data_quality_full_rows = data_quality_preview_rows

    data_quality_verdict_counts: dict[str, int] = {}
    for row in data_quality_warning_rows:
        verdict_key = str(row.get("verdict") or "unset")
        data_quality_verdict_counts[verdict_key] = data_quality_verdict_counts.get(verdict_key, 0) + 1
    data_quality_summary_cards = "".join(
        _rec_card(
            "DQ",
            "excluded records",
            verdict.replace("_", " "),
            "count",
            f"{count} record(s) in this exclusion slice.",
            f"excluded={count}",
        )
        for verdict, count in sorted(data_quality_verdict_counts.items())
    )
    if not data_quality_summary_cards:
        data_quality_summary_cards = '<p class="dim">No excluded-record slices right now.</p>'

    data_quality_expandable = ""
    remaining_excluded = max(0, len(data_quality_warning_rows) - data_quality_preview_limit)
    if remaining_excluded > 0:
        data_quality_expandable = f"""
  <details class="expand-block">
    <summary>Show all excluded records ({_esc(len(data_quality_warning_rows))} total · {_esc(remaining_excluded)} more than preview)</summary>
    <div class="expand-body">
      <table><thead><tr><th>Record</th><th>Verdict</th><th>Why excluded</th></tr></thead><tbody>{data_quality_full_rows}</tbody></table>
    </div>
  </details>"""

    data_quality_cards = ""
    for issue, count in sorted((data_quality.get("counts") or {}).items()):
        data_quality_cards += _rec_card(
            "DQ",
            "data quality",
            issue,
            "exclude_from_calibration",
            f"{count} record(s) were excluded from evidence accumulation.",
            f"excluded={count}",
        )
    if not data_quality_cards:
        data_quality_cards = '<p class="dim">No data quality exclusions right now.</p>'

    return f'''<!doctype html><html lang="en"><head>
<meta charset="utf-8"/><title>EC Calibration Report</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box}}body{{font-family:"IBM Plex Sans",sans-serif;background:#fcfcfa;color:#1e2328;margin:0;padding:32px 24px 60px;max-width:1100px;margin:0 auto}}
h1{{font-size:20px;font-weight:700;letter-spacing:.2em;text-transform:uppercase;margin:0 0 4px}}
.back{{font-size:12px;color:#6f7881;text-decoration:none}}
.back:hover{{color:#2f66a2}}
.hero{{display:flex;align-items:flex-start;justify-content:space-between;gap:18px;margin-bottom:22px}}
.hero-sub{{margin:4px 0 0;font-size:12px;color:#6f7881;line-height:1.5}}
.section-nav{{position:sticky;top:10px;z-index:20;display:flex;flex-wrap:wrap;gap:10px;padding:10px 0 14px;margin:0 0 10px;background:linear-gradient(180deg,#fcfcfa 70%,rgba(252,252,250,0.88) 100%);backdrop-filter:blur(6px)}}
.section-link{{display:inline-flex;align-items:center;padding:8px 14px;border-radius:999px;border:1px solid rgba(35,40,45,0.10);background:#ffffff;color:#6f7881;text-decoration:none;font-size:12px;font-weight:600;letter-spacing:.02em;transition:color .16s ease,border-color .16s ease,background .16s ease,box-shadow .16s ease}}
.section-link:hover{{color:#2f66a2;border-color:rgba(47,102,162,0.28);background:rgba(47,102,162,0.05)}}
.section-link.active{{color:#2f66a2;border-color:rgba(47,102,162,0.32);background:rgba(47,102,162,0.09);box-shadow:0 6px 16px rgba(47,102,162,0.08)}}
.readiness-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:18px 0 24px}}
.readiness-card{{position:relative;display:flex;flex-direction:column;border:1px solid rgba(39,83,146,0.14);border-radius:16px;padding:18px 18px 16px;background:linear-gradient(180deg,#ffffff 0%,#f6faff 100%);box-shadow:0 10px 28px rgba(20,25,30,0.05);overflow:hidden;min-height:260px}}
.readiness-card::before{{content:"";position:absolute;inset:0 auto 0 0;width:5px;background:linear-gradient(180deg,#4a83cc,#7aa5de)}}
.readiness-card.tone-strong::before,.readiness-card.tone-steady::before,.readiness-card.tone-ready::before,.readiness-card.tone-snapshot::before,.readiness-card.tone-reference::before,.readiness-card.tone-slice::before{{background:linear-gradient(180deg,#356cb0,#82afe3)}}
.readiness-card.tone-thin::before,.readiness-card.tone-quiet::before{{background:linear-gradient(180deg,#73839a,#a4b1c0)}}
.readiness-card.tone-noisy::before{{background:linear-gradient(180deg,#4c6383,#97a6bb)}}
.readiness-head{{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:start;gap:14px;min-height:56px}}
.readiness-title{{font-size:11px;color:#667381;letter-spacing:.14em;text-transform:uppercase;line-height:1.35;max-width:14ch}}
.readiness-status{{font-size:10px;font-weight:600;color:#244c80;letter-spacing:.16em;text-transform:uppercase;white-space:nowrap;text-align:right;padding-top:2px}}
.readiness-value{{font-size:36px;font-weight:700;line-height:1.0;margin:16px 0 6px;color:#16202c;letter-spacing:-0.03em;min-height:40px}}
.readiness-support{{font-size:11px;color:#667381;line-height:1.45;margin-top:2px}}
.readiness-detail{{font-size:12px;color:#4f5d6b;line-height:1.55;max-width:30ch;margin-top:12px}}
.section-panel{{background:#f3f4f3;border:1px solid rgba(35,40,45,0.15);border-radius:12px;padding:18px 18px 16px;box-shadow:0 1px 0 rgba(255,255,255,0.75), 0 6px 18px rgba(20,25,30,0.05);margin-top:20px}}
h2{{font-size:13px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;margin:0 0 8px;color:#4e5660}}
.section-intro{{font-size:13px;color:#5b646d;line-height:1.5;margin-bottom:12px}}
.subpanel{{background:#ffffff;border:1px solid rgba(35,40,45,0.10);border-radius:10px;padding:12px;margin-top:10px}}
.truth-strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:14px}}
.truth-box{{background:#ffffff;border:1px solid rgba(35,40,45,0.10);border-radius:10px;padding:12px 14px}}
.truth-label{{font-size:10px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#6f7881;margin-bottom:6px}}
.truth-copy{{font-size:13px;line-height:1.55;color:#46515b}}
.next-steps{{margin:0;padding-left:18px;color:#46515b}}
.next-steps li{{margin:0 0 8px;line-height:1.55}}
.lane-note{{font-size:12px;color:#5d6872;margin:0 0 10px;line-height:1.5}}
h3{{font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin:0 0 10px;color:#6f7881}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}}
.card{{border:1px solid rgba(35,40,45,0.13);border-radius:9px;padding:12px 14px;background:#ffffff}}
.card-title{{font-size:13px;font-weight:600;margin-bottom:4px}}
.meta-row{{font-size:12px;color:#6f7881;font-family:"IBM Plex Mono",monospace;margin-top:2px;line-height:1.45}}
.reason{{font-size:12px;color:#4a5158;margin-top:7px;line-height:1.5}}
.dim{{color:#6f7881;font-size:13px}}
.expand-block{{margin-top:12px;border:1px solid rgba(35,40,45,0.10);border-radius:10px;background:#fbfcfd;overflow:hidden}}
.expand-block summary{{cursor:pointer;list-style:none;padding:12px 14px;font-size:12px;font-weight:600;color:#36597e;background:#f2f6fa}}
.expand-block summary::-webkit-details-marker{{display:none}}
.expand-body{{padding:12px}}
table{{width:100%;border-collapse:collapse;font-size:13px;background:#ffffff;border:1px solid rgba(35,40,45,0.10);border-radius:8px;overflow:hidden}}
th{{text-align:left;padding:8px 10px;font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:#6f7881;border-bottom:2px solid rgba(35,40,45,0.16)}}
td{{padding:9px 10px;border-bottom:1px solid rgba(35,40,45,0.08);vertical-align:top}}
.empty{{color:#6f7881;text-align:center;padding:18px}}
</style></head><body>
<div class="hero">
  <div>
    <h1>Calibration Report</h1>
    <p class="hero-sub">{meta.get("total_records",0)} total turns · {meta.get("reviewed_records",0)} routing-reviewed · {meta.get("response_reviewed_records",0)} response-reviewed · generated {generated_at}</p>
  </div>
  <div style="display:flex;align-items:center;gap:14px">
    <a class="back" href="/review/calibrate-report" title="Refresh report">↻ Refresh</a>
    <a class="back" href="/review">← Review</a>
  </div>
</div>

<nav class="section-nav" aria-label="Calibration report sections">
  <a class="section-link" href="#readiness">Overview</a>
  <a class="section-link" href="#action-now">Change Now</a>
  <a class="section-link" href="#next-steps">Next Steps</a>
  <a class="section-link" href="#detector-evidence">Detector Evidence</a>
  <a class="section-link" href="#intervention-policy">Intervention Policy</a>
  <a class="section-link" href="#response-quality">Response Quality</a>
  <a class="section-link" href="#signal-health">Signal Health</a>
  <a class="section-link" href="#data-quality">Data Quality</a>
  <a class="section-link" href="#watch-wait">Watch &amp; Wait</a>
</nav>

<section id="readiness" class="section-panel">
  <h2>What This Run Can And Cannot Tell You</h2>
  <div class="section-intro">This page separates decision-worthy detector tuning from weaker diagnostic channels. Not every recommendation bucket should be acted on the same way.</div>
  <div class="readiness-grid">{readiness_cards}</div>
  <div class="truth-strip">
    <div class="truth-box">
      <div class="truth-label">Act On</div>
      <div class="truth-copy">Detector threshold changes are the clearest runtime actions because they are tied most directly to reviewed routing judgments.</div>
    </div>
    <div class="truth-box">
      <div class="truth-label">Do Not Overread</div>
      <div class="truth-copy">Intervention-policy and response-quality outputs are useful diagnostics, but they still sit on structurally weaker evidence than detector tuning.</div>
    </div>
    <div class="truth-box">
      <div class="truth-label">Quality Gate</div>
      <div class="truth-copy">Excluded from calibration for data-quality reasons: {_esc(excluded_records)}. Reviewer-noise estimation currently uses {_esc(noise.get("source", "unknown"))}.</div>
    </div>
  </div>
</section>

<section id="action-now" class="section-panel">
  <h2>Change Now</h2>
  <div class="section-intro">This section is intentionally narrow. Only detector threshold adjustments appear here, because they are the strongest action channel in the current system.</div>
  <div class="cards">{action_now_cards}</div>
  <div class="subpanel">
    <h3>Explicit Threshold Changes</h3>
    <table><thead><tr><th>Detector</th><th>Parameter</th><th>Path</th><th>Current</th><th>Suggested</th><th>Direction</th><th>Confidence</th><th>Risk</th><th>Why</th></tr></thead><tbody>{detector_threshold_rows}</tbody></table>
  </div>
</section>

<section id="next-steps" class="section-panel">
  <h2>What To Do Next</h2>
  <div class="section-intro">Use this list as the operator handoff. If this page feels uncertain, the next data to collect is usually more valuable than making a weak change.</div>
  <div class="subpanel">
    <ol class="next-steps">{next_steps_html}</ol>
  </div>
</section>

<section id="detector-evidence" class="section-panel">
  <h2>Detector Evidence</h2>
  <div class="section-intro">This is the most decision-worthy evidence in the report. Precision pressure suggests the system is too eager; smoothed miss pressure suggests it is too timid.</div>
  <div class="subpanel">
    <h3>Detector Threshold Recommendations</h3>
    <p class="lane-note">Use these when you want to change runtime behavior. If this card stack is empty, do not force a threshold change just because another section looks interesting.</p>
    <div class="cards">{detector_cards}</div>
  </div>
  <div class="subpanel">
    <h3>Detector Stats</h3>
    <table><thead><tr><th>Detector</th><th>Correct</th><th>False alarms</th><th>Missed</th><th>Precision</th><th>Smoothed Miss Rate</th><th>Why no action</th></tr></thead><tbody>{detector_focus_rows}</tbody></table>
  </div>
</section>

<section id="intervention-policy" class="section-panel">
  <h2>Intervention Policy &amp; Boundary Analysis</h2>
  <div class="section-intro">These sections are useful, but they are not as operationally trustworthy as detector threshold tuning. Treat them as diagnostic guidance and inspect them manually.</div>
  <div class="subpanel">
    <h3>Intervention Policy Recommendations</h3>
    <p class="lane-note">These suggestions depend on policy-level evidence and heuristic structure. They can be insightful, but they are not the same kind of recommendation as a threshold change.</p>
    <div class="cards">{intervention_cards}</div>
  </div>
  <div class="subpanel">
    <h3>Intervention Stats</h3>
    <table><thead><tr><th>Intervention</th><th>Correct</th><th>False alarms</th><th>Assigned misses</th><th>Precision</th><th>Smoothed Miss Rate</th><th>Why no action</th></tr></thead><tbody>{intervention_rows}</tbody></table>
  </div>
  <div class="subpanel">
    <h3>Intervention Boundary Analysis</h3>
    <div class="section-intro">Alternative labels now form a weighted ambiguity graph. High boundary mass means the intervention is frequently near a competing route.</div>
    <div class="cards">{boundary_cards}</div>
    <table><thead><tr><th>Intervention</th><th>Boundary mass</th><th>Entropy</th><th>Centrality</th><th>Alternative mass</th></tr></thead><tbody>{boundary_rows}</tbody></table>
  </div>
</section>

<section id="response-quality" class="section-panel">
  <h2>Rewrite And Response Quality</h2>
  <div class="section-intro">This section answers a different question from routing: even when the intervention choice was right, did the visible answer actually help the user? Use it to monitor rewrite quality, not to overstate causal claims.</div>
  <div class="subpanel">
    <h3>Quality Snapshot</h3>
    <div class="readiness-grid">{adequacy_cards}</div>
  </div>
  <div class="subpanel">
    <h3>Task-Specific Quality</h3>
    <table><thead><tr><th>Task</th><th>Adequate</th><th>Inadequate</th><th>Rate</th><th>CI</th></tr></thead><tbody>{response_task_rows}</tbody></table>
  </div>
  <div class="subpanel">
    <h3>Quality By Intervention</h3>
    <table><thead><tr><th>Intervention</th><th>Adequate</th><th>Inadequate</th><th>Adequacy rate</th><th>CI</th></tr></thead><tbody>{response_rows}</tbody></table>
  </div>
  <div class="subpanel">
    <h3>Response Recommendations</h3>
    <p class="lane-note">These are rewrite diagnostics. Lower adequacy on intervention turns can reflect harder conversations rather than failed interventions.</p>
    <div class="cards">{response_rec_cards}</div>
  </div>
</section>

<section id="signal-health" class="section-panel">
  <h2>Signal Health</h2>
  <div class="section-intro">Signals are maintenance infrastructure. This section only monitors the public calibration signal surface; raw support and diagnostic fields remain in logs but are not calibration targets.</div>
  <div class="cards">{signal_warning_cards}</div>
</section>

<section id="data-quality" class="section-panel">
  <h2>Data Quality Warnings</h2>
  <div class="section-intro">These records were excluded from evidence accumulation because they contradict the review schema or leave critical fields unset.</div>
  <div class="subpanel">
    <h3>Exclusion Summary</h3>
    <div class="cards">{data_quality_summary_cards}</div>
  </div>
  <div class="subpanel">
    <h3>Excluded Warning Types</h3>
    <div class="cards">{data_quality_cards}</div>
  </div>
  <div class="subpanel">
    <h3>Excluded Records Preview</h3>
    <p class="lane-note">Showing the first {_esc(min(len(data_quality_warning_rows), data_quality_preview_limit))} excluded record(s). Use the full list only when you need to inspect specific rows.</p>
    <table><thead><tr><th>Record</th><th>Verdict</th><th>Why excluded</th></tr></thead><tbody>{data_quality_preview_rows}</tbody></table>
    {data_quality_expandable}
  </div>
</section>

<section id="watch-wait" class="section-panel">
  <h2>Watch, Don’t Change Yet</h2>
  <div class="section-intro">These areas are surfacing in the report, but the evidence is still too weak or too risky to justify a change.</div>
  <div class="subpanel">
    <table><thead><tr><th>Bucket</th><th>Target</th><th>Why wait</th></tr></thead><tbody>{weak_evidence_rows}</tbody></table>
  </div>
</section>
<script>
(() => {{
  const navLinks = Array.from(document.querySelectorAll('.section-link'));
  const sections = navLinks
    .map(link => document.querySelector(link.getAttribute('href')))
    .filter(Boolean);

  if (!navLinks.length || !sections.length) return;

  function setActive(id) {{
    navLinks.forEach(link => {{
      const active = link.getAttribute('href') === `#${{id}}`;
      link.classList.toggle('active', active);
      if (active) {{
        link.setAttribute('aria-current', 'true');
      }} else {{
        link.removeAttribute('aria-current');
      }}
    }});
  }}

  function pickActiveSection() {{
    let current = sections[0];
    const cutoff = 140;
    for (const section of sections) {{
      if (section.getBoundingClientRect().top <= cutoff) current = section;
    }}
    setActive(current.id);
  }}

  navLinks.forEach(link => {{
    link.addEventListener('click', () => {{
      const id = (link.getAttribute('href') || '').replace('#', '');
      if (id) setActive(id);
    }});
  }});

  window.addEventListener('scroll', pickActiveSection, {{ passive: true }});
  window.addEventListener('load', pickActiveSection);
  pickActiveSection();
}})();
</script>
</body></html>'''

# ── Main routes ──────────────────────────────────────────────────────────────

@app.get("/demo", response_class=HTMLResponse)
def demo_page(request: Request, run: str = "", session: str = ""):
    runs = _discover_demo_runs()
    run_path = _safe_demo_run_path(run, runs)
    selected_run = _demo_run_key(run_path) if run_path else ""
    rows = _load_demo_run_rows(run_path)
    sessions, selected_session = _demo_sessions(rows, session)
    messages, interventions = _demo_messages(rows, selected_session)
    for item in runs:
        item["selected"] = item["key"] == selected_run
    for item in sessions:
        item["selected"] = item["session_id"] == selected_session
    return templates.TemplateResponse(
        "demo.html",
        {
            "request": request,
            "runs": runs,
            "sessions": sessions,
            "selected_run": selected_run,
            "selected_session": selected_session or "",
            "messages": messages,
            "interventions": interventions,
            "turn_count": len(messages) // 2,
            "intervention_count": len(interventions),
        },
        headers=NO_CACHE_HEADERS,
    )


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "messages": SESSION.memory.as_messages_with_meta(),   # final replies only
        "json_block": "{}",
        "intervening": False,
        "ec_bypass": SESSION.bypass_ec,
        "fc_settings": _false_coherence_ui_settings(),
    }, headers=NO_CACHE_HEADERS)

@app.post("/send", response_class=HTMLResponse)
async def send(request: Request, user_input: str = Form(...)):
    try:
        final_reply, pretty = await SESSION.one_turn(user_input)
        console_view = _console_diagnostics_view(pretty)
        return templates.TemplateResponse("index.html", {
            "request": request,
            "messages": SESSION.memory.as_messages_with_meta(),   # show final form only
            "json_block": json.dumps(console_view, ensure_ascii=False, indent=2, default=str),
            "intervening": pretty.get("intervening", False),
            "ec_bypass": SESSION.bypass_ec,
            "fc_settings": _false_coherence_ui_settings(),
        }, headers=NO_CACHE_HEADERS)
    except asyncio.CancelledError:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "messages": SESSION.memory.as_messages_with_meta(),
            "json_block": json.dumps({"status": "cancelled"}, ensure_ascii=False, indent=2, default=str),
            "intervening": False,
            "ec_bypass": SESSION.bypass_ec,
            "fc_settings": _false_coherence_ui_settings(),
        }, headers=NO_CACHE_HEADERS)
    except Exception as e:
        tb = traceback.format_exc()
        return templates.TemplateResponse("index.html", {
            "request": request,
            "messages": SESSION.memory.as_messages_with_meta(),
            "json_block": json.dumps({"error": str(e), "traceback": tb}, ensure_ascii=False, indent=2, default=str),
            "intervening": False,
            "ec_bypass": SESSION.bypass_ec,
            "fc_settings": _false_coherence_ui_settings(),
        }, headers=NO_CACHE_HEADERS)

@app.post("/stop")
async def stop_turn():
    SESSION.request_stop()
    return JSONResponse({"ok": True}, headers=NO_CACHE_HEADERS)

@app.post("/mode")
async def mode_toggle(bypass: str = Form(...)):
    next_bypass = bypass.lower() == "true"
    if SESSION.bypass_ec != next_bypass:
        # Reset detector runtime state on mode switch so EC resumes from a clean
        # signal sequence after bypass toggles.
        SESSION.prev_emb_reply = None
        SESSION.prev_emb_user = None
        SESSION.prev_user_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        SESSION.prev_original_reply_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        SESSION.prev_original_reply_sentence_embeds = deque(maxlen=SEMANTIC_HISTORY_MAX)
        SESSION.prev_reply_interventions = deque(maxlen=SEMANTIC_HISTORY_MAX)
        SESSION.history = []
        SESSION.recent_interventions = []
    SESSION.bypass_ec = next_bypass
    return JSONResponse({"ok": True, "bypass_ec": SESSION.bypass_ec}, headers=NO_CACHE_HEADERS)

@app.post("/reset")
async def reset_conversation():
    SESSION.reset_conversation()
    return JSONResponse({"ok": True}, headers=NO_CACHE_HEADERS)

if __name__ == "__main__":
    # From project root:
    #   PORT=8001 python -m ui_ec_console.app
    host = os.getenv("EC_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("ui_ec_console.app:app", host=host, port=port, reload=False)
