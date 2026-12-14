# echo_collapse/controller.py
from __future__ import annotations
import pathlib
from collections import deque
from typing import Dict, Any

from .config import validate_startup_config, DEFAULTS
from .model_client import get_model
from .memory import ConversationMemory
from .anchors import Anchors
from .semantic_compliance_signals import SemanticComplianceSignals
from .metrics import compute_signals
from .detectors import run_detectors
from .reflection import combine_scores, choose_intervention
from .prompt_manager import (
    SYSTEM_BASE,
    build_system,
    build_messages,
    build_intervention_messages,
    strip_generic_closer,
)
import echo_collapse.reflection as reflection
from .annotation import log_detector_scores
from .semantic_user_signals import SemanticUserSignals
from .turn_resolution import TurnResolutionPrototypes
from .reflexive_task_evaluator import ReflexiveTaskEvaluator
from .turn_engine import (
    SEMANTIC_HISTORY_MAX,
    TurnRuntimeContext,
    run_turn_sync,
    update_similarity_state,
)


class ECController:
    """
    Public controller for Echo Collapse.
    Takes a single string and returns a structured dictionary with diagnostics.
    """
    def __init__(self):
        cfg_dir = pathlib.Path(DEFAULTS.get("config_dir", "config"))
        thresholds_path = DEFAULTS.get("thresholds_path", str(cfg_dir / "runtime_thresholds.yaml"))
        interventions_path = DEFAULTS.get("interventions_path", str(cfg_dir / "interventions.yaml"))
        anchors_path = DEFAULTS.get("anchors_path", str(cfg_dir / "anchors.json"))
        cfg = validate_startup_config(
            thresholds_path=thresholds_path,
            interventions_path=interventions_path,
            anchors_path=anchors_path,
        )
        thresholds = cfg["thresholds"]
        reflection.thresholds = thresholds
        self.thresholds = thresholds

        anchors_data = cfg["anchors"]
        self.model = get_model()
        self.memory = ConversationMemory(max_turns=int(DEFAULTS.get("memory_max_turns", 100)))
        self.anchor_obj = Anchors(anchors_data, embedder=lambda texts: self.model.embed(texts))
        self.semantic_compliance_signals = SemanticComplianceSignals(embedder=lambda texts: self.model.embed(texts))
        self.semantic_user_signals = SemanticUserSignals(embedder=lambda texts: self.model.embed(texts))
        self.resolution_prototypes = TurnResolutionPrototypes(embedder=lambda texts: self.model.embed(texts))
        self.task_evaluator_mode = str(DEFAULTS.get("task_evaluator_mode", "off"))
        # The reflexive task evaluator is intentionally disabled by default
        # while routing is calibrated around primitive signals. Roll back by
        # setting EC_TASK_EVALUATOR_MODE=one-call-console.
        self.reflexive_task_evaluator = (
            ReflexiveTaskEvaluator(self.model)
            if self.task_evaluator_mode != "off" and callable(getattr(self.model, "chat_json", None))
            else None
        )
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
        self.session_id = "controller"
        self.turn_index = 0

    def controller(
        self,
        user_message: str,
        *,
        gateway_mode: bool = False,
        verify_rewrite_with_embedding: bool = False,
    ) -> Dict[str, Any]:
        system_base = SYSTEM_BASE
        msgs_base = build_messages(self.memory.as_messages_with_meta(), user_message)
        runtime_context = TurnRuntimeContext(
            conversation_messages=msgs_base,
            user_text=user_message,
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
            verify_rewrite_with_embedding=verify_rewrite_with_embedding,
            narrow_answer_preference=self.narrow_answer_preference,
            resolve_dissatisfaction_pressure=self.resolve_dissatisfaction_pressure,
            concession_warrant_pressure=self.concession_warrant_pressure,
            reflexive_task_state=self.reflexive_task_state,
        )
        turn = run_turn_sync(
            model=self.model,
            runtime_context=runtime_context,
            anchor_obj=self.anchor_obj,
            thresholds=self.thresholds,
            semantic_compliance_signals=self.semantic_compliance_signals,
            semantic_user_signals=self.semantic_user_signals,
            resolution_prototypes=self.resolution_prototypes,
            compute_signals_fn=compute_signals,
            run_detectors_fn=run_detectors,
            combine_scores_fn=combine_scores,
            choose_intervention_fn=choose_intervention,
            build_system_fn=build_system,
            build_intervention_messages_fn=build_intervention_messages,
            strip_generic_closer_fn=strip_generic_closer,
            reflexive_task_evaluator=self.reflexive_task_evaluator,
        )

        update_similarity_state(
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
        )
        self.recent_interventions.append(turn.intervention)
        self.recent_interventions = self.recent_interventions[-50:]

        log_detector_scores(
            turn_id=f"{self.session_id}_{self.turn_index}",
            session_id=self.session_id,
            turn_index=self.turn_index,
            intervention=turn.intervention,
            detectors=turn.detectors,
        )
        self.turn_index += 1

        self.history.append({
            "user": user_message,
            "reply": turn.final_reply,
            "signals": turn.signals,
        })
        self.memory.add("user", user_message)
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

        return {
            "reply": turn.final_reply,
            "original_reply": turn.original_reply,
            "final_reply": turn.final_reply,
            "signals": turn.signals,
            "detectors": turn.detectors,
            "overall": turn.overall,
            "intervention": turn.intervention,
            "adequacy_assessment": turn.adequacy_assessment,
            "rewrite_assessment": turn.rewrite_assessment,
            "applied_thresholds": self.thresholds,
        }
