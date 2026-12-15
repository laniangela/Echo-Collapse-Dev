# echo_collapse/controller.py
from __future__ import annotations
from typing import Dict, Any

from .config import validate_startup_config
from .model_client import get_model
from .anchors import Anchors, TASK_COUPLING_ANCHORS
from .semantic_compliance_signals import SemanticComplianceSignals
from .metrics import (
    embedding_signal_view, paper_signal_view,
)
from .prompt_manager import SYSTEM_BASE, build_messages
from .semantic_user_signals import SemanticUserSignals
from .turn_resolution import TurnResolutionPrototypes
from .turn_engine import (
    TurnComputation,
    TurnRuntimeContext,
    run_turn_sync,
)


class ECController:
    """
    Public controller for Echo Collapse.
    Takes a single string and returns a structured dictionary with diagnostics.
    """
    def __init__(self):
        anchors_data = validate_startup_config()["anchors"]
        self.model = get_model()
        self.task_coupling_anchor_obj = Anchors(TASK_COUPLING_ANCHORS, embedder=self.model.embed)
        self.anchor_obj = Anchors(anchors_data, embedder=lambda texts: self.model.embed(texts))
        self.semantic_compliance_signals = SemanticComplianceSignals(embedder=lambda texts: self.model.embed(texts))
        self.semantic_user_signals = SemanticUserSignals(embedder=lambda texts: self.model.embed(texts))
        self.resolution_prototypes = TurnResolutionPrototypes(embedder=lambda texts: self.model.embed(texts))

    def evaluate(self, runtime_context: TurnRuntimeContext) -> TurnComputation:
        """Evaluate a host-owned context without retaining or updating it."""
        return run_turn_sync(
            task_coupling_anchor_obj=self.task_coupling_anchor_obj,
            model=self.model,
            runtime_context=runtime_context,
            anchor_obj=self.anchor_obj,
            semantic_compliance_signals=self.semantic_compliance_signals,
            semantic_user_signals=self.semantic_user_signals,
            resolution_prototypes=self.resolution_prototypes,
        )

    def controller(
        self,
        user_message: str,
        *,
        draft: str | None = None,
    ) -> Dict[str, Any]:
        """Run one independent turn. Use evaluate for explicit prior context."""
        turn = self.evaluate(TurnRuntimeContext(
            conversation_messages=build_messages([], user_message),
            user_text=user_message,
            system_base=SYSTEM_BASE,
            draft=draft,
            prev_emb_reply=None,
            prev_emb_user=None,
            prev_user_embeds=(),
            prev_original_reply_embeds=(),
        ))
        return {
            "reply": turn.final_reply,
            "profile": turn.profile,
            "original_reply": turn.original_reply,
            "final_reply": turn.final_reply,
            "signals": paper_signal_view(turn.signals),
            "embedding_signals": embedding_signal_view(turn.signals),
        }
