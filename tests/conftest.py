"""Keep the engineering suite offline and separate from real review history."""

import os
from pathlib import Path
import shutil

import pytest


# The console initializes the model during test collection, before fixtures run.
os.environ["OPENAI_API_KEY"] = ""
os.environ["EC_CONSOLE_LOAD_DOTENV"] = "0"
for name in ("EC_EVALUATION", "EC_ENV", "EC_GATEWAY_TOKEN", "EC_TASK_EVALUATOR_MODE",
             "EC_THRESHOLDS", "EC_INTERVENTIONS", "EC_ANCHORS"):
    os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def turn_context():
    """The test host supplies prior turns to the stateless controller."""
    from echo_collapse.prompt_manager import SYSTEM_BASE
    from echo_collapse.turn_engine import TurnRuntimeContext

    def build(prompt, *prior):
        messages = []
        history = []
        for user, turn in prior:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": turn.final_reply})
            history.append({"user": user, "reply": turn.final_reply, "signals": turn.signals})
        messages.append({"role": "user", "content": prompt})
        return TurnRuntimeContext(
            user_text=prompt, system_base=SYSTEM_BASE, conversation_messages=messages,
            history=history,
            prev_emb_user=prior[-1][1].emb_user if prior else None,
            prev_emb_reply=prior[-1][1].emb_final_reply if prior else None,
            prev_user_embeds=[turn.emb_user for _, turn in prior],
            prev_original_reply_embeds=[turn.emb_reply for _, turn in prior],
            prev_final_reply_embeds=[turn.emb_final_reply for _, turn in prior],
        )

    return build
