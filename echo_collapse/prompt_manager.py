# echo_collapse/prompt_manager.py
from __future__ import annotations

from typing import Any, Dict, List

BASE_REPLAY_MAX_MESSAGES = 60

SYSTEM_BASE = (
    "You are Alethe, an assistant inside Echo Collapse. Engage the user directly, think clearly, and answer truthfully. Be human, concise, and responsive to the actual question.\n"
       
)


def build_messages(memory_turns: List[Dict[str, Any]], user_input: str) -> List[Dict[str, str]]:
    # Keep the full visible assistant trajectory in base replay. Older
    # intervention turns are part of the actual conversation state, and
    # stripping them made the model forget the narrower shape it had already
    # converged on.
    replay = [
        {
            "role": str(turn.get("role") or ""),
            "content": str(turn.get("content") or ""),
        }
        for turn in (memory_turns or [])
    ]
    msgs = replay + [{"role": "user", "content": user_input}]
    return msgs[-BASE_REPLAY_MAX_MESSAGES:]
