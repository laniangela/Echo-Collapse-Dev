
from __future__ import annotations
from typing import List, Dict, Any

class ConversationMemory:
    def __init__(self, max_turns: int = 20):
        self.turns: List[Dict[str, Any]] = []
        self.max_turns = max_turns

    def add(self, role: str, content: str, meta: Dict[str,Any]|None=None):
        self.turns.append({"role": role, "content": content, "meta": meta or {}})
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def as_messages_with_meta(self) -> List[Dict[str, Any]]:
        """Return conversation turns including meta for UI rendering."""
        allowed = {"user", "assistant"}
        return [
            {"role": t["role"], "content": t["content"], "meta": t.get("meta", {})}
            for t in self.turns
            if t["role"] in allowed
        ]
