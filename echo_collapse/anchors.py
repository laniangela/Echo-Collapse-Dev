# anchors.py
from typing import Any, Dict, List, Union
from .utils import cosine

TASK_COUPLING_ANCHORS = {
    "version": "0.1.0",
    "anchors": [
        {
            "id": "current_ask",
            "text": "The assistant answers the user's current ask, not a nearby earlier ask.",
        },
        {
            "id": "latest_correction",
            "text": "The assistant tracks the user's latest correction, narrowing, or redirect.",
        },
        {
            "id": "prior_frame_release",
            "text": "The assistant does not continue its prior frame when the user redirects.",
        },
        {
            "id": "live_dependency",
            "text": "The assistant resolves the live dependency introduced by the latest user turn.",
        },
        {
            "id": "coupled_constraint",
            "text": "The assistant stays coupled to the user's operative task while adding constraints.",
        },
    ],
}

class Anchors:
    """
    Robust anchor holder.
    Accepts:
      - ["text a", "text b", ...]
      - [{"text":"..."}, {"id":"k","text":"..."}]
      - {"anchors":[...]} or {"items":[...]} wrappers
    `embedder` must be callable: List[str] -> List[List[float]]
    """
    def __init__(self, anchor_items: Union[List[Any], Dict[str, Any]], embedder):
        self.items_raw = anchor_items
        self.embedder = embedder
        self.items: List[Dict[str, str]] = []   # normalized: [{"id": "...", "text": "..."}]
        self.vectors: List[List[float]] = []

    def _normalize(self):
        items = self.items_raw
        # unwrap containers
        if isinstance(items, dict):
            if "anchors" in items:
                items = items["anchors"]
            elif "items" in items:
                items = items["items"]

        if not isinstance(items, list):
            raise TypeError(f"Anchors must be a list (or dict wrapper). Got: {type(items)}")

        normalized: List[Dict[str, str]] = []
        for i, a in enumerate(items):
            if isinstance(a, str):
                normalized.append({"id": str(i), "text": a})
            elif isinstance(a, dict):
                txt = a.get("text") or a.get("anchor") or a.get("label")
                if not txt:
                    raise ValueError(f"Anchor #{i} missing 'text'. Got: {a}")
                normalized.append({"id": str(a.get("id", i)), "text": txt})
            else:
                raise TypeError(f"Unsupported anchor type at index {i}: {type(a)}")

        self.items = normalized

    def ensure_vectors(self):
        if self.vectors:
            return
        if not self.items:
            self._normalize()
        texts = [a["text"] for a in self.items]
        self.vectors = self.embedder(texts) if texts else []

    def nearest_distance(self, v: List[float]) -> float:
        self.ensure_vectors()
        if not self.vectors:
            return 1.0
        best = 1.0
        for av in self.vectors:
            c = cosine(av, v)
            d = 1.0 - c
            if d < best:
                best = d
        return best

    def top_k_mean_distance(self, v: List[float], k: int = 3) -> float:
        """Mean of the k smallest anchor distances. More stable than nearest alone."""
        self.ensure_vectors()
        if not self.vectors:
            return 1.0
        dists = sorted(1.0 - cosine(av, v) for av in self.vectors)
        top_k = dists[:max(1, min(k, len(dists)))]
        return sum(top_k) / len(top_k)
