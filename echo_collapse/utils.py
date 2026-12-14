from __future__ import annotations
import gzip
import hashlib
import io
import json
import math
import re
from typing import Any, List

TOKEN_RE = re.compile(r"[a-z0-9']+")

DEFAULT_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "at",
    "is", "are", "was", "were", "be", "been", "it", "this", "that", "these", "those",
    "i", "you", "we", "they", "he", "she", "my", "your", "our", "their", "me", "us",
    "do", "does", "did", "can", "could", "would", "should", "will", "shall",
    "what", "which", "when", "where", "why", "how",
}

def cosine(a, b):
    if not a or not b or len(a)!=len(b):
        return 0.0
    num = sum(x*y for x,y in zip(a,b))
    da = math.sqrt(sum(x*x for x in a))
    db = math.sqrt(sum(y*y for y in b))
    if da==0 or db==0:
        return 0.0
    return num / (da*db)

def token_overlap(a: str, b: str) -> float:
    at = set(re.findall(r"\w+", a.lower()))
    bt = set(re.findall(r"\w+", b.lower()))
    if not at or not bt:
        return 0.0
    return len(at & bt) / len(at | bt)

def tokenize(text: str | None) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


def content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                maybe_text = item.get("text")
                if isinstance(maybe_text, str):
                    chunks.append(maybe_text)
        return "\n".join(chunks)
    return str(content or "")

def gzip_ratio(text: str) -> float:
    raw = text.encode("utf-8", errors="ignore")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as f:
        f.write(raw)
    comp = buf.getvalue()
    if len(raw)==0:
        return 1.0
    return len(comp)/len(raw)

def deterministic_hash_vector(text: str, dim: int=384) -> List[float]:
    # Stable pseudo-embedding if OpenAI embeddings are unavailable
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    # Expand deterministically
    vec = []
    seed_bytes = h
    while len(vec) < dim:
        seed_bytes = hashlib.sha256(seed_bytes).digest()
        for i in range(0, len(seed_bytes), 4):
            if len(vec) >= dim: break
            chunk = seed_bytes[i:i+4]
            val = int.from_bytes(chunk, "big", signed=False)
            vec.append((val % 1000) / 500.0 - 1.0)  # map to [-1, 1]
    # L2 normalize
    norm = math.sqrt(sum(x*x for x in vec)) or 1.0
    return [x/norm for x in vec]

def sliding_window(values: List[float], window: int) -> List[float]:
    if window <= 0: return []
    if len(values) < window: return []
    out = []
    for i in range(len(values)-window+1):
        out.append(sum(values[i:i+window])/window)
    return out

def safe_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception:
        return json.dumps(str(obj))
