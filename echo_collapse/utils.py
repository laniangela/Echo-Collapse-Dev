from __future__ import annotations
import math
import re
from typing import List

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
