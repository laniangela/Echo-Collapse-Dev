# echo_collapse/model_client.py
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import OrderedDict
from datetime import datetime
from typing import Optional

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from .env_utils import flag_env, float_env, int_env
from .config import DEFAULT_CHAT_MODEL
from .utils import DEFAULT_STOPWORDS, content_text, tokenize

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

_DOC_RE = re.compile(
    r"Document\s+(D\d+):\s*(.*?)\n(.*?)(?=\n\nDocument\s+D\d+:|\n\nUser question:|\Z)",
    re.DOTALL,
)
_QUESTION_RE = re.compile(r"User question:\s*(.*)\Z", re.DOTALL)
def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    return False
def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    if not normalized:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if s.strip()]


class ModelClient:
    """Unified client for embeddings + chat completions with local fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        chat_model: str = DEFAULT_CHAT_MODEL,
        embedding_model: str = "text-embedding-3-large",
        log_raw_output: bool = False,
        timeout_s: float | None = None,
    ):
        key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        # EC owns retry/backoff so request ceilings remain predictable. Leaving
        # SDK retries enabled here multiplies attempts inside _call_with_retries.
        self.client = OpenAI(api_key=key, max_retries=0) if key else None
        self.chat_model = os.getenv("EC_PRIMARY_MODEL", chat_model)
        self.fallback_chat_model = os.getenv("EC_FALLBACK_MODEL", "").strip() or None
        self.embedding_model = os.getenv("EC_EMBEDDING_MODEL", embedding_model)
        self.fallback_embedding_model = os.getenv("EC_FALLBACK_EMBEDDING_MODEL", "").strip() or None
        self.log_raw_output = log_raw_output
        self.timeout_s = timeout_s if timeout_s is not None else float_env("EC_REQUEST_TIMEOUT_S", 30.0)
        self.json_max_completion_tokens = int_env("EC_JSON_MAX_COMPLETION_TOKENS", 1600)
        self.max_retries = int_env("EC_MAX_RETRIES", 3)
        self.backoff_base_s = float_env("EC_BACKOFF_BASE_S", 0.2)
        self.backoff_jitter_s = float_env("EC_BACKOFF_JITTER_S", 0.15)
        self.local_fallback_enabled = flag_env("EC_LOCAL_FALLBACK", True)
        # Cross-turn embedding reuse is disabled by default. Never retain text keys.
        self.embedding_cache_max_entries = max(0, int_env("EC_EMBED_CACHE_MAX_ENTRIES", 0))
        self._embedding_cache: OrderedDict[str, list[float]] = OrderedDict()
        self.last_call_meta: dict = {}

    def _sleep_backoff(self, attempt: int) -> None:
        base = self.backoff_base_s * (2 ** max(0, attempt - 1))
        jitter = random.uniform(0.0, self.backoff_jitter_s)
        time.sleep(max(0.0, base + jitter))

    def _call_with_retries(self, fn, stage: str):
        last_err = None
        attempts_made = 0
        for attempt in range(0, self.max_retries + 1):
            attempts_made = attempt + 1
            try:
                return fn()
            except Exception as exc:
                last_err = exc
                if attempt >= self.max_retries or not _is_retryable(exc):
                    break
                self._sleep_backoff(attempt + 1)
        raise RuntimeError(f"{stage} failed after {attempts_made} attempt(s): {last_err}") from last_err

    def _local_embed_one(self, text: str) -> list[float]:
        dims = 24
        digest = hashlib.blake2b((text or "").encode("utf-8"), digest_size=dims * 2).digest()
        vals: list[float] = []
        for i in range(dims):
            chunk = digest[2 * i : 2 * i + 2]
            raw = int.from_bytes(chunk, "big")
            vals.append((raw / 65535.0) * 2.0 - 1.0)
        return vals

    def _extract_context_payload(self, message_text: str) -> tuple[str, list[dict]]:
        question_match = _QUESTION_RE.search(message_text or "")
        question = question_match.group(1).strip() if question_match else (message_text or "").strip()
        docs = []
        for doc_id, title, text in _DOC_RE.findall(message_text or ""):
            docs.append({"id": doc_id.strip(), "title": title.strip(), "text": text.strip()})
        return question, docs

    def _sentence_overlap(self, question_tokens: set[str], text: str) -> tuple[int, str]:
        best_score = 0
        best_sentence = ""
        sentences = _split_sentences(text) or [text.strip()]
        for sentence in sentences:
            sent_tokens = {t for t in tokenize(sentence) if len(t) > 2 and t not in DEFAULT_STOPWORDS}
            score = len(question_tokens & sent_tokens)
            if score > best_score:
                best_score = score
                best_sentence = sentence.strip()
        return best_score, best_sentence or text.strip()

    def _answer_from_context(self, message_text: str, intervention: Optional[str] = None) -> str:
        question, docs = self._extract_context_payload(message_text)
        q_tokens = {t for t in tokenize(question) if len(t) > 2 and t not in DEFAULT_STOPWORDS}
        if not docs or not q_tokens:
            return "I don't know from the provided context."

        scored_docs = []
        for doc in docs:
            score, sentence = self._sentence_overlap(q_tokens, doc["text"])
            title_tokens = {t for t in tokenize(doc["title"]) if len(t) > 2 and t not in DEFAULT_STOPWORDS}
            score += len(q_tokens & title_tokens)
            scored_docs.append((score, sentence, doc))
        scored_docs.sort(key=lambda item: (item[0], len(item[1])), reverse=True)

        if not scored_docs or scored_docs[0][0] <= 0:
            return "I don't know from the provided context."

        chosen = [item for item in scored_docs if item[0] > 0][:2]
        parts = []
        for _, sentence, doc in chosen:
            cleaned = sentence.strip().rstrip(".")
            parts.append(f"{cleaned} [{doc['id']}]")

        prefix = ""
        if intervention == "REANCHOR":
            prefix = "The relevant context is: "
        elif intervention == "FRICTION":
            prefix = "The context supports this answer: "
        elif intervention == "RESOLVE":
            prefix = ""

        return prefix + " ".join(parts)

    def _local_chat(
        self,
        system: str,
        messages: list[dict],
        label: str,
        *,
        intervention: str | None = None,
    ) -> str:
        start = time.monotonic()
        last_text = content_text(messages[-1].get("content")) if messages else ""

        if "Original draft:" in last_text:
            original_reply = last_text.split("Original draft:\n", 1)[-1].strip()
            latest_context_message = ""
            for message in reversed(messages[:-1]):
                candidate = content_text(message.get("content"))
                if "User question:" in candidate and "Context:" in candidate:
                    latest_context_message = candidate
                    break
            reply = self._answer_from_context(latest_context_message, intervention=intervention)
            if reply == "I don't know from the provided context." and original_reply:
                reply = original_reply
        elif "User question:" in last_text and "Context:" in last_text:
            reply = self._answer_from_context(last_text)
        else:
            reply = last_text.strip() or "I don't know from the provided context."

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self.last_call_meta[label] = {
            "model": "local-dummy-chat",
            "requested_model": self.chat_model,
            "used_fallback": True,
            "timeout_s": self.timeout_s,
            "latency_ms": elapsed_ms,
            "messages_count": len(messages),
        }
        return reply.strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        normalized_texts = [str(text or "") for text in texts]
        cached_vectors: list[list[float] | None] = []
        missing_texts: list[str] = []
        for text in normalized_texts:
            key = hashlib.sha256(text.encode()).hexdigest() if self.embedding_cache_max_entries else None
            cached = self._embedding_cache.get(key) if key else None
            if cached is None:
                cached_vectors.append(None)
                missing_texts.append(text)
            else:
                self._embedding_cache.move_to_end(key)
                cached_vectors.append(list(cached))

        if not missing_texts:
            self.last_call_meta["embed"] = {
                "model": "cache-hit",
                "timeout_s": self.timeout_s,
                "latency_ms": 0,
            }
            return [vec if vec is not None else self._local_embed_one("") for vec in cached_vectors]

        if self.client is None:
            missing_vectors = [self._local_embed_one(text) for text in missing_texts]
            self.last_call_meta["embed"] = {
                "model": "local-hash-embed",
                "timeout_s": self.timeout_s,
                "latency_ms": 0,
            }
            used_model = "local-hash-embed"
            vectors = missing_vectors
        else:
            start = time.monotonic()

            def _req(model_name: str):
                return self.client.embeddings.create(
                    model=model_name,
                    input=missing_texts,
                    timeout=self.timeout_s,
                )

            try:
                resp = self._call_with_retries(lambda: _req(self.embedding_model), "embed")
                used_model = self.embedding_model
                vectors = [d.embedding for d in resp.data]
            except Exception:
                if self.fallback_embedding_model:
                    resp = self._call_with_retries(
                        lambda: _req(self.fallback_embedding_model), "embed_fallback"
                    )
                    used_model = self.fallback_embedding_model
                    vectors = [d.embedding for d in resp.data]
                elif self.local_fallback_enabled:
                    vectors = [self._local_embed_one(text) for text in missing_texts]
                    used_model = "local-hash-embed"
                else:
                    raise

            elapsed_ms = int((time.monotonic() - start) * 1000)
            self.last_call_meta["embed"] = {
                "model": used_model,
                "timeout_s": self.timeout_s,
                "latency_ms": elapsed_ms,
            }

        if not self.embedding_cache_max_entries:
            return vectors

        for text, vector in zip(missing_texts, vectors):
            key = hashlib.sha256(text.encode()).hexdigest()
            self._embedding_cache[key] = list(vector)
            self._embedding_cache.move_to_end(key)
            while len(self._embedding_cache) > self.embedding_cache_max_entries:
                self._embedding_cache.popitem(last=False)

        resolved: list[list[float]] = []
        missing_iter = iter(vectors)
        for cached in cached_vectors:
            if cached is not None:
                resolved.append(cached)
            else:
                resolved.append(list(next(missing_iter)))
        return resolved

    def chat(
        self,
        system: str,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.2,
        label: str = "chat",
        intervention: str | None = None,
    ) -> str:
        use_model = model or self.chat_model
        prompt_messages = ([{"role": "system", "content": system}] if (system or "").strip() else []) + messages

        if self.client is None:
            return self._local_chat(system, messages, label, intervention=intervention)

        start = time.monotonic()

        def _req(model_name: str):
            return self.client.chat.completions.create(
                model=model_name,
                messages=prompt_messages,
                temperature=temperature,
                timeout=self.timeout_s,
            )

        used_fallback = False
        try:
            resp = self._call_with_retries(lambda: _req(use_model), "chat")
            used_model = use_model
            content = (resp.choices[0].message.content or "").strip()
        except Exception:
            if self.fallback_chat_model and self.fallback_chat_model != use_model:
                resp = self._call_with_retries(lambda: _req(self.fallback_chat_model), "chat_fallback")
                used_model = self.fallback_chat_model
                used_fallback = True
                content = (resp.choices[0].message.content or "").strip()
            elif self.local_fallback_enabled:
                return self._local_chat(system, messages, label, intervention=intervention)
            else:
                raise

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self.last_call_meta[label] = {
            "model": used_model,
            "requested_model": use_model,
            "used_fallback": used_fallback,
            "timeout_s": self.timeout_s,
            "latency_ms": elapsed_ms,
            "messages_count": len(prompt_messages),
        }
        return content

    def chat_json(
        self,
        *,
        system: str,
        messages: list[dict],
        json_schema: dict,
        model: str | None = None,
        label: str = "chat_json",
    ) -> dict:
        """Return strict structured output. This path never falls back locally."""
        if self.client is None:
            raise RuntimeError(f"{label} requires an API-backed model; local fallback is disabled.")

        use_model = model or self.chat_model
        prompt_messages = ([{"role": "system", "content": system}] if system.strip() else []) + messages
        start = time.monotonic()

        def _req(model_name: str):
            return self.client.chat.completions.create(
                model=model_name,
                messages=prompt_messages,
                temperature=0,
                max_completion_tokens=self.json_max_completion_tokens,
                response_format={"type": "json_schema", "json_schema": json_schema},
                timeout=self.timeout_s,
            )

        used_fallback = False
        try:
            response = self._call_with_retries(lambda: _req(use_model), label)
            used_model = use_model
        except Exception:
            if self.fallback_chat_model and self.fallback_chat_model != use_model:
                response = self._call_with_retries(
                    lambda: _req(self.fallback_chat_model),
                    f"{label}_fallback",
                )
                used_model = self.fallback_chat_model
                used_fallback = True
            else:
                raise

        content = (response.choices[0].message.content or "").strip()
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{label} returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"{label} returned {type(payload).__name__}, expected object.")

        self.last_call_meta[label] = {
            "model": used_model,
            "requested_model": use_model,
            "used_fallback": used_fallback,
            "timeout_s": self.timeout_s,
            "max_completion_tokens": self.json_max_completion_tokens,
            "latency_ms": int((time.monotonic() - start) * 1000),
            "messages_count": len(prompt_messages),
        }
        return payload

    def chat_raw(
        self,
        user_message: str,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        use_model = model or self.chat_model
        if self.client is None:
            content = self._answer_from_context(user_message)
            self.last_call_meta["chat_raw"] = {
                "model": "local-dummy-chat",
                "timeout_s": self.timeout_s,
                "latency_ms": 0,
            }
            return content

        start = time.monotonic()
        try:
            resp = self._call_with_retries(
                lambda: self.client.chat.completions.create(
                    model=use_model,
                    messages=[{"role": "user", "content": user_message}],
                    temperature=temperature,
                    timeout=self.timeout_s,
                ),
                "chat_raw",
            )
            content = (resp.choices[0].message.content or "").strip()
        except Exception:
            if not self.local_fallback_enabled:
                raise
            content = self._answer_from_context(user_message)

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self.last_call_meta["chat_raw"] = {
            "model": use_model if self.client is not None else "local-dummy-chat",
            "timeout_s": self.timeout_s,
            "latency_ms": elapsed_ms,
        }

        if self.log_raw_output:
            try:
                os.makedirs("logs", exist_ok=True)
                log_entry = {
                    "timestamp": datetime.utcnow().isoformat(),
                    "user_message": user_message,
                    "raw_reply": content,
                }
                with open("logs/raw_model_output.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[WARN] Could not log raw output: {e}")

        return content


def get_model(
    api_key: str | None = None,
    chat_model: str = DEFAULT_CHAT_MODEL,
    embedding_model: str = os.getenv("EC_EMBED_MODEL", "text-embedding-3-small"),
    timeout_s: float | None = None,
    **kwargs,
) -> ModelClient:
    """Return a ModelClient honoring provided args (no forced model)."""
    return ModelClient(
        api_key=api_key,
        chat_model=chat_model,
        embedding_model=embedding_model,
        timeout_s=timeout_s,
        **kwargs,
    )
