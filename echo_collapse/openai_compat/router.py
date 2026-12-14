from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict
from typing import Any, Callable, List, Optional

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from echo_collapse.gateway_trace import log_gateway_trace
from echo_collapse.metrics import compute_signals
from echo_collapse.resolve_policy import (
    update_narrow_answer_preference,
    update_resolve_dissatisfaction_pressure,
)
from echo_collapse.friction_policy import update_concession_warrant_pressure
from echo_collapse.semantic_compliance_signals import concession_warrant_score
from echo_collapse.utils import content_text


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None

    model_config = ConfigDict(extra="allow")


class ChatCompletionsRequest(BaseModel):
    model: str = "ec-default"
    messages: List[ChatMessage]
    stream: bool = False
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Any] = None

    model_config = ConfigDict(extra="allow")


def _split_text_for_stream(text: str, chunk_size: int = 48) -> list[str]:
    normalized = (text or "").strip()
    if not normalized:
        return []
    return [normalized[i : i + chunk_size] for i in range(0, len(normalized), chunk_size)]


def _chat_completion_id() -> str:
    return f"chatcmpl_{uuid.uuid4().hex[:24]}"


def _sse_data(payload: str) -> str:
    return f"data: {payload}\n\n"


def _sse_json(payload: dict[str, Any]) -> str:
    return _sse_data(json.dumps(payload, ensure_ascii=False))


def _sse_done() -> str:
    return _sse_data("[DONE]")


SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

_SESSION_CACHE_MAX = 128
_gateway_sessions: "OrderedDict[str, Any]" = OrderedDict()
_TURN_CACHE_TTL_S = 90.0
_turn_result_cache: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_turn_inflight_tasks: dict[str, asyncio.Task] = {}


def _gateway_analysis_timeout_s() -> float | None:
    raw = str(os.getenv("EC_GATEWAY_ANALYSIS_TIMEOUT_S", "") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0.0 else None


def _ec_trace_headers(result: dict[str, Any]) -> dict[str, str]:
    payload = result.get("ec_payload") or {}
    intervention = str(payload.get("intervention") or "NONE")
    original = str(payload.get("original_reply") or "")
    final = str(result.get("content") or "")
    trace_id = str(payload.get("trace_id") or result.get("trace_id") or "")
    intervened = intervention not in {"", "NONE", "None"}
    rewritten = bool(original) and original != final
    headers = {
        "X-EC-Intervened": "true" if intervened else "false",
        "X-EC-Intervention": intervention,
        "X-EC-Rewritten": "true" if rewritten else "false",
    }
    if trace_id:
        headers["X-EC-Trace-Id"] = trace_id
    return headers


def _verify_bearer_token(authorization: Optional[str]) -> None:
    expected = str(os.getenv("EC_GATEWAY_TOKEN", "") or "").strip()
    if not expected:
        return
    raw = str(authorization or "").strip()
    if not raw.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = raw.split(" ", 1)[1].strip()
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid bearer token")


def _extract_system_and_latest_user(messages: List[ChatMessage]) -> tuple[str, str]:
    system_parts: list[str] = []
    latest_user = ""
    for msg in messages:
        role = str(msg.role or "").strip().lower()
        text = content_text(msg.content)
        if role == "system" and text:
            system_parts.append(text)
        elif role == "user" and text:
            latest_user = text
    return "\n\n".join(system_parts).strip(), latest_user.strip()


def _classify_gateway_source(system_text: str, latest_user: str) -> str:
    latest_user_lower = (latest_user or "").lower()
    if (
        "ec_sse_smoke_test" in latest_user_lower
        or "return only the raw json" in latest_user_lower
        or "raw json result" in latest_user_lower
        or "run the sse baseline test" in latest_user_lower
    ):
        return "tool_eval"
    return "gateway"


def _conversation_fingerprint(messages: List[ChatMessage]) -> str:
    system_text, latest_user = _extract_system_and_latest_user(messages)
    first_user = ""
    first_assistant = ""
    for msg in messages:
        role = str(msg.role or "").strip().lower()
        text = content_text(msg.content).strip()
        if role == "user" and not first_user and text:
            first_user = text
        elif role == "assistant" and not first_assistant and text:
            first_assistant = text
        if first_user and first_assistant:
            break
    payload = json.dumps(
        {
            "system": system_text,
            "first_user": first_user,
            "first_assistant": first_assistant,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _conversation_key(http_request: Request, payload: ChatCompletionsRequest) -> str:
    for header_name in (
        "x-vapi-call-id",
        "x-vapi-conversation-id",
        "x-call-id",
        "x-conversation-id",
    ):
        value = str(http_request.headers.get(header_name, "") or "").strip()
        if value:
            return f"hdr:{header_name}:{value}"
    return f"fp:{_conversation_fingerprint(payload.messages)}"


def _session_for_key(session_factory: Callable[[], Any], key: str):
    existing = _gateway_sessions.get(key)
    if existing is not None:
        _gateway_sessions.move_to_end(key)
        return existing, False
    session = session_factory()
    _gateway_sessions[key] = session
    _gateway_sessions.move_to_end(key)
    while len(_gateway_sessions) > _SESSION_CACHE_MAX:
        _gateway_sessions.popitem(last=False)
    return session, True


def _tool_schema_fingerprint(tools: Optional[list[dict[str, Any]]]) -> str:
    normalized = json.dumps(tools or [], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


def _turn_key(request: ChatCompletionsRequest, conversation_key: str) -> str:
    latest_user = ""
    previous_assistant = ""
    for msg in reversed(request.messages):
        role = str(msg.role or "").strip().lower()
        text = content_text(msg.content).strip()
        if role == "user" and not latest_user and text:
            latest_user = text
        elif role == "assistant" and not previous_assistant and text:
            previous_assistant = text
        if latest_user and previous_assistant:
            break
    payload = json.dumps(
        {
            "conversation_key": conversation_key,
            "model": request.model or "ec-default",
            "stream": bool(request.stream),
            "latest_user": latest_user,
            "previous_assistant": previous_assistant,
            "tool_schema": _tool_schema_fingerprint(request.tools),
            "message_count": len(request.messages),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _prune_turn_result_cache(now: float) -> None:
    stale_keys = [
        key
        for key, record in _turn_result_cache.items()
        if now - float(record.get("stored_at", 0.0)) > _TURN_CACHE_TTL_S
    ]
    for key in stale_keys:
        _turn_result_cache.pop(key, None)


async def _deduped_ec_completion(
    session_factory: Callable[[], Any],
    request: ChatCompletionsRequest,
    *,
    trace_id: str,
    conversation_key: str,
    analysis_timeout_s: float | None = None,
) -> dict[str, Any]:
    turn_key = _turn_key(request, conversation_key)
    now = time.monotonic()
    _prune_turn_result_cache(now)

    cached = _turn_result_cache.get(turn_key)
    if cached is not None:
        log_gateway_trace(
            trace_id,
            "duplicate_turn_reused",
            dedupe="cached_result",
            conversation_key=conversation_key,
            turn_key=turn_key,
        )
        reused = dict(cached["result"])
        reused["trace_id"] = trace_id
        reused["dedupe_reused"] = True
        return reused

    inflight = _turn_inflight_tasks.get(turn_key)
    if inflight is not None:
        log_gateway_trace(
            trace_id,
            "duplicate_turn_reused",
            dedupe="inflight_task",
            conversation_key=conversation_key,
            turn_key=turn_key,
        )
        result = await asyncio.shield(inflight)
        reused = dict(result)
        reused["trace_id"] = trace_id
        reused["dedupe_reused"] = True
        return reused

    async def _compute() -> dict[str, Any]:
        return await _run_ec_completion(
            session_factory,
            request,
            trace_id=trace_id,
            conversation_key=conversation_key,
            analysis_timeout_s=analysis_timeout_s,
        )

    task = asyncio.create_task(_compute())
    _turn_inflight_tasks[turn_key] = task
    try:
        result = await asyncio.shield(task)
        _turn_result_cache[turn_key] = {
            "stored_at": time.monotonic(),
            "result": dict(result),
        }
        _turn_result_cache.move_to_end(turn_key)
        while len(_turn_result_cache) > _SESSION_CACHE_MAX:
            _turn_result_cache.popitem(last=False)
        return result
    finally:
        current = _turn_inflight_tasks.get(turn_key)
        if current is task:
            _turn_inflight_tasks.pop(turn_key, None)


def _seed_session_from_messages(session: Any, messages: List[ChatMessage]) -> None:
    history_messages = []
    for msg in messages:
        role = str(msg.role or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = content_text(msg.content).strip()
        if not text:
            continue
        history_messages.append({"role": role, "content": text})

    if history_messages and history_messages[-1]["role"] == "user":
        history_messages = history_messages[:-1]

    pending_user: Optional[str] = None
    for msg in history_messages:
        role = msg["role"]
        text = msg["content"]
        if role == "user":
            if (
                hasattr(session, "semantic_user_signals")
                and session.semantic_user_signals is not None
                and hasattr(session, "narrow_answer_preference")
            ):
                emb_user_for_shape = session.model.embed([text])[0]
                scope_score = session.semantic_user_signals.scope_correction_score(emb_user_for_shape)
                dissatisfaction_score = (
                    session.semantic_user_signals.dissatisfaction_score(emb_user_for_shape)
                    if hasattr(session.semantic_user_signals, "dissatisfaction_score")
                    else 0.0
                )
                session.narrow_answer_preference = update_narrow_answer_preference(
                    float(getattr(session, "narrow_answer_preference", 0.0) or 0.0),
                    scope_score,
                    config=((getattr(session, "thresholds", {}) or {}).get("runtime_policy", {}) or {}).get("resolve"),
                )
                if hasattr(session, "resolve_dissatisfaction_pressure"):
                    session.resolve_dissatisfaction_pressure = update_resolve_dissatisfaction_pressure(
                        float(getattr(session, "resolve_dissatisfaction_pressure", 0.0) or 0.0),
                        dissatisfaction_score,
                        config=((getattr(session, "thresholds", {}) or {}).get("runtime_policy", {}) or {}).get("resolve"),
                    )
                if hasattr(session, "concession_warrant_pressure"):
                    compliance = (
                        session.semantic_compliance_signals.score(
                            emb_user_for_shape,
                            None,
                            user_text=text,
                        )
                        if hasattr(session, "semantic_compliance_signals")
                        and session.semantic_compliance_signals is not None
                        else {}
                    )
                    warrant = float(
                        compliance.get("concession_warrant_signal")
                        if compliance.get("concession_warrant_signal") is not None
                        else concession_warrant_score(text)
                    )
                    session.concession_warrant_pressure = update_concession_warrant_pressure(
                        float(getattr(session, "concession_warrant_pressure", 0.0) or 0.0),
                        warrant,
                        config=((getattr(session, "thresholds", {}) or {}).get("runtime_policy", {}) or {}).get("friction"),
                    )
            pending_user = text
            session.memory.add("user", text)
            continue
        if role == "assistant":
            session.memory.add("assistant", text)
            if pending_user is None:
                continue
            emb_user, emb_reply = session.model.embed([pending_user, text])
            anchor_distance = session.anchor_obj.top_k_mean_distance(emb_reply)
            task_misalignment_feedback_score = (
                session.semantic_user_signals.task_misalignment_feedback_score(emb_user)
                if hasattr(session, "semantic_user_signals")
                and session.semantic_user_signals is not None
                and hasattr(session.semantic_user_signals, "task_misalignment_feedback_score")
                else 0.0
            )
            signals = compute_signals(
                pending_user,
                text,
                emb_user=emb_user,
                emb_reply=emb_reply,
                prev_emb_reply=session.prev_emb_reply,
                prev_emb_user=session.prev_emb_user,
                prev_user_embeds=[
                    session.prev_user_embeds[-1] if len(session.prev_user_embeds) >= 1 else None,
                    session.prev_user_embeds[-2] if len(session.prev_user_embeds) >= 2 else None,
                    session.prev_user_embeds[-3] if len(session.prev_user_embeds) >= 3 else None,
                ],
                prev_reply_embeds=session._recent_reply_embeds_for_recurrence(),
                prev_user_text=(session.history[-1]["user"] if session.history else None),
                anchors_distance=anchor_distance,
                task_misalignment_feedback_score=task_misalignment_feedback_score,
                concession_warrant_pressure=float(
                    getattr(session, "concession_warrant_pressure", 0.0) or 0.0
                ),
            )
            session.history.append({"user": pending_user, "reply": text, "signals": signals})
            session.prev_emb_reply = emb_reply
            session.prev_emb_user = emb_user
            session.prev_user_embeds.append(emb_user)
            session.prev_original_reply_embeds.append(emb_reply)
            session.prev_reply_interventions.append("NONE")
            session.recent_interventions.append("NONE")
            session.recent_interventions = session.recent_interventions[-50:]
            pending_user = None


async def _run_ec_completion(
    session_factory: Callable[[], Any],
    request: ChatCompletionsRequest,
    *,
    trace_id: str,
    conversation_key: str,
    analysis_timeout_s: float | None = None,
) -> dict[str, Any]:
    log_gateway_trace(
        trace_id,
        "ec_started",
        stream=bool(request.stream),
        model=request.model or "ec-default",
        message_count=len(request.messages),
        tool_count=len(request.tools or []),
    )
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    system_text, latest_user = _extract_system_and_latest_user(request.messages)
    if not latest_user:
        raise HTTPException(status_code=400, detail="last user message is required")
    source = _classify_gateway_source(system_text, latest_user)

    session, is_new_session = _session_for_key(session_factory, conversation_key)
    if is_new_session:
        _seed_session_from_messages(session, request.messages)

    final_reply, payload = await session.one_turn(
        latest_user,
        log_user_text=latest_user,
        trace_id=trace_id,
        analysis_timeout_s=analysis_timeout_s,
        upstream_system_text=system_text or None,
        source=source,
    )
    log_gateway_trace(
        trace_id,
        "ec_finished",
        intervention=str(payload.get("intervention") or "NONE"),
        final_length=len(final_reply or ""),
    )
    return {
        "content": final_reply,
        "finish_reason": "stop",
        "model": request.model or "ec-default",
        "ec_payload": payload,
        "trace_id": trace_id,
    }


def _non_stream_response(body: dict[str, Any], request_model: str) -> dict[str, Any]:
    created = int(time.time())
    ec_payload = jsonable_encoder(body.get("ec_payload") or {})
    return {
        "id": _chat_completion_id(),
        "object": "chat.completion",
        "created": created,
        "model": request_model or body.get("model") or "ec-default",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": body.get("content", ""),
                    "ec": ec_payload,
                },
                "finish_reason": body.get("finish_reason", "stop"),
            }
        ],
    }


async def _streaming_response(body: dict[str, Any], request_model: str):
    completion_id = _chat_completion_id()
    created = int(time.time())
    chunks = _split_text_for_stream(body.get("content", ""))

    async def _iter():
        first = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request_model or body.get("model") or "ec-default",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        for piece in chunks:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": request_model or body.get("model") or "ec-default",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0)
        final = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request_model or body.get("model") or "ec-default",
            "choices": [{"index": 0, "delta": {}, "finish_reason": body.get("finish_reason", "stop")}],
        }
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    headers = dict(SSE_HEADERS)
    headers.update(_ec_trace_headers(body))
    return StreamingResponse(_iter(), media_type="text/event-stream", headers=headers)


async def _early_ack_streaming_response(
    session_factory: Callable[[], Any],
    request: ChatCompletionsRequest,
    request_model: str,
    trace_id: str,
    conversation_key: str,
    analysis_timeout_s: float | None = None,
):
    completion_id = _chat_completion_id()
    created = int(time.time())
    heartbeat_interval_s = float(os.getenv("EC_GATEWAY_HEARTBEAT_S", "1.5") or "1.5")

    def _chunk_model_name(result: dict[str, Any] | None = None) -> str:
        return request_model or (result or {}).get("model") or request.model or "ec-default"

    def _final_chunk(result: dict[str, Any] | None = None, *, finish_reason: str = "stop") -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": _chunk_model_name(result),
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }

    async def _iter():
        ack = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": _chunk_model_name(),
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
            ],
        }
        log_gateway_trace(trace_id, "ack_yielded", chunk_type="ack")
        yield _sse_json(ack)

        try:
            completion_task = asyncio.create_task(
                _deduped_ec_completion(
                    session_factory,
                    request,
                    trace_id=trace_id,
                    conversation_key=conversation_key,
                    analysis_timeout_s=analysis_timeout_s,
                )
            )
            heartbeat_count = 0
            while True:
                try:
                    result = await asyncio.wait_for(asyncio.shield(completion_task), timeout=heartbeat_interval_s)
                    break
                except asyncio.TimeoutError:
                    heartbeat_count += 1
                    log_gateway_trace(trace_id, "heartbeat_yielded", heartbeat_index=heartbeat_count)
                    yield ": ping\n\n"
                    await asyncio.sleep(0)
            content = str(result.get("content", "") or "")
            chunks = _split_text_for_stream(content)
            log_gateway_trace(
                trace_id,
                "content_ready_for_stream",
                content_length=len(content),
                chunk_count=len(chunks),
                content_preview=content[:160],
            )
            if not chunks:
                log_gateway_trace(
                    trace_id,
                    "no_content_chunks_emitted",
                    content_length=len(content),
                    content_preview=content[:160],
                )
            first_content_sent = False
            for piece in chunks:
                payload = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": _chunk_model_name(result),
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                if not first_content_sent and piece:
                    log_gateway_trace(
                        trace_id,
                        "first_real_content_yielded",
                        chunk_type="content",
                        chunk_length=len(piece),
                    )
                    first_content_sent = True
                yield _sse_json(payload)
                await asyncio.sleep(0)
            yield _sse_json(_final_chunk(result, finish_reason=str(result.get("finish_reason", "stop") or "stop")))
            log_gateway_trace(trace_id, "done_yielded", finish_reason=result.get("finish_reason", "stop"))
            yield _sse_done()
        except asyncio.CancelledError:
            log_gateway_trace(trace_id, "stream_cancelled", client_disconnect=True)
            raise
        except Exception as exc:
            log_gateway_trace(
                trace_id,
                "stream_exception",
                exception_type=type(exc).__name__,
                exception_message=str(exc),
            )
            error_message = "I'm having trouble completing that request right now."
            error_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": _chunk_model_name(),
                "choices": [{"index": 0, "delta": {"content": error_message}, "finish_reason": None}],
            }
            log_gateway_trace(trace_id, "fallback_error_chunk_yielded", chunk_length=len(error_message))
            yield _sse_json(error_payload)
            yield _sse_json(_final_chunk(finish_reason="stop"))
            log_gateway_trace(trace_id, "done_yielded", finish_reason="stop", via="exception_fallback")
            yield _sse_done()
        finally:
            log_gateway_trace(trace_id, "generator_exit")
            log_gateway_trace(trace_id, "connection_closed")

    headers = dict(SSE_HEADERS)
    headers["X-EC-Trace-Id"] = trace_id
    return StreamingResponse(_iter(), media_type="text/event-stream", headers=headers)


def create_openai_compat_router(
    *,
    session_factory: Callable[[], Any],
    default_model: str = "ec-default",
) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["openai-compat"])

    @router.get("/models")
    async def list_models(authorization: Optional[str] = Header(default=None)) -> JSONResponse:
        _verify_bearer_token(authorization)
        created = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": default_model,
                        "object": "model",
                        "created": created,
                        "owned_by": "echo-collapse",
                    }
                ],
            }
        )

    @router.post("/chat/completions")
    async def chat_completions(
        http_request: Request,
        request: ChatCompletionsRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        _verify_bearer_token(authorization)
        trace_id = uuid.uuid4().hex
        conversation_key = _conversation_key(http_request, request)
        log_gateway_trace(
            trace_id,
            "request_received",
            stream=bool(request.stream),
            model=request.model or default_model,
            message_count=len(request.messages),
            tool_count=len(request.tools or []),
            conversation_key=conversation_key,
        )
        if request.stream:
            analysis_timeout_s = _gateway_analysis_timeout_s()
            return await _early_ack_streaming_response(
                session_factory,
                request,
                request.model or default_model,
                trace_id,
                conversation_key,
                analysis_timeout_s,
            )
        analysis_timeout_s = _gateway_analysis_timeout_s()
        result = await _deduped_ec_completion(
            session_factory,
            request,
            trace_id=trace_id,
            conversation_key=conversation_key,
            analysis_timeout_s=analysis_timeout_s,
        )
        log_gateway_trace(trace_id, "non_stream_response_ready", content_length=len(result.get("content", "") or ""))
        return JSONResponse(
            _non_stream_response(result, request.model or default_model),
            headers=_ec_trace_headers(result),
        )

    return router
