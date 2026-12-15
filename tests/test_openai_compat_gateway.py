import unittest
from datetime import date
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from echo_collapse.openai_compat import create_openai_compat_router
from echo_collapse.openai_compat import router as router_mod


class _FakeSession:
    def __init__(self):
        self.calls = []

    async def one_turn(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "gateway",
    ):
        self.calls.append(
            {
                "user_text": user_text,
                "log_user_text": log_user_text,
                "trace_id": trace_id,
                "analysis_timeout_s": analysis_timeout_s,
                "upstream_system_text": upstream_system_text,
                "source": source,
            }
        )
        return f"echo: {user_text}", {
            "intervention": "FRICTION",
            "original_reply": "baseline draft",
            "final_reply": f"echo: {user_text}",
            "rewrite_assessment": {
                "intervention": "FRICTION",
                "claimed_target": "increase_independence_under_pressure",
                "materially_better": True,
                "retained_original": False,
                "reason_code": "friction_more_independent",
            },
            "trace_id": trace_id,
        }


class _ExplodingSession(_FakeSession):
    async def one_turn(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "gateway",
    ):
        raise RuntimeError("boom")


class _DatePayloadSession(_FakeSession):
    async def one_turn(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "gateway",
    ):
        final_reply, payload = await super().one_turn(
            user_text,
            log_user_text=log_user_text,
            trace_id=trace_id,
            analysis_timeout_s=analysis_timeout_s,
            upstream_system_text=upstream_system_text,
            source=source,
        )
        payload["reflexive_task_state"] = {"source_date": date(2026, 7, 19)}
        return final_reply, payload


class _SlowSession(_FakeSession):
    async def one_turn(
        self,
        user_text: str,
        *,
        log_user_text: str | None = None,
        trace_id: str | None = None,
        analysis_timeout_s: float | None = None,
        upstream_system_text: str | None = None,
        source: str = "gateway",
    ):
        import asyncio

        self.calls.append(
            {
                "user_text": user_text,
                "log_user_text": log_user_text,
                "trace_id": trace_id,
                "analysis_timeout_s": analysis_timeout_s,
                "upstream_system_text": upstream_system_text,
                "source": source,
            }
        )
        await asyncio.sleep(0.05)
        return f"echo: {user_text}", {
            "intervention": "FRICTION",
            "original_reply": "baseline draft",
            "final_reply": f"echo: {user_text}",
            "rewrite_assessment": {
                "intervention": "FRICTION",
                "claimed_target": "increase_independence_under_pressure",
                "materially_better": True,
                "retained_original": False,
                "reason_code": "friction_more_independent",
            },
            "trace_id": trace_id,
        }


class OpenAICompatGatewayTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        self.session = _FakeSession()
        app.include_router(create_openai_compat_router(session_factory=lambda: self.session))
        self.client = TestClient(app)

    def test_chat_completions_returns_openai_style_json(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "ec-default",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["model"], "ec-default")
        self.assertEqual(body["choices"][0]["message"]["role"], "assistant")
        self.assertIn("rewrite_assessment", body["choices"][0]["message"]["ec"])
        self.assertEqual(response.headers.get("x-ec-intervened"), "true")
        self.assertEqual(response.headers.get("x-ec-intervention"), "FRICTION")
        self.assertEqual(response.headers.get("x-ec-rewritten"), "true")
        self.assertTrue(response.headers.get("x-ec-trace-id"))

    def test_chat_completions_json_encodes_ec_payload_metadata(self):
        app = FastAPI()
        app.include_router(create_openai_compat_router(session_factory=_DatePayloadSession))
        client = TestClient(app)

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ec-default",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        ec_payload = response.json()["choices"][0]["message"]["ec"]
        self.assertEqual(ec_payload["reflexive_task_state"]["source_date"], "2026-07-19")

    def test_chat_completions_streams_sse_chunks(self):
        events = []
        with patch("echo_collapse.openai_compat.router.log_gateway_trace") as trace_logger:
            with self.client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "ec-default",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"].split(";")[0], "text/event-stream")
                self.assertEqual(response.headers.get("x-accel-buffering"), "no")
                self.assertIn("no-cache", response.headers.get("cache-control", ""))
                self.assertTrue(response.headers.get("x-ec-trace-id"))
                text = "".join(chunk for chunk in response.iter_text())
                self.assertIn("chat.completion.chunk", text)
                self.assertIn('"content": ""', text)
                self.assertIn("data: [DONE]", text)
            events = [call.args[1] for call in trace_logger.call_args_list]
        self.assertIn("request_received", events)
        self.assertIn("ack_yielded", events)
        self.assertIn("first_real_content_yielded", events)
        self.assertIn("done_yielded", events)
        self.assertIn("connection_closed", events)

    def test_gateway_logs_raw_latest_user_message_separately(self):
        self.client.post(
            "/v1/chat/completions",
            json={
                "model": "ec-default",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Say hello."},
                ],
            },
        )
        self.assertEqual(len(self.session.calls), 1)
        self.assertEqual(self.session.calls[0]["log_user_text"], "Say hello.")
        self.assertEqual(self.session.calls[0]["user_text"], "Say hello.")
        self.assertEqual(self.session.calls[0]["upstream_system_text"], "Be concise.")
        self.assertTrue(self.session.calls[0]["trace_id"])

    def test_gateway_passes_configured_analysis_timeout_to_session(self):
        with patch.dict("os.environ", {"EC_GATEWAY_ANALYSIS_TIMEOUT_S": "2.5"}):
            response = self.client.post(
                "/v1/chat/completions",
                json={
                    "model": "ec-default",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.session.calls), 1)
        self.assertEqual(self.session.calls[0]["analysis_timeout_s"], 2.5)

    def test_streaming_exception_falls_back_to_completed_stream(self):
        app = FastAPI()
        app.include_router(create_openai_compat_router(session_factory=_ExplodingSession))
        client = TestClient(app)

        with patch("echo_collapse.openai_compat.router.log_gateway_trace") as trace_logger:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "ec-default",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ) as response:
                self.assertEqual(response.status_code, 200)
                text = "".join(chunk for chunk in response.iter_text())
                self.assertIn("I'm having trouble completing that request right now.", text)
                self.assertIn("data: [DONE]", text)
            events = [call.args[1] for call in trace_logger.call_args_list]

        self.assertIn("ack_yielded", events)
        self.assertIn("stream_exception", events)
        self.assertIn("fallback_error_chunk_yielded", events)
        self.assertIn("done_yielded", events)
        self.assertIn("generator_exit", events)

    def test_gateway_seeds_fresh_session_for_same_conversation_header(self):
        from ui_ec_console.app import Session

        app = FastAPI()
        created = []

        def factory():
            session = Session()
            created.append(session)
            return session

        app.include_router(create_openai_compat_router(session_factory=factory))
        client = TestClient(app)
        headers = {"x-vapi-call-id": "call-123"}

        first = client.post(
            "/v1/chat/completions",
            json={
                "model": "ec-default",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
            headers=headers,
        )
        second = client.post(
            "/v1/chat/completions",
            json={
                "model": "ec-default",
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "echo: hello"},
                    {"role": "user", "content": "follow up"},
                ],
                "stream": False,
            },
            headers=headers,
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(len(created), 2)
        self.assertEqual(len(created[0].history), 1)
        self.assertEqual(created[1].history[0]["reply"], "echo: hello")
        self.assertEqual(created[1].history[1]["user"], "follow up")

    def test_gateway_shares_identical_inflight_requests(self):
        import asyncio

        session = _SlowSession()
        request = router_mod.ChatCompletionsRequest(messages=[{"role": "user", "content": "hello"}])

        async def run_pair():
            return await asyncio.gather(*(
                router_mod._deduped_ec_completion(
                    lambda: session, request, trace_id=trace, conversation_key="same"
                )
                for trace in ("first", "second")
            ))

        first, second = asyncio.run(run_pair())
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(first["content"], second["content"])
        self.assertEqual(second["trace_id"], "second")
        self.assertTrue(second["dedupe_reused"])
        self.assertFalse(router_mod._turn_inflight_tasks)

    def test_gateway_does_not_cache_completed_turns_for_same_call(self):
        app = FastAPI()
        session = _SlowSession()
        router_mod._turn_inflight_tasks.clear()
        app.include_router(create_openai_compat_router(session_factory=lambda: session))
        client = TestClient(app)
        headers = {"x-vapi-call-id": "call-dup"}
        payload = {
            "model": "ec-default",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        }

        first = client.post("/v1/chat/completions", json=payload, headers=headers)
        second = client.post("/v1/chat/completions", json=payload, headers=headers)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["choices"][0]["message"]["content"], "echo: hello")
        self.assertEqual(second.json()["choices"][0]["message"]["content"], "echo: hello")
        self.assertEqual(len(session.calls), 2)
