import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workspace.name)
        Path("config").symlink_to(ROOT / "config")
        env = patch.dict(os.environ, {"EC_CONSOLE_LOAD_DOTENV": "0", "OPENAI_API_KEY": ""}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        from ui_ec_console import app
        self.console = app

    def files(self):
        return {p.name for p in Path("logs").glob("*")}

    async def test_private_session_keeps_context_only_until_reset(self):
        os.environ["EC_EVALUATION"] = "0"
        session = self.console.Session()
        await session.one_turn("first")
        _, turn = await session.one_turn("second")
        self.assertEqual(len(session.history), 2)
        self.assertIsNotNone(turn["signals"]["prompt_similarity_prev1"])
        self.assertEqual(len(self.console._console_diagnostics_view(turn)["paper_signals"]), 25)
        session.bypass_ec = True
        await session.one_turn("third")
        session.reset_conversation()
        self.assertFalse(session.history or session.memory.turns)
        self.assertFalse(session.prev_user_embeds or session.prev_final_reply_embeds)
        self.assertFalse(session.prev_original_reply_embeds or session.prev_original_reply_sentence_embeds)
        self.assertFalse(session.model._embedding_cache)
        self.assertFalse(self.files())

    async def test_gateway_keeps_separate_turns_without_a_duplicate_last_prompt(self):
        session = self.console.Session()
        prompts = ["Open settings", "Open settings and choose alerts"]
        for prompt in prompts:
            await session.one_turn(prompt, source="gateway")
            self.assertFalse(getattr(session, "_last_gateway_turn_meta", None))
        self.assertEqual([t["user"] for t in session.history], prompts)

    async def test_console_review_survives_reset_and_new_session_by_default(self):
        session = self.console.Session()
        await session.one_turn("evaluation")
        self.assertEqual(self.files(), {"annotations.jsonl"})
        path = Path("logs/annotations.jsonl")
        card = json.loads(path.read_text())
        self.assertEqual(card["user"], "evaluation")
        self.assertTrue(card["original_reply"] and card["final_reply"] and card["signals"])
        request = AsyncMock()
        request.json.return_value = {
            "id": card["id"], "verdict": "ok", "response_verdict": "adequate",
            "reviewer_id": "test", "confidence": "high", "should_fire": "no",
        }
        self.assertEqual((await self.console.review_verdict(request)).status_code, 200)
        session.reset_conversation()
        await self.console.Session().one_turn("next session")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertIsNone(records[0]["verdict"])
        self.assertEqual(records[0]["response_verdict"], "adequate")
        self.assertNotEqual(records[0]["session_id"], records[1]["session_id"])
        self.assertFalse(Path("logs/detector_scores.jsonl").exists())
        self.assertEqual(json.loads(self.console.review_next().body)["total_records_count"], 2)
        self.assertEqual(self.console.calibrate_report(None).status_code, 200)
        os.environ["EC_EVALUATION"] = "0"
        self.assertEqual(json.loads(self.console.review_next().body)["total_records_count"], 0)
        self.assertEqual((await self.console.review_verdict(None)).status_code, 403)
        self.assertEqual((await self.console.review_delete(None)).status_code, 403)
        self.assertEqual(self.console.calibrate_report(None).status_code, 200)

    async def test_controller_has_no_implicit_context(self):
        from echo_collapse import ECController
        engine = ECController()
        first = engine.controller("first", draft="supplied")
        second = engine.controller("second")
        self.assertEqual(first["original_reply"], "supplied")
        self.assertEqual(len(first["signals"]), 25)
        self.assertIsNone(second["signals"]["prompt_similarity_prev1"])
        self.assertFalse(hasattr(engine, "memory") or hasattr(engine, "history"))
        self.assertFalse(engine.model._embedding_cache)
        self.assertFalse(self.files())

    async def test_controller_uses_explicit_prior_context(self):
        from echo_collapse import ECController
        from echo_collapse.turn_engine import TurnRuntimeContext
        engine = ECController()
        prior = engine.model.embed(["repeat"])[0]
        context = TurnRuntimeContext(
            conversation_messages=[{"role": "user", "content": "repeat"}],
            user_text="repeat", system_base="", draft="answer",
            prev_emb_reply=None, prev_emb_user=prior,
            prev_user_embeds=[prior], prev_original_reply_embeds=[],
        )
        self.assertAlmostEqual(engine.evaluate(context).signals["prompt_similarity_prev1"], 1.0)
        self.assertEqual(context.prev_user_embeds, [prior])
        self.assertIsNone(engine.controller("repeat")["signals"]["prompt_similarity_prev1"])

    async def test_gateway_uses_only_supplied_messages(self):
        from echo_collapse.openai_compat import router
        sessions = []

        def factory():
            session = self.console.Session()
            sessions.append(session)
            return session

        for messages in [[("user", "first"), ("assistant", "answer"), ("user", "second")],
                         [("user", "second")], [("user", "second")]]:
            request = router.ChatCompletionsRequest(
                messages=[{"role": role, "content": text} for role, text in messages]
            )
            await router._deduped_ec_completion(factory, request, trace_id="test", conversation_key="same")
        self.assertEqual([len(s.history) for s in sessions], [2, 1, 1])
        self.assertFalse(self.files())
