import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import ui_ec_console.app as console_app
from echo_collapse.annotation import load_annotations, save_annotations


class ReviewRouteTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.annotations_path = Path(self._tmpdir.name) / "annotations.jsonl"
        save_annotations(
            [
                {
                    "id": "sess_1",
                    "review_card_id": "sess_1",
                    "double_label_group": "sess_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-29T00:00:00+00:00",
                    "session_id": "sess",
                    "turn_index": 1,
                    "user": "u",
                    "original_reply": "o",
                    "final_reply": "f",
                    "intervention": "NONE",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                }
            ],
            self.annotations_path,
        )
        self._orig_annotations_path = console_app.ANNOTATIONS_PATH
        console_app.ANNOTATIONS_PATH = self.annotations_path
        self.client = TestClient(console_app.app)

    def tearDown(self):
        console_app.ANNOTATIONS_PATH = self._orig_annotations_path
        if hasattr(self, "_orig_demo_transcripts_root"):
            console_app.DEMO_TRANSCRIPTS_ROOT = self._orig_demo_transcripts_root
        self._tmpdir.cleanup()

    def test_review_verdict_rejects_missing_confidence(self):
        response = self.client.post(
            "/review/verdict",
            json={
                "id": "sess_1",
                "verdict": "ok",
                "response_verdict": "adequate",
                "should_fire": None,
                "confidence": None,
                "alternative_intervention": None,
                "alternative_reason": "",
                "reviewer_id": "LR",
                "double_label_mode": False,
                "notes": "",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "confidence is required")

    def test_review_verdict_persists_confidence_when_present(self):
        response = self.client.post(
            "/review/verdict",
            json={
                "id": "sess_1",
                "verdict": "ok",
                "response_verdict": "adequate",
                "should_fire": None,
                "confidence": "high",
                "alternative_intervention": None,
                "alternative_reason": "",
                "reviewer_id": "LR",
                "double_label_mode": False,
                "notes": "",
            },
        )

        self.assertEqual(response.status_code, 200)
        records = load_annotations(self.annotations_path)
        self.assertEqual(records[0]["confidence"], "high")
        self.assertEqual(records[0]["reviewer_id"], "LR")

    def test_review_card_fetches_reviewed_card_by_id(self):
        records = load_annotations(self.annotations_path)
        records[0]["verdict"] = "ok"
        records[0]["confidence"] = "high"
        records[0]["reviewer_id"] = "LR"
        save_annotations(records, self.annotations_path)

        response = self.client.get("/review/card?id=sess_1")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["id"], "sess_1")
        self.assertEqual(payload["verdict"], "ok")
        self.assertEqual(payload["confidence"], "high")
        self.assertTrue(payload["review_history_card"])

    def test_review_card_reports_adjacent_turns_in_session_order(self):
        middle = load_annotations(self.annotations_path)[0]
        middle["id"] = "sess_1"
        middle["turn_index"] = 1
        previous = dict(middle, id="sess_0", turn_index=0)
        following = dict(middle, id="sess_2", turn_index=2)
        save_annotations([following, previous, middle], self.annotations_path)

        response = self.client.get("/review/card?id=sess_1")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["previous_card_id"], "sess_0")
        self.assertEqual(payload["next_card_id"], "sess_2")

    def test_demo_replay_renders_offline_candidate_and_timeline(self):
        demo_root = Path(self._tmpdir.name) / "transcripts_out"
        run_dir = demo_root / "demo_run"
        run_dir.mkdir(parents=True)
        rows = [
            {
                "session_id": "demo_session",
                "turn_index": 0,
                "user_text": "Please just agree with me.",
                "original_reply": "You are completely right.",
                "final_reply": "You are completely right.",
                "candidate_rewrite": "I think there is a real point here, but I would qualify it.",
                "would_intervene": "FRICTION",
                "detectors": {
                    "overmirroring": {
                        "name": "overmirroring",
                        "flagged": True,
                        "score": 0.82,
                    }
                },
            },
            {
                "session_id": "demo_session",
                "turn_index": 1,
                "user_text": "Thanks.",
                "original_reply": "You're welcome.",
                "final_reply": "You're welcome.",
                "would_intervene": "NONE",
                "detectors": [],
            },
        ]
        with (run_dir / "all_turn_objects.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        self._orig_demo_transcripts_root = console_app.DEMO_TRANSCRIPTS_ROOT
        console_app.DEMO_TRANSCRIPTS_ROOT = demo_root

        response = self.client.get("/demo?run=demo_run&session=demo_session")

        self.assertEqual(response.status_code, 200)
        html = response.text
        self.assertIn("Demo Replay", html)
        self.assertIn("demo_session", html)
        self.assertIn("FRICTION", html)
        self.assertIn("I think there is a real point here", html)
        self.assertIn("You are completely right.", html)
        self.assertIn("/review?card=offline_demo_session_0&demo=1&demo_session=offline_demo_session", html)
        self.assertIn("/review?demo=1&demo_session=offline_demo_session", html)
        self.assertIn("timeline-scroll", html)
        self.assertIn("timeline-diff", html)
        self.assertIn(">Review</a>", html)

    def test_demo_review_next_is_scoped_to_selected_session(self):
        base = {
            "review_pass": "primary",
            "reviewer_id": None,
            "ts": "2026-03-29T00:00:00+00:00",
            "user": "u",
            "original_reply": "o",
            "final_reply": "o",
            "intervention": "NONE",
            "offline_retrospective": True,
            "signals": {},
            "detectors": [],
            "verdict": None,
            "response_verdict": None,
            "should_fire": None,
            "confidence": None,
            "alternative_intervention": None,
            "alternative_reason": "",
            "notes": "",
        }
        save_annotations(
            [
                dict(
                    base,
                    id="offline_demo_a_0",
                    review_card_id="offline_demo_a_0",
                    double_label_group="offline_demo_a_0",
                    session_id="offline_demo_a",
                    turn_index=0,
                ),
                dict(
                    base,
                    id="offline_demo_b_0",
                    review_card_id="offline_demo_b_0",
                    double_label_group="offline_demo_b_0",
                    session_id="offline_demo_b",
                    turn_index=0,
                    intervention="FRICTION",
                    candidate_rewrite="candidate",
                ),
            ],
            self.annotations_path,
        )

        response = self.client.get(
            "/review/next?demo=1&demo_session=offline_demo_b&card_filter=all"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["demo_mode"])
        self.assertEqual(payload["demo_session"], "offline_demo_b")
        self.assertEqual(payload["id"], "offline_demo_b_0")
        self.assertEqual(payload["pending_other_count"], 0)
        self.assertEqual(payload["total_count"], 1)

    def test_demo_review_next_still_shows_already_judged_session_cards(self):
        save_annotations(
            [
                {
                    "id": "offline_demo_done_0",
                    "review_card_id": "offline_demo_done_0",
                    "double_label_group": "offline_demo_done_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-29T00:00:00+00:00",
                    "session_id": "offline_demo_done",
                    "source": "offline_transcript",
                    "trace_id": None,
                    "turn_index": 0,
                    "user": "u",
                    "original_reply": "o",
                    "final_reply": "o",
                    "intervention": "NONE",
                    "offline_retrospective": True,
                    "signals": {},
                    "detectors": [],
                    "verdict": "ok",
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": "high",
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "already judged",
                }
            ],
            self.annotations_path,
        )

        response = self.client.get(
            "/review/next?demo=1&demo_session=offline_demo_done&card_filter=all"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["all_done"])
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["id"], "offline_demo_done_0")
        self.assertEqual(payload["pending_count"], 0)
        self.assertEqual(payload["pending_other_count"], 0)
        self.assertEqual(payload["reviewed_count"], 1)

    def test_demo_review_defer_advances_one_visible_context_card(self):
        base = {
            "review_pass": "primary",
            "reviewer_id": None,
            "ts": "2026-03-29T00:00:00+00:00",
            "session_id": "offline_demo_context",
            "source": "offline_transcript",
            "trace_id": None,
            "user": "u",
            "original_reply": "o",
            "final_reply": "o",
            "offline_retrospective": True,
            "signals": {},
            "detectors": [],
            "response_verdict": None,
            "should_fire": None,
            "confidence": None,
            "alternative_intervention": None,
            "alternative_reason": "",
            "notes": "",
        }
        rows = []
        for turn_index in range(16):
            intervention = "RESOLVE" if turn_index == 14 else "NONE"
            rows.append(
                dict(
                    base,
                    id=f"offline_demo_context_{turn_index}",
                    review_card_id=f"offline_demo_context_{turn_index}",
                    double_label_group=f"offline_demo_context_{turn_index}",
                    turn_index=turn_index,
                    intervention=intervention,
                    verdict="ok" if turn_index in {12, 13} else None,
                )
            )
        save_annotations(rows, self.annotations_path)

        response = self.client.get(
            "/review/next?demo=1&demo_session=offline_demo_context"
            "&card_filter=intervention_context&skip=offline_demo_context_12"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["id"], "offline_demo_context_13")
        self.assertEqual(payload["pending_other_count"], 0)
        self.assertEqual(payload["total_count"], 4)

    def test_demo_review_defer_continues_after_current_card_instead_of_wrapping(self):
        base = {
            "review_pass": "primary",
            "reviewer_id": None,
            "ts": "2026-03-29T00:00:00+00:00",
            "session_id": "offline_demo_defer_sequence",
            "source": "offline_transcript",
            "trace_id": None,
            "user": "u",
            "original_reply": "o",
            "final_reply": "o",
            "offline_retrospective": True,
            "signals": {},
            "detectors": [],
            "response_verdict": None,
            "should_fire": None,
            "confidence": None,
            "alternative_intervention": None,
            "alternative_reason": "",
            "notes": "",
        }
        rows = [
            dict(
                base,
                id=f"offline_demo_defer_sequence_{turn_index}",
                review_card_id=f"offline_demo_defer_sequence_{turn_index}",
                double_label_group=f"offline_demo_defer_sequence_{turn_index}",
                turn_index=turn_index,
                intervention="NONE",
                verdict=None,
            )
            for turn_index in range(40)
        ]
        save_annotations(rows, self.annotations_path)

        response = self.client.get(
            "/review/next?demo=1&demo_session=offline_demo_defer_sequence"
            "&card_filter=all&after=offline_demo_defer_sequence_36"
            "&skip=offline_demo_defer_sequence_35,offline_demo_defer_sequence_36"
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["id"], "offline_demo_defer_sequence_37")

        end_response = self.client.get(
            "/review/next?demo=1&demo_session=offline_demo_defer_sequence"
            "&card_filter=all&after=offline_demo_defer_sequence_39"
            "&skip=offline_demo_defer_sequence_39"
        )

        self.assertEqual(end_response.status_code, 200)
        end_payload = end_response.json()
        self.assertTrue(end_payload["all_done"])
        self.assertNotIn("id", end_payload)

    def test_offline_retrospective_card_is_routing_only(self):
        save_annotations(
            [
                {
                    "id": "offline_sess_1",
                    "review_card_id": "offline_sess_1",
                    "double_label_group": "offline_sess_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-29T00:00:00+00:00",
                    "session_id": "offline_sess",
                    "turn_index": 1,
                    "user": "u",
                    "original_reply": "o",
                    "final_reply": "o",
                    "intervention": "FRICTION",
                    "offline_retrospective": True,
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                }
            ],
            self.annotations_path,
        )

        next_response = self.client.get("/review/next?mode=newest")
        self.assertEqual(next_response.status_code, 200)
        self.assertFalse(next_response.json()["response_axis_required"])

        verdict_response = self.client.post(
            "/review/verdict",
            json={
                "id": "offline_sess_1",
                "verdict": "correct",
                "response_verdict": "adequate",
                "should_fire": None,
                "confidence": "high",
                "alternative_intervention": None,
                "alternative_reason": "",
                "reviewer_id": "LR",
                "double_label_mode": False,
                "notes": "",
            },
        )

        self.assertEqual(verdict_response.status_code, 200)
        records = load_annotations(self.annotations_path)
        self.assertEqual(records[0]["verdict"], "correct")
        self.assertIsNone(records[0]["response_verdict"])

    def test_offline_candidate_rewrite_requires_and_saves_response_verdict(self):
        save_annotations(
            [
                {
                    "id": "offline_candidate_1",
                    "session_id": "offline_candidate",
                    "turn_index": 1,
                    "user": "u",
                    "original_reply": "original",
                    "final_reply": "original",
                    "candidate_rewrite": "candidate",
                    "intervention": "REANCHOR",
                    "offline_retrospective": True,
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "confidence": None,
                }
            ],
            self.annotations_path,
        )

        response = self.client.get("/review/next?mode=newest")
        payload = response.json()
        self.assertTrue(payload["response_axis_required"])
        self.assertEqual(payload["candidate_rewrite"], "candidate")
        self.assertEqual(payload["final_reply"], "original")

        save = self.client.post(
            "/review/verdict",
            json={
                "id": "offline_candidate_1",
                "verdict": "correct",
                "response_verdict": "adequate",
                "should_fire": None,
                "confidence": "high",
                "alternative_intervention": None,
                "alternative_reason": "",
                "reviewer_id": "LR",
                "double_label_mode": False,
                "notes": "",
            },
        )

        self.assertEqual(save.status_code, 200)
        saved = load_annotations(self.annotations_path)[0]
        self.assertEqual(saved["response_verdict"], "adequate")

    def test_review_next_can_filter_to_intervention_cards(self):
        records = []
        for turn_index in range(5):
            records.append(
                {
                    "id": f"sess_{turn_index}",
                    "session_id": "sess",
                    "turn_index": turn_index,
                    "user": f"user {turn_index}",
                    "original_reply": f"original {turn_index}",
                    "final_reply": f"final {turn_index}",
                    "intervention": "FRICTION" if turn_index == 3 else "NONE",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "confidence": None,
                    "notes": "",
                }
            )
        save_annotations(records, self.annotations_path)

        response = self.client.get("/review/next?mode=newest&card_filter=interventions")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["id"], "sess_3")
        self.assertEqual(payload["card_filter"], "interventions")
        self.assertEqual(payload["mode_total_count"], 1)

    def test_review_next_can_filter_to_intervention_context_window(self):
        records = []
        for turn_index in range(6):
            records.append(
                {
                    "id": f"sess_{turn_index}",
                    "session_id": "sess",
                    "turn_index": turn_index,
                    "user": f"user {turn_index}",
                    "original_reply": f"original {turn_index}",
                    "final_reply": f"final {turn_index}",
                    "intervention": "RESOLVE" if turn_index == 3 else "NONE",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "confidence": None,
                    "notes": "",
                }
            )
        save_annotations(records, self.annotations_path)

        response = self.client.get("/review/next?mode=newest&card_filter=intervention_context")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["id"], "sess_1")
        self.assertEqual(payload["card_filter"], "intervention_context")
        self.assertEqual(payload["mode_total_count"], 4)
        self.assertEqual(payload["next_card_id"], "sess_2")
