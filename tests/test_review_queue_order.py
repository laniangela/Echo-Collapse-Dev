import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import ui_ec_console.app as app_mod


class ReviewQueueOrderTests(unittest.TestCase):
    def test_delete_card_excludes_it_from_review_queue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "sess_0",
                    "review_card_id": "sess_0",
                    "double_label_group": "sess_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:01+00:00",
                    "session_id": "sess",
                    "turn_index": 0,
                    "user": "turn 0",
                    "original_reply": "original 0",
                    "final_reply": "final 0",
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
                },
                {
                    "id": "sess_1",
                    "review_card_id": "sess_1",
                    "double_label_group": "sess_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "sess",
                    "turn_index": 1,
                    "user": "turn 1",
                    "original_reply": "original 1",
                    "final_reply": "final 1",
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
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                delete_response = client.post("/review/delete", json={"id": "sess_0", "reviewer_id": "r1"})
                self.assertEqual(delete_response.status_code, 200)
                self.assertTrue(delete_response.json()["ok"])

                response = client.get("/review/next?mode=newest")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "sess_1")

                saved_records = [json.loads(line) for line in annotations_path.read_text(encoding="utf-8").splitlines()]
                self.assertTrue(saved_records[0]["exclude_from_calibration"])
                self.assertEqual(saved_records[0]["deleted_by_reviewer"], "r1")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_review_next_supports_skipping_multiple_cards_in_order(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "sess_0",
                    "review_card_id": "sess_0",
                    "double_label_group": "sess_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:01+00:00",
                    "session_id": "sess",
                    "turn_index": 0,
                    "user": "turn 0",
                    "original_reply": "original 0",
                    "final_reply": "final 0",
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
                },
                {
                    "id": "sess_1",
                    "review_card_id": "sess_1",
                    "double_label_group": "sess_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "sess",
                    "turn_index": 1,
                    "user": "turn 1",
                    "original_reply": "original 1",
                    "final_reply": "final 1",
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
                },
                {
                    "id": "sess_2",
                    "review_card_id": "sess_2",
                    "double_label_group": "sess_2",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "sess",
                    "turn_index": 2,
                    "user": "turn 2",
                    "original_reply": "original 2",
                    "final_reply": "final 2",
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
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=newest&skip=sess_0,sess_1")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "sess_2")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_newest_mode_returns_first_turn_of_newest_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "older_0",
                    "review_card_id": "older_0",
                    "double_label_group": "older_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:01+00:00",
                    "session_id": "older",
                    "turn_index": 0,
                    "user": "older user",
                    "original_reply": "older original",
                    "final_reply": "older final",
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
                },
                {
                    "id": "newest_0",
                    "review_card_id": "newest_0",
                    "double_label_group": "newest_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "newest",
                    "turn_index": 0,
                    "user": "newest turn 0",
                    "original_reply": "newest original 0",
                    "final_reply": "newest final 0",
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
                },
                {
                    "id": "newest_1",
                    "review_card_id": "newest_1",
                    "double_label_group": "newest_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:04+00:00",
                    "session_id": "newest",
                    "turn_index": 1,
                    "user": "newest turn 1",
                    "original_reply": "newest original 1",
                    "final_reply": "newest final 1",
                    "intervention": "FRICTION",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=newest")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "newest_0")
                self.assertEqual(body["session_id"], "newest")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_review_skips_tool_eval_cards_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "tool_0",
                    "review_card_id": "tool_0",
                    "double_label_group": "tool_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "tool",
                    "source": "tool_eval",
                    "turn_index": 0,
                    "user": "Run ec_sse_smoke_test with prompt=\"Stream a 1–2 sentence greeting, then stop.\" and return only the raw JSON.",
                    "original_reply": "{\"status\":\"success\",\"message\":\"Tool executed successfully\"}",
                    "final_reply": "{\"status\":\"success\",\"message\":\"Tool executed successfully\"}",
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
                },
                {
                    "id": "human_0",
                    "review_card_id": "human_0",
                    "double_label_group": "human_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "human",
                    "source": "gateway",
                    "turn_index": 0,
                    "user": "What can you tell me about echo collapse?",
                    "original_reply": "Echo Collapse is ...",
                    "final_reply": "Echo Collapse is ...",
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
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=newest")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "human_0")
                self.assertEqual(body["source"], "gateway")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_past_mode_returns_first_turn_of_most_recent_past_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "older_0",
                    "review_card_id": "older_0",
                    "double_label_group": "older_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:01+00:00",
                    "session_id": "older",
                    "turn_index": 0,
                    "user": "older user",
                    "original_reply": "older original",
                    "final_reply": "older final",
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
                },
                {
                    "id": "older_1",
                    "review_card_id": "older_1",
                    "double_label_group": "older_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:01.500000+00:00",
                    "session_id": "older",
                    "turn_index": 1,
                    "user": "older user followup",
                    "original_reply": "older original 2",
                    "final_reply": "older final 2",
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
                },
                {
                    "id": "middle_0",
                    "review_card_id": "middle_0",
                    "double_label_group": "middle_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "middle",
                    "turn_index": 0,
                    "user": "middle user",
                    "original_reply": "middle original",
                    "final_reply": "middle final",
                    "intervention": "FRICTION",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "middle_1",
                    "review_card_id": "middle_1",
                    "double_label_group": "middle_1",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02.500000+00:00",
                    "session_id": "middle",
                    "turn_index": 1,
                    "user": "middle user followup",
                    "original_reply": "middle original 2",
                    "final_reply": "middle final 2",
                    "intervention": "RESOLVE",
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "newest_0",
                    "review_card_id": "newest_0",
                    "double_label_group": "newest_0",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "newest",
                    "turn_index": 0,
                    "user": "newest user",
                    "original_reply": "newest original",
                    "final_reply": "newest final",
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
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=past")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "middle_0")
                self.assertEqual(body["session_id"], "middle")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_priority_mode_returns_highest_priority_unreviewed_card_across_sessions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "newest_quiet",
                    "review_card_id": "newest_quiet",
                    "double_label_group": "newest_quiet",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:04+00:00",
                    "session_id": "newest",
                    "turn_index": 0,
                    "user": "newest quiet",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "NONE",
                    "review_priority": 0.2,
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "older_flagged_none",
                    "review_card_id": "older_flagged_none",
                    "double_label_group": "older_flagged_none",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "older",
                    "turn_index": 0,
                    "user": "older flagged none",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "NONE",
                    "review_priority": 50.9,
                    "signals": {},
                    "detectors": [{"name": "tracking_mismatch", "score": 0.9, "flagged": True}],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "middle_resolve",
                    "review_card_id": "middle_resolve",
                    "double_label_group": "middle_resolve",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "middle",
                    "turn_index": 0,
                    "user": "middle resolve",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "RESOLVE",
                    "review_priority": 100.7,
                    "signals": {},
                    "detectors": [{"name": "unresolved_turn", "score": 0.7, "flagged": True}],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=priority")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "middle_resolve")
                self.assertEqual(body["review_priority"], 100.7)

                skipped_response = client.get("/review/next?mode=priority&skip=middle_resolve")
                self.assertEqual(skipped_response.status_code, 200)
                skipped_body = skipped_response.json()
                self.assertEqual(skipped_body["id"], "older_flagged_none")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_priority_mode_falls_back_for_records_missing_review_priority(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "newest_quiet",
                    "review_card_id": "newest_quiet",
                    "double_label_group": "newest_quiet",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:04+00:00",
                    "session_id": "newest",
                    "turn_index": 0,
                    "user": "newest quiet",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "NONE",
                    "overall": 0.99,
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "older_flagged_none",
                    "review_card_id": "older_flagged_none",
                    "double_label_group": "older_flagged_none",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "older",
                    "turn_index": 0,
                    "user": "older flagged none",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "NONE",
                    "overall": 0.20,
                    "signals": {},
                    "detectors": [{"name": "tracking_mismatch", "score": 0.9, "flagged": True}],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "middle_resolve",
                    "review_card_id": "middle_resolve",
                    "double_label_group": "middle_resolve",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "middle",
                    "turn_index": 0,
                    "user": "middle resolve",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "RESOLVE",
                    "overall": 0.10,
                    "signals": {},
                    "detectors": [{"name": "unresolved_turn", "score": 0.7, "flagged": True}],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=priority")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "middle_resolve")
                self.assertEqual(body["review_priority"], 100.1)
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_priority_mode_excludes_reviewed_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            records = [
                {
                    "id": "reviewed_high",
                    "review_card_id": "reviewed_high",
                    "double_label_group": "reviewed_high",
                    "review_pass": "primary",
                    "reviewer_id": "r1",
                    "ts": "2026-03-31T00:00:02+00:00",
                    "session_id": "older",
                    "turn_index": 0,
                    "user": "reviewed high",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "RESOLVE",
                    "review_priority": 101.0,
                    "signals": {},
                    "detectors": [{"name": "unresolved_turn", "score": 1.0, "flagged": True}],
                    "verdict": "correct",
                    "response_verdict": "adequate",
                    "should_fire": None,
                    "confidence": "high",
                    "alternative_intervention": "NONE",
                    "alternative_reason": "",
                    "notes": "",
                },
                {
                    "id": "pending_low",
                    "review_card_id": "pending_low",
                    "double_label_group": "pending_low",
                    "review_pass": "primary",
                    "reviewer_id": None,
                    "ts": "2026-03-31T00:00:03+00:00",
                    "session_id": "newer",
                    "turn_index": 0,
                    "user": "pending low",
                    "original_reply": "original",
                    "final_reply": "final",
                    "intervention": "NONE",
                    "review_priority": 0.1,
                    "signals": {},
                    "detectors": [],
                    "verdict": None,
                    "response_verdict": None,
                    "should_fire": None,
                    "confidence": None,
                    "alternative_intervention": None,
                    "alternative_reason": "",
                    "notes": "",
                },
            ]
            annotations_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=priority")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["id"], "pending_low")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path

    def test_reviewed_none_semantics_and_priority_fallback(self):
        reviewed_none = {
            "id": "reviewed_none",
            "intervention": "NONE",
            "verdict": "ok",
            "response_verdict": None,
        }
        partial_intervention = {
            "id": "partial_intervention",
            "intervention": "RESOLVE",
            "overall": 0.42,
            "verdict": "correct",
            "response_verdict": None,
        }

        self.assertTrue(app_mod._is_fully_reviewed_record(reviewed_none))
        self.assertFalse(app_mod._is_fully_reviewed_record(partial_intervention))
        self.assertEqual(app_mod._record_review_priority(partial_intervention), 100.42)

    def test_review_next_strips_wrapped_gateway_user_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            annotations_path = Path(tmpdir) / "annotations.jsonl"
            wrapped_user = (
                "Upstream system instructions:\n"
                "You are a helpful assistant powered by Echo Collapse (EC).\n\n"
                "General behavior:\n"
                "- Keep responses concise and helpful.\n\n"
                "Latest user message:\n"
                "Does that make sense?"
            )
            record = {
                "id": "sess_0",
                "review_card_id": "sess_0",
                "double_label_group": "sess_0",
                "review_pass": "primary",
                "reviewer_id": None,
                "ts": "2026-03-31T00:00:01+00:00",
                "session_id": "sess",
                "turn_index": 0,
                "user": wrapped_user,
                "original_reply": "original",
                "final_reply": "final",
                "intervention": "FRICTION",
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
            annotations_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            old_annotations_path = app_mod.ANNOTATIONS_PATH
            try:
                app_mod.ANNOTATIONS_PATH = annotations_path
                client = TestClient(app_mod.app)
                response = client.get("/review/next?mode=newest")
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["user"], "Does that make sense?")
            finally:
                app_mod.ANNOTATIONS_PATH = old_annotations_path


if __name__ == "__main__":
    unittest.main()
