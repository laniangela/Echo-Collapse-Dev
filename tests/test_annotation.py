import json
import tempfile
import unittest
from pathlib import Path

from echo_collapse.annotation import log_turn, clone_double_label_record, review_group_id
from echo_collapse.metrics import PUBLIC_CALIBRATION_SIGNAL_VERSION


class AnnotationTests(unittest.TestCase):
    def test_log_turn_writes_signal_schema_and_gate_fields(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "annotations.jsonl"
            log_turn(
                session_id="sess",
                turn_index=2,
                user="u",
                original_reply="o",
                final_reply="f",
                intervention="NONE",
                signals={"anchor_distance": 0.4},
                detectors=[],
                analysis_status="complete",
                intervention_selected_before_gate="RESOLVE",
                gate_outcome="adequate",
                rewrite_attempted=False,
                worth_attempting=None,
                worthiness_reason_code="resolve_not_worth_attempting",
                retained_original=None,
                adequacy_reason_code="resolve_original_already_sufficient",
                rewrite_reason_code=None,
                review_priority=50.4,
                path=path,
            )

            rec = json.loads(path.read_text(encoding="utf-8").strip())

        self.assertEqual(rec["signal_schema_version"], PUBLIC_CALIBRATION_SIGNAL_VERSION)
        self.assertEqual(rec["analysis_status"], "complete")
        self.assertEqual(rec["signals"], {"anchor_distance": 0.4})
        self.assertEqual(rec["intervention_selected_before_gate"], "RESOLVE")
        self.assertEqual(rec["gate_outcome"], "adequate")
        self.assertFalse(rec["rewrite_attempted"])
        self.assertEqual(rec["worthiness_reason_code"], "resolve_not_worth_attempting")
        self.assertEqual(rec["adequacy_reason_code"], "resolve_original_already_sufficient")
        self.assertEqual(rec["review_priority"], 50.4)

    def test_clone_double_label_record_preserves_group_and_creates_sibling(self):
        base = {
            "id": "sess_3",
            "review_card_id": "sess_3",
            "double_label_group": "sess_3",
            "review_pass": "primary",
            "reviewer_id": "ab",
            "verdict": "correct",
            "response_verdict": "adequate",
            "user": "u",
            "original_reply": "o",
            "final_reply": "f",
            "intervention": "FRICTION",
            "signals": {},
            "detectors": [],
        }

        dup = clone_double_label_record(
            base,
            reviewer_id="cd",
            verdict="false_alarm",
            response_verdict="inadequate",
            should_fire=None,
            confidence="medium",
            alternative_intervention="REANCHOR",
            notes="second pass",
            sibling_count=1,
        )

        self.assertEqual(review_group_id(dup), "sess_3")
        self.assertEqual(dup["id"], "sess_3__dbl_1")
        self.assertEqual(dup["review_pass"], "double_label")
        self.assertEqual(dup["reviewer_id"], "cd")
        self.assertEqual(dup["verdict"], "false_alarm")
        self.assertEqual(dup["response_verdict"], "inadequate")


if __name__ == "__main__":
    unittest.main()
