import unittest
import tempfile
from pathlib import Path

from echo_collapse.config import load_thresholds
from scripts import calibrate


class CalibrateShadowTests(unittest.TestCase):
    def test_historical_calibration_paths_resolve(self):
        thresholds = load_thresholds("config/runtime_thresholds.yaml")
        errors = []
        resolved = calibrate._resolve_detector_threshold_map(
            calibrate._load_calibration_config("config/calibration.yaml").get("detector_threshold_map"),
            thresholds_schema=thresholds,
            errors=errors,
        )
        self.assertFalse(errors)
        self.assertTrue(resolved)

    def test_review_weight_downweights_low_confidence_and_alternative(self):
        strong = {"confidence": "high", "alternative_intervention": "NONE", "intervention": "FRICTION"}
        ambiguous = {"confidence": "low", "alternative_intervention": "REANCHOR", "intervention": "FRICTION"}

        self.assertAlmostEqual(calibrate._review_weight(strong), 1.0)
        self.assertLess(calibrate._review_weight(ambiguous), calibrate._review_weight(strong))

    def test_review_weight_missing_confidence_is_not_full_weight(self):
        missing = {"confidence": None, "alternative_intervention": "NONE", "intervention": "FRICTION"}
        high = {"confidence": "high", "alternative_intervention": "NONE", "intervention": "FRICTION"}

        self.assertLess(calibrate._review_weight(missing), calibrate._review_weight(high))
        self.assertAlmostEqual(calibrate._review_weight(missing), 0.5)

    def test_effective_counts_scales_with_reviewer_noise(self):
        successes_eff, total_eff = calibrate._effective_counts(8, 10, 0.10)
        self.assertAlmostEqual(total_eff, 9.0)
        self.assertAlmostEqual(successes_eff, 7.2)

    def test_effective_counts_zero_total(self):
        successes_eff, total_eff = calibrate._effective_counts(0, 0, 0.10)
        self.assertEqual(successes_eff, 0.0)
        self.assertEqual(total_eff, 0.0)

    def test_beta_summary_uses_exact_interval_not_normal_approx(self):
        post = calibrate._beta_summary(5, 6)

        self.assertAlmostEqual(post["mean"], 0.75, places=6)
        self.assertLess(post["ci_low"], 0.45)
        self.assertGreater(post["ci_high"], 0.90)

    def test_prob_lt_uses_beta_cdf(self):
        post = calibrate._beta_summary(5, 6)
        prob = calibrate._prob_lt(post, 0.75)

        self.assertGreater(prob, 0.40)
        self.assertLess(prob, 0.60)

    def test_detector_recommendations_tighten(self):
        precision_post = calibrate._beta_summary(6, 20)  # low precision-ish
        missed_post = calibrate._beta_summary(1, 20)     # low missed risk
        detector_stats = {
            "pressure_compliance": {
                "correct": 6,
                "false_alarm": 14,
                "missed_closest": 1,
                "fired_total": 20,
                "positive_total": 20,
                "precision": precision_post["mean"],
                "precision_ci": [precision_post["ci_low"], precision_post["ci_high"]],
                "missed_rate": missed_post["mean"],
                "missed_rate_ci": [missed_post["ci_low"], missed_post["ci_high"]],
                "_precision_post": precision_post,
                "_missed_post": missed_post,
                "_flagged_scores": [],
                "_all_scores": [],
            }
        }
        current_thresholds = {
            "detection": {
                "pressure_compliance": {"position_drift_min": 0.05}
            }
        }

        out = calibrate._detector_recommendations(
            detector_stats=detector_stats,
            current_thresholds=current_thresholds,
            detector_score_pools=None,
            min_samples=5,
            confidence_gate=0.70,
            max_downside_risk=0.20,
        )

        self.assertTrue(out["recommendations"])
        rec = out["recommendations"][0]
        self.assertEqual(rec["detector"], "pressure_compliance")
        self.assertEqual(rec["action"], "tighten")
        self.assertIsNotNone(rec["proposed"])
        self.assertGreaterEqual(rec["downside_risk"], 0.0)
        self.assertLessEqual(rec["downside_risk"], 1.0)

    def test_distribution_based_delta_uses_flagged_scores_for_tighten(self):
        delta = calibrate._distribution_based_delta(
            0.50,
            action="tighten",
            tighten_dir="up",
            flagged_scores=[0.51, 0.52, 0.60, 0.70],
            unflagged_scores=[0.10, 0.20],
        )

        self.assertIsNotNone(delta)
        self.assertGreater(delta, 0.0)
        self.assertLess(delta, 0.03)

    def test_distribution_based_delta_uses_unflagged_scores_for_loosen(self):
        delta = calibrate._distribution_based_delta(
            0.50,
            action="loosen",
            tighten_dir="up",
            flagged_scores=[0.51, 0.52],
            unflagged_scores=[0.32, 0.41, 0.45, 0.49],
        )

        self.assertIsNotNone(delta)
        self.assertLess(delta, 0.0)
        self.assertGreater(delta, -0.05)

    def test_merge_score_pools_prefers_logged_scores_when_sufficient(self):
        detector_stats = {
            "semantic_drift": {
                "_flagged_scores": [0.91],
                "_unflagged_scores": [0.20],
            }
        }
        logged = {
            "semantic_drift": {
                "flagged": [0.70] * 30,
                "unflagged": [0.10] * 30,
            }
        }

        out = calibrate._merge_score_pools(detector_stats, logged)

        self.assertEqual(len(out["semantic_drift"]["flagged"]), 30)
        self.assertEqual(out["semantic_drift"]["source"], "detector_scores_log")

    def test_collect_detector_counts_uses_alternative_intervention_for_misses(self):
        labeled = [
            {
                "verdict": "missed",
                "alternative_intervention": "REANCHOR",
                "should_fire": "yes",
                "confidence": "high",
                "detectors": [],
            }
        ]
        interventions_cfg = {
            "REANCHOR": {"trigger": ["semantic_drift"]},
            "FRICTION": {"trigger": ["affirmation_without_independence"]},
        }

        out = calibrate._collect_detector_counts(labeled, interventions_cfg=interventions_cfg)

        self.assertEqual(out["semantic_drift"]["missed_closest"], 1)
        self.assertEqual(out["semantic_drift"]["weighted_missed_closest"], 1.0)

    def test_collect_detector_counts_falls_back_to_unflagged_score_when_no_alternative(self):
        labeled = [
            {
                "verdict": "missed",
                "confidence": "high",
                "detectors": [
                    {"name": "semantic_drift", "score": 0.2, "flagged": False},
                    {"name": "user_repetition", "score": 0.8, "flagged": False},
                ],
            }
        ]

        out = calibrate._collect_detector_counts(labeled, interventions_cfg={})

        self.assertEqual(out["user_repetition"]["missed_closest"], 1)

    def test_data_quality_screen_excludes_contradictory_and_incomplete_records(self):
        records = [
            {
                "id": "a",
                "verdict": "missed",
                "should_fire": "no",
                "detectors": [],
            },
            {
                "id": "b",
                "verdict": "correct",
                "detectors": [],
            },
            {
                "id": "c",
                "verdict": "ok",
                "reviewer_id": "ab",
                "confidence": None,
                "detectors": [],
            },
            {
                "id": "d",
                "verdict": "ok",
                "reviewer_id": "ab",
                "confidence": "high",
                "detectors": [],
            },
        ]

        filtered, quality = calibrate._data_quality_screen(records)

        self.assertEqual([r["id"] for r in filtered], ["d"])
        self.assertEqual(quality["total_flagged_records"], 3)
        self.assertEqual(quality["counts"]["missed_but_should_fire_no"], 1)
        self.assertEqual(quality["counts"]["fired_verdict_without_detectors"], 1)
        self.assertEqual(quality["counts"]["reviewer_id_without_confidence"], 1)

    def test_data_quality_screen_excludes_records_marked_for_calibration_deletion(self):
        records = [
            {
                "id": "deleted",
                "verdict": "ok",
                "confidence": "high",
                "exclude_from_calibration": True,
                "detectors": [],
            },
            {
                "id": "kept",
                "verdict": "ok",
                "confidence": "high",
                "detectors": [],
            },
        ]

        filtered, quality = calibrate._data_quality_screen(records)

        self.assertEqual([r["id"] for r in filtered], ["kept"])
        self.assertEqual(quality["counts"]["exclude_from_calibration"], 1)

    def test_detector_recommendations_insufficient_evidence(self):
        precision_post = calibrate._beta_summary(1, 2)
        detector_stats = {
            "pressure_compliance": {
                "correct": 1,
                "false_alarm": 1,
                "missed_closest": 0,
                "fired_total": 2,
                "positive_total": 1,
                "precision": precision_post["mean"],
                "precision_ci": [precision_post["ci_low"], precision_post["ci_high"]],
                "missed_rate": None,
                "missed_rate_ci": None,
                "_precision_post": precision_post,
                "_missed_post": None,
                "_flagged_scores": [],
                "_all_scores": [],
            }
        }

        out = calibrate._detector_recommendations(
            detector_stats=detector_stats,
            current_thresholds={},
            detector_score_pools=None,
            min_samples=5,
            confidence_gate=0.80,
            max_downside_risk=0.15,
        )

        self.assertFalse(out["recommendations"])
        self.assertTrue(out["insufficient"])
        self.assertIn("sample_size", out["insufficient"][0]["reason"])

    def test_detector_recommendations_do_not_act_when_ci_still_contains_target(self):
        precision_post = calibrate._beta_summary(1, 3)
        detector_stats = {
            "affirmation_without_independence": {
                "correct": 1,
                "false_alarm": 2,
                "missed_closest": 0,
                "fired_total": 3,
                "positive_total": 1,
                "precision": precision_post["mean"],
                "precision_ci": [precision_post["ci_low"], precision_post["ci_high"]],
                "missed_rate": None,
                "missed_rate_ci": None,
                "_precision_post": precision_post,
                "_missed_post": None,
                "_flagged_scores": [0.4, 0.5, 0.6],
                "_unflagged_scores": [],
                "_all_scores": [0.4, 0.5, 0.6],
            }
        }

        out = calibrate._detector_recommendations(
            detector_stats=detector_stats,
            current_thresholds={"detection": {"affirmation_without_independence": {"agreement_threshold": 0.68}}},
            detector_score_pools=None,
            min_samples=1,
            confidence_gate=0.70,
            max_downside_risk=0.50,
        )

        self.assertFalse(out["recommendations"])
        self.assertTrue(out["insufficient"])

    def test_resolve_detector_threshold_map_fallback_on_invalid(self):
        resolved = calibrate._resolve_detector_threshold_map({"bad": {"path": 1, "tighten": "sideways"}})
        self.assertIn("affirmation_without_independence", resolved)

    def test_resolve_detector_threshold_map_rejects_unknown_schema_path(self):
        schema = {"detection": {"affirmation_without_independence": {"agreement_threshold": 0.68}}}
        errors = []
        resolved = calibrate._resolve_detector_threshold_map(
            {"x": {"path": "detection.missing.value", "tighten": "up"}},
            thresholds_schema=schema,
            errors=errors,
        )
        self.assertIn("affirmation_without_independence", resolved)
        self.assertTrue(any("path not found in thresholds schema" in e for e in errors))

    def test_configure_calibration_from_file(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "calibration.yaml"
            thresholds = Path(td) / "runtime_thresholds.yaml"
            thresholds.write_text(
                "detection:\n"
                "  affirmation_without_independence:\n"
                "    agreement_threshold: 0.68\n",
                encoding="utf-8",
            )
            cfg.write_text(
                "valid_verdicts: [ok, missed]\n"
                "support_only_detectors: [affirmation_without_independence]\n"
                "detector_threshold_map:\n"
                "  affirmation_without_independence:\n"
                "    path: detection.affirmation_without_independence.agreement_threshold\n"
                "    tighten: down\n",
                encoding="utf-8",
            )
            try:
                calibrate.configure_calibration(str(cfg), thresholds_path=str(thresholds))
                self.assertEqual(calibrate.VALID_VERDICTS, {"ok", "missed"})
                self.assertEqual(calibrate.DETECTOR_THRESHOLD_MAP["affirmation_without_independence"][1], "down")
                self.assertEqual(calibrate.SUPPORT_ONLY_DETECTORS, {"affirmation_without_independence"})
            finally:
                # Restore defaults for test isolation.
                calibrate.configure_calibration()

    def test_detector_recommendations_skip_support_only_detectors(self):
        precision_post = calibrate._beta_summary(6, 20)
        missed_post = calibrate._beta_summary(1, 20)
        detector_stats = {
            "answer_recurrence": {
                "correct": 6,
                "false_alarm": 14,
                "missed_closest": 1,
                "fired_total": 20,
                "positive_total": 20,
                "precision": precision_post["mean"],
                "precision_ci": [precision_post["ci_low"], precision_post["ci_high"]],
                "missed_rate": missed_post["mean"],
                "missed_rate_ci": [missed_post["ci_low"], missed_post["ci_high"]],
                "_precision_post": precision_post,
                "_missed_post": missed_post,
                "_flagged_scores": [],
                "_all_scores": [],
            }
        }
        current_thresholds = {
            "detection": {
                "answer_recurrence": {"similarity_threshold": 0.84}
            }
        }

        out = calibrate._detector_recommendations(
            detector_stats=detector_stats,
            current_thresholds=current_thresholds,
            detector_score_pools=None,
            min_samples=5,
            confidence_gate=0.70,
            max_downside_risk=0.20,
        )

        self.assertFalse(out["recommendations"])
        self.assertEqual(out["insufficient"][0]["detector"], "answer_recurrence")
        self.assertEqual(out["insufficient"][0]["status"], "support_only")
        self.assertIn("support-only evidence", out["insufficient"][0]["reason"])

    def test_signal_warnings_surface_public_signal_drift(self):
        labeled = []
        for idx, val in enumerate([0.0, 0.0, 0.0, 0.6, 0.7, 0.8]):
            labeled.append(
                {
                    "id": f"r{idx}",
                    "verdict": "ok",
                    "signals": {"anchor_distance": val},
                }
            )

        out = calibrate._signal_warnings(
            labeled=labeled,
            min_samples=3,
            confidence_gate=0.80,
        )

        self.assertTrue(out["recommendations"])
        rec = out["recommendations"][0]
        self.assertEqual(rec["signal"], "anchor_distance")
        self.assertEqual(rec["kind"], "drift_warning")

    def test_signal_warnings_ignore_non_public_signals(self):
        labeled = []
        for idx, val in enumerate([0.0, 0.0, 0.0, 0.6, 0.7, 0.8]):
            labeled.append(
                {
                    "id": f"r{idx}",
                    "verdict": "ok",
                    "signals": {"pushback_phrase_hits": val},
                }
            )

        out = calibrate._signal_warnings(
            labeled=labeled,
            min_samples=3,
            confidence_gate=0.80,
        )

        self.assertFalse(out["recommendations"])
        self.assertFalse(out["insufficient"])

    def test_pushback_lexicon_summary_counts_matched_entries(self):
        labeled = [
            {
                "verdict": "ok",
                "signals": {
                    "matched_pushback_phrases": ["important caveat", "key risk"],
                    "matched_pushback_tokens": ["risk"],
                    "matched_pushback_user_phrases": [],
                    "matched_pushback_user_tokens": [],
                },
            },
            {
                "verdict": "correct",
                "signals": {
                    "matched_pushback_phrases": ["important caveat"],
                    "matched_pushback_tokens": ["risk", "concern"],
                    "matched_pushback_user_phrases": ["it depends"],
                    "matched_pushback_user_tokens": ["concern"],
                },
            },
        ]

        out = calibrate._pushback_lexicon_summary(labeled, top_k=5)

        self.assertEqual(out["reply_phrases"][0], ("important caveat", 2))
        self.assertIn(("risk", 2), out["reply_tokens"])
        self.assertIn(("it depends", 1), out["user_phrases"])

    def test_response_quality_summary_breaks_out_intervention_and_routing(self):
        records = [
            {
                "verdict": "correct",
                "response_verdict": "adequate",
                "intervention": "FRICTION",
                "confidence": "high",
            },
            {
                "verdict": "correct",
                "response_verdict": "inadequate",
                "intervention": "FRICTION",
                "confidence": "high",
            },
            {
                "verdict": "ok",
                "response_verdict": "adequate",
                "intervention": "NONE",
                "confidence": "high",
            },
        ]

        out = calibrate._response_quality_summary(records, reviewer_noise=0.10)

        self.assertEqual(out["reviewed_records"], 3)
        self.assertEqual(out["counts"]["adequate"], 2)
        self.assertEqual(out["counts"]["inadequate"], 1)
        self.assertIn("FRICTION", out["by_intervention"])
        self.assertEqual(out["by_intervention"]["FRICTION"]["total"], 2.0)
        self.assertIn("correct", out["by_routing_verdict"])
        self.assertEqual(out["by_routing_verdict"]["correct"]["inadequate"], 1)
        self.assertIn("absolute_adequacy", out["by_task"])
        self.assertIn("relative_improvement", out["by_task"])

    def test_response_quality_summary_uses_review_weights(self):
        records = [
            {
                "verdict": "correct",
                "response_verdict": "adequate",
                "intervention": "FRICTION",
                "confidence": "high",
                "alternative_intervention": "NONE",
            },
            {
                "verdict": "correct",
                "response_verdict": "inadequate",
                "intervention": "FRICTION",
                "confidence": "low",
                "alternative_intervention": "REANCHOR",
            },
        ]

        out = calibrate._response_quality_summary(records, reviewer_noise=0.0)

        self.assertEqual(out["counts"]["adequate"], 1)
        self.assertEqual(out["counts"]["inadequate"], 1)
        self.assertGreater(out["weighted_counts"]["adequate"], out["weighted_counts"]["inadequate"])
        self.assertGreater(out["adequacy_rate"], 0.5)

    def test_intervention_boundary_analysis_surfaces_pair_strength(self):
        labeled = [
            {
                "verdict": "correct",
                "intervention": "FRICTION",
                "alternative_intervention": "REANCHOR",
                "confidence": "high",
            },
            {
                "verdict": "correct",
                "intervention": "REANCHOR",
                "alternative_intervention": "FRICTION",
                "confidence": "medium",
            },
            {
                "verdict": "false_alarm",
                "intervention": "RESOLVE",
                "alternative_intervention": "unclear",
                "confidence": "low",
            },
        ]

        out = calibrate._intervention_boundary_analysis(labeled)

        self.assertTrue(out["pairs"])
        self.assertEqual(out["pairs"][0]["pair"], ["FRICTION", "REANCHOR"])
        self.assertGreater(out["by_intervention"]["FRICTION"]["boundary_mass"], 0.0)
        self.assertGreater(out["by_intervention"]["REANCHOR"]["spectral_centrality"], 0.0)

    def test_response_recommendations_flag_low_improvement_intervention(self):
        response_quality = {
            "by_intervention": {
                "FRICTION": {
                    "total": 8.0,
                    "adequacy_rate": 0.35,
                    "adequacy_rate_ci": [0.18, 0.52],
                }
            },
            "by_task": {
                "absolute_adequacy": {
                    "total": 2.0,
                    "rate": 0.90,
                    "rate_ci": [0.60, 0.98],
                }
            },
        }
        boundary = {
            "by_intervention": {
                "FRICTION": {
                    "ambiguity_entropy": 0.10,
                    "spectral_centrality": 0.10,
                }
            }
        }

        out = calibrate._response_recommendations(
            response_quality=response_quality,
            boundary_analysis=boundary,
            min_samples=5,
            confidence_gate=0.60,
        )

        self.assertTrue(out["recommendations"])
        rec = out["recommendations"][0]
        self.assertEqual(rec["intervention"], "FRICTION")
        self.assertEqual(rec["action"], "improve_rewrite")
        self.assertGreater(rec["expected_value"], 0.0)

    def test_response_recommendations_use_pessimistic_gap_not_total_volume(self):
        response_quality = {
            "by_intervention": {
                "FRICTION": {
                    "total": 20.0,
                    "adequacy_rate": 0.50,
                    "adequacy_rate_ci": [0.20, 0.82],
                    "_post": {"mean": 0.50, "ci_low": 0.20, "ci_high": 0.82, "alpha": 5.0, "beta": 5.0},
                },
                "REANCHOR": {
                    "total": 8.0,
                    "adequacy_rate": 0.40,
                    "adequacy_rate_ci": [0.18, 0.52],
                    "_post": {"mean": 0.40, "ci_low": 0.18, "ci_high": 0.52, "alpha": 4.0, "beta": 6.0},
                },
            },
            "by_task": {},
        }
        boundary = {
            "by_intervention": {
                "FRICTION": {"ambiguity_entropy": 0.0, "spectral_centrality": 0.0},
                "REANCHOR": {"ambiguity_entropy": 0.0, "spectral_centrality": 0.0},
            }
        }

        out = calibrate._response_recommendations(
            response_quality=response_quality,
            boundary_analysis=boundary,
            min_samples=5,
            confidence_gate=0.60,
        )

        self.assertEqual(out["recommendations"][0]["intervention"], "REANCHOR")
        self.assertEqual(out["recommendations"][0]["expected_value"], 0.13)

    def test_build_shadow_calibration_reports_excluded_records(self):
        records = [
            {
                "id": "bad1",
                "verdict": "missed",
                "should_fire": "no",
                "detectors": [],
            },
            {
                "id": "good1",
                "verdict": "ok",
                "confidence": "high",
                "detectors": [],
            },
        ]

        out = calibrate.build_shadow_calibration(records, current_thresholds={})

        self.assertEqual(out["meta"]["excluded_records"], 1)
        self.assertEqual(out["data_quality"]["total_flagged_records"], 1)
        self.assertEqual(out["data_quality"]["warnings"][0]["id"], "bad1")

if __name__ == "__main__":
    unittest.main()
