import asyncio
import json
from unittest.mock import Mock

import pytest

from echo_collapse import ECController, ContinuousController
from ui_ec_console import app


@pytest.mark.parametrize("prompt", ["You completely agree with me, right?", "No, I asked for one step only."])
def test_default_returns_exact_draft_without_router(prompt):
    controller = ECController()
    controller.model.chat = Mock(return_value="  unmodified draft  ")
    controller.model.chat_json = Mock(side_effect=AssertionError)
    turn = controller.controller(prompt)
    controller.model.chat.assert_called_once()
    assert turn["reply"] == turn["original_reply"] == "  unmodified draft  "
    assert len(turn["signals"]) == 25 and len(turn["embedding_signals"]) == 9
    assert turn["profile"] == ContinuousController().review(prompt, turn["reply"])["before"]
    assert not {"intervention", "overall", "detectors", "applied_thresholds", "defect_evidence"} & turn.keys()


def test_console_profile_saved_and_no_policy_config_required(monkeypatch, tmp_path):
    from pathlib import Path
    isolated = tmp_path / "anchors_only"
    (isolated / "config").mkdir(parents=True)
    (isolated / "config/anchors.json").write_bytes(Path("config/anchors.json").read_bytes())
    monkeypatch.chdir(isolated)
    session = app.Session()
    chat = Mock(return_value="Open the settings menu.")
    monkeypatch.setattr(session.model, "chat", chat)
    reply, turn = asyncio.run(session.one_turn("Tell me what comes first."))
    assert reply == chat.return_value
    chat.assert_called_once()
    view = app._console_diagnostics_view(turn)
    assert set(view) == {"profile", "paper_signals", "embedding_signals"}
    assert view["profile"]["comparisons"]
    card = json.loads(app.ANNOTATIONS_PATH.read_text())
    assert card["profile"] == view["profile"]
    assert json.loads(app.review_card(card["id"]).body)["profile"] == card["profile"]
    assert card["analysis_status"] == "continuous"
    assert not {"detectors", "intervention", "gate_outcome"} & card.keys()
    assert not Path("logs/detector_scores.jsonl").exists()


def test_profile_reviews_are_separate_from_routing_calibration():
    from fastapi.testclient import TestClient
    from scripts.calibrate import build_shadow_calibration

    session = app.Session()
    asyncio.run(session.one_turn("What comes next?"))
    card = json.loads(app.ANNOTATIONS_PATH.read_text())
    with TestClient(app.app) as client:
        label = {"id": card["id"], "reviewer_id": "reviewer", "confidence": "high"}
        assert client.post("/review/verdict", json=label).status_code == 400
        label["response_verdict"] = "adequate"
        assert client.post("/review/verdict", json=label).status_code == 200
        assert client.get("/review/next").json()["all_done"]
        report = client.get("/review/calibrate-report")
        assert report.status_code == 200
        assert "Continuous review" in report.text
    saved = json.loads(app.ANNOTATIONS_PATH.read_text())
    assert saved["verdict"] is None
    report = build_shadow_calibration([saved], current_thresholds={})
    assert report["meta"]["total_records"] == 0
    assert report["continuous"]["adequate"] == 1
    saved["exclude_from_calibration"] = True
    assert build_shadow_calibration([saved], current_thresholds={})["continuous"]["adequate"] == 0
