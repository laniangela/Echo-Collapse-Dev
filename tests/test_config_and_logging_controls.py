import pytest

from echo_collapse.config import validate_startup_config
from echo_collapse.logging_controls import sanitize_for_log


def test_startup_requires_anchors(tmp_path):
    with pytest.raises(ValueError, match="Missing anchors"):
        validate_startup_config(anchors_path=tmp_path / "missing.json")
    assert validate_startup_config()["anchors"]


def test_sanitize_for_log_redacted_mode(monkeypatch):
    monkeypatch.setenv("EC_LOG_PII_MODE", "redacted")
    payload = {
        "user": "contact me at me@example.com or 415-555-1212",
        "signals": {"x": 1.0},
        "reply": "SSN is 111-22-3333",
    }
    out = sanitize_for_log(payload)
    assert "[REDACTED_EMAIL]" in out["user"]
    assert "[REDACTED_PHONE]" in out["user"]
    assert "[REDACTED_SSN]" in out["reply"]
