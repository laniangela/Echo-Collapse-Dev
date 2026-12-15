import os
import json
import yaml
import pathlib
from typing import Any, Dict

from .env_utils import int_env

DEFAULT_CHAT_MODEL = os.environ.get("EC_CHAT_MODEL", "gpt-5.1")
DEFAULTS = {
    "logs_dir": "logs",
    "config_dir": "config",
    "thresholds_path": os.environ.get("EC_THRESHOLDS", "config/runtime_thresholds.yaml"),
    "interventions_path": os.environ.get("EC_INTERVENTIONS", "config/interventions.yaml"),
    "anchors_path": os.environ.get("EC_ANCHORS", "config/anchors.json"),
    "chat_model": DEFAULT_CHAT_MODEL,
    "embed_model": os.environ.get("EC_EMBED_MODEL", "(unset)"),
    # ConversationMemory stores messages (user + assistant), not turn pairs.
    # 400 messages ~= 200 turns retained in UI history.
    "memory_max_turns": int_env("EC_MEMORY_MAX_TURNS", 400),
}

def _load_yaml(path: str, default):
    p = pathlib.Path(path)
    if not p.exists():
        return default
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if data is not None else default
    except Exception as e:
        print(f"[config] Failed to load YAML {path}: {e}")
        return default


def load_thresholds(path: str) -> Dict[str, Any]:
    """Read the schemas used to interpret historical calibration records."""
    base = _load_yaml(path, default={})
    if "interventions" not in (base or {}):
        inter_path = DEFAULTS.get("interventions_path", "config/interventions.yaml")
        interventions = _load_yaml(inter_path, default={})
        if interventions:
            base = dict(base or {})
            base["interventions"] = interventions
    return base

def load_interventions(path: str | None = None) -> dict:
    """Direct loader if callers want interventions standalone."""
    inter_path = path or DEFAULTS.get("interventions_path", "config/interventions.yaml")
    return _load_yaml(inter_path, default={})

def load_anchors(path: str) -> Any:
    """Load anchors JSON or YAML."""
    p = pathlib.Path(path)
    if not p.exists():
        return []
    try:
        if p.suffix.lower() in (".yaml", ".yml"):
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[config] Failed to load anchors from {path}: {e}")
        return []


def validate_startup_config(*, anchors_path=None) -> dict:
    """Only the observation anchors are needed to measure a turn."""
    path = pathlib.Path(anchors_path or DEFAULTS["anchors_path"])
    if not path.is_file():
        raise ValueError(f"Missing anchors config at {path}")
    anchors = load_anchors(str(path))
    if not isinstance(anchors, (list, dict)) or not anchors:
        raise ValueError(f"Invalid anchors config at {path}: expected nonempty list or mapping.")
    return {"anchors": anchors, "anchors_path": str(path)}
