from __future__ import annotations

import json
import pathlib
import time
from datetime import datetime, timezone
from typing import Any

from .logging_controls import evaluation_enabled

TRACE_LOG_PATH = pathlib.Path("logs/gateway_trace.jsonl")


def log_gateway_trace(
    trace_id: str | None,
    event: str,
    *,
    path: pathlib.Path = TRACE_LOG_PATH,
    **fields: Any,
) -> None:
    if not trace_id or not evaluation_enabled("gateway"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "t_monotonic": time.perf_counter(),
        "trace_id": trace_id,
        "event": event,
        **fields,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
