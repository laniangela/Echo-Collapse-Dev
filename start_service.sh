#!/bin/bash
set -e

# Resolve the launcher before changing directories, including symlink launches.
SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"
cd -P -- "$(dirname "$SCRIPT_PATH")"
PYTHON="$PWD/.venv/bin/python"
HOST="${EC_HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if [ ! -x "$PYTHON" ]; then
    echo "Missing $PYTHON. Follow the setup instructions in README.md." >&2
    exit 1
fi

# Avoid model warmup on a busy port. Uvicorn handles any bind race.
if command -v lsof >/dev/null && lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT is already in use. Choose another PORT or stop the listener." >&2
    exit 1
fi

# The console reads its own .env without executing it as shell code.
unset PYTHONPATH PYTHONHOME
UVICORN_CMD=("$PYTHON" -m uvicorn ui_ec_console.app:app --host "$HOST" --port "$PORT")

# Keep reload opt-in so writing logs cannot interrupt a conversation.
if [ "${EC_RELOAD:-0}" = "1" ]; then
    UVICORN_CMD+=(--reload)
fi

echo "Starting Echo Collapse from $PWD on $HOST:$PORT"
exec "${UVICORN_CMD[@]}"
