#!/bin/bash

# Echo Collapse Service Script
# Starts the Echo Collapse web UI server

set -e

# Configuration
HOST="${EC_HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
WORK_DIR="/Users/appleuser/Desktop/echo_collapse_poc"
VENV_DIR="$WORK_DIR/.venv"
RELOAD="${EC_RELOAD:-0}"
ENV_FILE="$WORK_DIR/.env"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting Echo Collapse Service${NC}"
echo "Host: $HOST"
echo "Port: $PORT"
echo "Working Directory: $WORK_DIR"
echo

# Check if directory exists
if [ ! -d "$WORK_DIR" ]; then
    echo -e "${RED}Error: Working directory $WORK_DIR does not exist${NC}"
    exit 1
fi

# Change to working directory
cd "$WORK_DIR"

# Load project-local environment variables if present.
if [ -f "$ENV_FILE" ]; then
    echo "Loading environment from $ENV_FILE"
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

# Check if virtual environment exists
if [ ! -d "$VENV_DIR" ]; then
    echo -e "${RED}Error: Virtual environment not found at $VENV_DIR${NC}"
    echo "Run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# Kill any existing processes on the port
echo "Checking for existing processes on port $PORT..."
EXISTING_PID=$(lsof -ti tcp:$PORT 2>/dev/null || true)
if [ ! -z "$EXISTING_PID" ]; then
    echo "Killing existing process(es): $EXISTING_PID"
    kill -9 $EXISTING_PID 2>/dev/null || true
    sleep 2
fi

# Activate virtual environment and start server
echo -e "${YELLOW}Starting server...${NC}"

# This app writes logs on each prompt, so full-tree autoreload causes the
# server to restart mid-conversation. Keep reload opt-in for actual code work.
UVICORN_CMD=(.venv/bin/uvicorn ui_ec_console.app:app --host "$HOST" --port "$PORT")
if [ "$RELOAD" = "1" ]; then
    UVICORN_CMD+=(--reload)
fi

echo "Command: ${UVICORN_CMD[*]}"
echo

# Set PYTHONPATH to include the project root
export PYTHONPATH="$WORK_DIR:$PYTHONPATH"

# Demo-friendly default: use full model judging so intervention behavior is more visible.
# Override explicitly if you want the faster lexical-first path again.
export EC_SIGNAL_JUDGE_MODE="${EC_SIGNAL_JUDGE_MODE:-model}"

# Start the server
exec "${UVICORN_CMD[@]}"
