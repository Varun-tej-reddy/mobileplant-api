#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
if [ ! -x .venv/bin/python ]; then
    echo "Create this backend's .venv following README.md first."
    exit 1
fi
if [ -z "${PLANT_DB_CONFIG:-}" ] && [ -f .db-config-path ]; then
    export PLANT_DB_CONFIG="$(cat .db-config-path)"
fi
export PLANT_DB_CONFIG="${PLANT_DB_CONFIG:-$PWD/.leaflens.mysql.json}"
if [ ! -r "$PLANT_DB_CONFIG" ]; then
    echo "Set PLANT_DB_CONFIG to your private MySQL configuration or follow README.md for a fresh setup."
    exit 1
fi
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "${API_PORT:-8010}" "$@"
