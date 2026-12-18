#!/usr/bin/env bash
# Goldsplit submissions dashboard launcher (read-only).
set -euo pipefail
DASH_REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DASH_REPO_ROOT"
PY="${GOLDSPLIT_DASH_PY:-/root/miniconda3/envs/prod/bin/python}"
export GOLDSPLIT_DASH_HOST="${GOLDSPLIT_DASH_HOST:-127.0.0.1}"
export GOLDSPLIT_DASH_PORT="${GOLDSPLIT_DASH_PORT:-8788}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
exec "$PY" -m dashboard.app
