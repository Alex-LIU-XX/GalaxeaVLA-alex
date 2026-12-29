#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8772}"
HOST="${2:-127.0.0.1}"
echo "G0.5 base RL viewer: http://${HOST}:${PORT}/index.html"
exec python3 -m http.server "$PORT" --bind "$HOST" --directory "$ROOT/results/g05_base_rl_viewer"
