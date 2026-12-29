#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-8773}"
HOST="${2:-127.0.0.1}"
echo "G0.5 trajectory score viewer: http://${HOST}:${PORT}/index.html"
exec python3 -m http.server "$PORT" --bind "$HOST" --directory "$ROOT/results/g05_traj_score_viewer"
