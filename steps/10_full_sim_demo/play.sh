#!/bin/bash
# Step 10 playground: the guided UR5e live in the MuJoCo viewer.
#   bash steps/10_full_sim_demo/play.sh                      # sim (no brand)
#   bash steps/10_full_sim_demo/play.sh --brand fanuc
#   bash steps/10_full_sim_demo/play.sh --brand kuka --rsi engineered
# macOS: the passive viewer needs mjpython. Run it through the venv's python, not as
# .venv/bin/mjpython: its shebang breaks ("bad interpreter") if the repo path contains a space.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
PY="$REPO/.venv/bin/python"
if [[ "$(uname)" == "Darwin" ]]; then
  exec "$PY" "$REPO/.venv/bin/mjpython" "$REPO/sim/playground.py" "$@"
else
  exec "$PY" "$REPO/sim/playground.py" "$@"
fi
