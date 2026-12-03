#!/usr/bin/env bash
# SO-101 robotic agent (harness + pi0.5 on the real arm): the web page on this machine's Tailscale address, port 8770.
#   ./start.sh                 real arm
#   DRY_RUN=1 UI_PORT=8771 ./start.sh     no arm, no policy: checks the loop, the planner model and the page
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "$HOME/pi05_inference/venv/bin/python" app.py "$@"
