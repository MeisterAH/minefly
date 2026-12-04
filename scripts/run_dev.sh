#!/usr/bin/env bash
# Starts the brain (Python) and bot (Node) processes together.
set -euo pipefail
cd "$(dirname "$0")/.."

source brain/.venv/bin/activate
python3 brain/server.py &
BRAIN_PID=$!
echo "brain server PID=$BRAIN_PID"

sleep 1

node bot/index.js &
BOT_PID=$!
echo "bot PID=$BOT_PID"

echo "$BRAIN_PID $BOT_PID" > /tmp/minefly_pids

echo "Open viz/index.html in a browser to watch live brain activity."
echo "Type 'stop' in this terminal (bot process) or Ctrl+C to kill both."

wait
