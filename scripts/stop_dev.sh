#!/usr/bin/env bash
if [ -f /tmp/minefly_pids ]; then
  read -r BRAIN_PID BOT_PID < /tmp/minefly_pids
  kill "$BRAIN_PID" "$BOT_PID" 2>/dev/null || true
  rm -f /tmp/minefly_pids
  echo "stopped brain ($BRAIN_PID) and bot ($BOT_PID)"
else
  echo "no /tmp/minefly_pids found - nothing to stop"
fi
