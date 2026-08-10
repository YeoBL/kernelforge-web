#!/bin/zsh
# Stop the local KernelForge services after one hour without UI activity.
set -eu

PROJECT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
LOG_DIR="$PROJECT_DIR/.run"
ACTIVITY_FILE="$LOG_DIR/last_activity"
TIMEOUT_SECONDS="${KERNELFORGE_IDLE_TIMEOUT_SECONDS:-${TORCHCODE_IDLE_TIMEOUT_SECONDS:-3600}}"

process_belongs_to_kernelforge() {
  local pid="$1"
  local command
  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  [[ "$command" == *"$PROJECT_DIR"* ]]
}

stop_service() {
  local name="$1"
  local pid_file="$LOG_DIR/$name.pid"
  local pid

  [[ -f "$pid_file" ]] || return
  pid="$(<"$pid_file")"
  if kill -0 "$pid" 2>/dev/null && process_belongs_to_kernelforge "$pid"; then
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill "$pid"
    echo "Stopped $name (PID $pid) after $((TIMEOUT_SECONDS / 60)) minutes idle."
  fi
  rm -f "$pid_file"
}

while true; do
  [[ -f "$ACTIVITY_FILE" ]] || exit 0

  now="$(date +%s)"
  last_activity="$(stat -f %m "$ACTIVITY_FILE")"
  if (( now - last_activity >= TIMEOUT_SECONDS )); then
    stop_service backend
    stop_service frontend
    rm -f "$LOG_DIR/idle_watchdog.pid"
    exit 0
  fi

  sleep 30
done
