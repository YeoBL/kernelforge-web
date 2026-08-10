#!/bin/zsh
# Stop only the local processes recorded by this KernelForge installation.
set -eu

PROJECT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
LOG_DIR="$PROJECT_DIR/.run"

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
  fi
  rm -f "$pid_file"
}

# Give FastAPI enough time to return the confirmation response to the page.
sleep 1
stop_service frontend
stop_service idle_watchdog
stop_service backend
rm -f "$LOG_DIR/last_activity"
