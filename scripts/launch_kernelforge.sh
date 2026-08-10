#!/bin/zsh
# Start KernelForge's standalone IDE locally without opening an external browser.
set -eu

PROJECT_DIR="$(cd -- "$(dirname -- "$0")/.." && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
LOG_DIR="$PROJECT_DIR/.run"
FRONTEND_PORT="${KERNELFORGE_FRONTEND_PORT:-3000}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "KernelForge's Python environment is missing. Re-run the project setup." >&2
  exit 1
fi

if [[ -x /opt/homebrew/bin/node ]]; then
  NODE_BIN=/opt/homebrew/bin/node
else
  NODE_BIN="$(command -v node || true)"
fi

if [[ -z "$NODE_BIN" ]]; then
  echo "Node.js is missing. Re-run the project setup." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
touch "$LOG_DIR/last_activity"

backend_ready() {
  curl --silent --fail --max-time 1 http://127.0.0.1:8000/api/tasks >/dev/null 2>&1
}

frontend_ready() {
  curl --silent --fail --max-time 1 "http://127.0.0.1:${FRONTEND_PORT}" >/dev/null 2>&1
}

if ! backend_ready; then
  (
    cd "$PROJECT_DIR"
    nohup "$PYTHON_BIN" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 \
      >"$LOG_DIR/backend.log" 2>&1 &
    echo $! >"$LOG_DIR/backend.pid"
  )
fi

if ! frontend_ready; then
  (
    cd "$PROJECT_DIR/web"
    # Next 16 stores development output in .next/dev. KernelForge also has a
    # CLI launcher, so remove generated output before a cold start to prevent
    # a prior Turbopack/Webpack manifest from referring to missing chunks.
    rm -rf -- "$PROJECT_DIR/web/.next/dev"
    nohup "$NODE_BIN" "$PROJECT_DIR/web/node_modules/next/dist/bin/next" dev \
      --hostname 127.0.0.1 --port "$FRONTEND_PORT" --webpack \
      >"$LOG_DIR/frontend.log" 2>&1 &
    echo $! >"$LOG_DIR/frontend.pid"
  )
fi

if [[ ! -f "$LOG_DIR/idle_watchdog.pid" ]] || ! kill -0 "$(<"$LOG_DIR/idle_watchdog.pid")" 2>/dev/null; then
  nohup "$PROJECT_DIR/scripts/idle_watchdog.sh" >"$LOG_DIR/idle_watchdog.log" 2>&1 &
  echo $! >"$LOG_DIR/idle_watchdog.pid"
fi

for _ in {1..60}; do
  if frontend_ready && backend_ready; then
    # Do not call macOS `open` here: automated launches must not interrupt the
    # user's Safari session. Visual checks use ChatGPT's in-app browser.
    # Keep the launcher process alive so macOS does not reap its local service
    # children when the AppleScript app finishes. The idle watchdog stops both
    # services after an hour without UI activity, at which point this exits.
    while frontend_ready || backend_ready; do
      sleep 30
    done
    exit 0
  fi
  sleep 0.5
done

echo "KernelForge did not start. See $LOG_DIR/backend.log and $LOG_DIR/frontend.log." >&2
exit 1
