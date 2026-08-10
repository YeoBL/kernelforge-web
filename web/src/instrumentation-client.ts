const CHUNK_RECOVERY_KEY = "kernelforge:chunk-recovery";
const CHUNK_RECOVERY_WINDOW_MS = 30_000;

function errorMessage(value: unknown): string {
  if (value instanceof Error) return `${value.name}: ${value.message}`;
  return String(value ?? "");
}

function isChunkLoadFailure(value: unknown): boolean {
  const message = errorMessage(value);
  return (
    message.includes("ChunkLoadError") ||
    message.includes("Loading chunk") ||
    message.includes("Failed to fetch dynamically imported module")
  );
}

function recoverFromStaleChunk(value: unknown): void {
  if (!isChunkLoadFailure(value)) return;

  try {
    const previousAttempt = Number(sessionStorage.getItem(CHUNK_RECOVERY_KEY) ?? 0);
    const now = Date.now();
    if (now - previousAttempt < CHUNK_RECOVERY_WINDOW_MS) return;

    sessionStorage.setItem(CHUNK_RECOVERY_KEY, String(now));
    window.location.reload();
  } catch {
    // Without session storage there is no safe way to prevent a reload loop.
  }
}

try {
  window.addEventListener("error", (event) =>
    recoverFromStaleChunk(event.error ?? event.message),
  );
  window.addEventListener("unhandledrejection", (event) =>
    recoverFromStaleChunk(event.reason),
  );
} catch {
  // Instrumentation must never prevent the application from hydrating.
}
