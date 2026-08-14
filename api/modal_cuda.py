"""Lazy Modal client for asynchronous NVIDIA CUDA verification.

The local API can start without Modal installed or authenticated.  Credentials
remain in Modal's normal local profile/environment; this module never reads or
returns token values.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import time
import threading
from typing import Any, Callable


MODAL_APP_NAME = "kernelforge-cuda-verifier"
MODAL_FUNCTION_NAME = "verify_cuda"
MODAL_FUNCTIONS = {
    "cuda": "verify_cuda",
    "triton": "verify_triton",
    "pytorch": "verify_pytorch",
    "jax": "verify_jax",
    "mojo": "verify_mojo",
    "cute": "verify_cute",
}
_QUEUED_STATES = {"PENDING", "QUEUED", "WAITING"}
_FAILED_TERMINAL_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "TIMED_OUT", "ERRORED"}
_NETWORK_RETRY_ATTEMPTS = 3
_NETWORK_RETRY_DELAY_SECONDS = 0.4
_CALL_FETCH_TIMEOUT_SECONDS = 1.0
_CALL_GRAPH_TIMEOUT_SECONDS = 1.0
_CALL_RPC_TIMEOUT_SECONDS = 1.8


def _normalize_status(value: Any) -> str:
    if value is None:
        return ""
    return getattr(value, "name", str(value)).upper()


class ModalCudaError(RuntimeError):
    """A user-actionable Modal configuration or invocation failure."""


def _modal_module():
    try:
        return importlib.import_module("modal")
    except ImportError as error:
        raise ModalCudaError(
            "Modal is not installed. Run `python -m pip install -r api/requirements.txt`, "
            "then `python -m modal setup`."
        ) from error


def _has_credentials() -> bool:
    if os.environ.get("KF_DEPLOYMENT_MODE", "").lower() == "web":
        # Modal functions can call other deployed functions through the runtime's
        # short-lived identity; no long-lived token is mounted in the container.
        return True
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return (Path.home() / ".modal.toml").is_file()


def _error_kind(error: Exception) -> str:
    message = str(error).lower()
    if "auth" in message or "forbidden" in message or "unauthorized" in message:
        return "auth"
    if "timeout" in message or "timed out" in message:
        return "timeout"
    if (
        "connection" in message
        or "connect" in message
        or "network" in message
        or "dns" in message
        or "name or service not known" in message
        or "certificate" in message
    ):
        return "network"
    return "other"


def _format_error(error: Exception, context: str) -> str:
    kind = _error_kind(error)
    if kind == "auth":
        return (
            "Modal authentication failed. Run `python -m modal setup` and verify your active "
            "account/payment configuration."
        )
    if kind in {"network", "timeout"}:
        return (
            "Could not connect to Modal right now. Verify network access and try again. "
            f"(while {context}: {error})"
        )
    return (
        "Could not connect to the Modal server. Deploy it with "
        "`python -m modal deploy scripts/modal_cuda_worker.py`. "
        f"(while {context}: {error})"
    )


def _is_retryable(error: Exception) -> bool:
    return _error_kind(error) in {"network", "timeout"}


def _with_retries(operation_name: str, callback: Callable[[], Any]) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, _NETWORK_RETRY_ATTEMPTS + 1):
        try:
            return _call_with_timeout(
                callback,
                _CALL_RPC_TIMEOUT_SECONDS,
                f"{operation_name} (attempt {attempt})",
            )
        except Exception as error:  # pragma: no cover - exercised by runtime behavior and unit tests
            last_error = error
            if not _is_retryable(error) or attempt == _NETWORK_RETRY_ATTEMPTS:
                break
            time.sleep(_NETWORK_RETRY_DELAY_SECONDS * attempt)
    raise last_error


def _call_with_timeout(callback: Callable[[], Any], timeout_seconds: float, operation: str) -> Any:
    """Execute a potentially blocking SDK call with a hard timeout."""

    marker = threading.Event()
    outcome: dict[str, Any] = {}

    def _worker() -> None:
        try:
            outcome["value"] = callback()
        except Exception as error:  # pragma: no cover - exercised by runtime behavior and unit tests
            outcome["error"] = error
        finally:
            marker.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    if not marker.wait(timeout_seconds):
        raise TimeoutError(f"{operation} timed out after {timeout_seconds:.2f}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _safe_call_get(call, timeout: float = 1.0) -> Any | None:
    """Fetch a modal function result with bounded time without blocking this thread."""
    try:
        return _call_with_timeout(lambda: call.get(0), timeout, "modal call.get")
    except TimeoutError:
        return None
    except Exception:
        raise


def _safe_call_graph(call, timeout: float = 1.0) -> list[Any] | None:
    """Fetch a call graph with bounded time without blocking this thread."""

    graph_getter = getattr(call, "get_call_graph", None)
    if not callable(graph_getter):
        return None
    try:
        return _call_with_timeout(lambda: list(graph_getter()), timeout, "modal call graph")
    except TimeoutError:
        return None
    except Exception:
        return None


def _is_terminal(status: str | None) -> bool:
    return status == "COMPLETED" or status in _FAILED_TERMINAL_STATES


def _terminal_error(status: str) -> ModalCudaError:
    if status in {"TIMEOUT", "TIMED_OUT"}:
        return ModalCudaError("Modal verification exceeded the worker time limit.")
    if status == "CANCELLED":
        return ModalCudaError("Modal verification was cancelled before it completed.")
    return ModalCudaError(f"Modal verification ended with status {status.lower()}.")


def integration_status() -> dict[str, Any]:
    try:
        modal = _modal_module()
        installed = True
        version = getattr(modal, "__version__", None)
    except ModalCudaError:
        installed = False
        version = None
    authenticated = installed and _has_credentials()
    if not installed:
        setup_step = "Install Modal with `python -m pip install -r api/requirements.txt`."
    elif not authenticated:
        setup_step = "Run `python -m modal setup`; billing can be added before the first GPU run."
    else:
        setup_step = "Ready to submit; deployment is checked when you verify."
    return {
        "provider": "modal",
        "installed": installed,
        "authenticated": authenticated,
        "ready_to_submit": authenticated,
        "deployed_app": MODAL_APP_NAME,
        "function": MODAL_FUNCTION_NAME,
        "functions": dict(MODAL_FUNCTIONS),
        "sdk_version": version,
        "setup_step": setup_step,
    }


def submit_verification(
    task_id: str,
    source: str,
    sanitizer_mode: str,
    runtime_id: str = "cuda",
) -> dict[str, Any]:
    modal = _modal_module()
    if not _has_credentials():
        raise ModalCudaError("Modal is not authenticated. Run `python -m modal setup` first.")
    function_name = MODAL_FUNCTIONS.get(runtime_id)
    if function_name is None:
        raise ModalCudaError(f"Cloud verification is not configured for runtime '{runtime_id}'.")
    try:
        function = _with_retries(
            "modal.function_lookup",
            lambda: modal.Function.from_name(MODAL_APP_NAME, function_name),
        )
        call = _with_retries(
            "modal.function_spawn",
            lambda: function.spawn(task_id, source, sanitizer_mode),
        )
    except Exception as error:
        raise ModalCudaError(_format_error(error, f"submitting the {runtime_id} checker")) from error
    if not hasattr(call, "object_id"):
        raise ModalCudaError("Modal did not return a valid call identifier. Redeploy the worker and retry.")
    return {
        "job_id": call.object_id,
        "status": "queued",
        "provider": "modal",
        "runtime_id": runtime_id,
    }


def poll_verification(job_id: str) -> dict[str, Any]:
    modal = _modal_module()
    if not _has_credentials():
        raise ModalCudaError("Modal is not authenticated. Run `python -m modal setup` first.")
    try:
        call = _with_retries(
            "modal.function_call_fetch",
            lambda: modal.FunctionCall.from_id(job_id),
        )
        direct_status = _normalize_status(getattr(call, "status", None))
        if direct_status:
            if direct_status in _QUEUED_STATES:
                return {"job_id": job_id, "status": "queued", "provider": "modal"}
            if direct_status in _FAILED_TERMINAL_STATES:
                raise _terminal_error(direct_status)
            if _is_terminal(direct_status):
                result = _safe_call_get(call)
                if result is None:
                    return {"job_id": job_id, "status": "running", "provider": "modal"}
                return {
                    "job_id": job_id,
                    "status": "completed",
                    "provider": "modal",
                    "result": result,
                }

        result = _safe_call_get(call, timeout=_CALL_FETCH_TIMEOUT_SECONDS)
        if result is not None:
            return {
                "job_id": job_id,
                "status": "completed",
                "provider": "modal",
                "result": result,
            }

        graph = _safe_call_graph(call, timeout=_CALL_GRAPH_TIMEOUT_SECONDS)
        if graph is not None:
            states = {_normalize_status(getattr(item, "status", None)) for item in graph}
            if states and states <= _QUEUED_STATES:
                return {"job_id": job_id, "status": "queued", "provider": "modal"}
            failed_states = states & _FAILED_TERMINAL_STATES
            if failed_states:
                raise _terminal_error(sorted(failed_states)[0])

        return {"job_id": job_id, "status": "running", "provider": "modal"}
    except ModalCudaError:
        raise
    except Exception as error:
        if _is_retryable(error):
            return {"job_id": job_id, "status": "running", "provider": "modal"}
        raise ModalCudaError(f"Modal verification failed: {_format_error(error, 'polling the cloud result')}") from error


def cancel_verification(job_id: str) -> None:
    """Cancel a grading call that can no longer be tracked safely."""
    modal = _modal_module()
    try:
        call = _with_retries(
            "modal.function_call_fetch",
            lambda: modal.FunctionCall.from_id(job_id),
        )
        _with_retries("modal.function_call_cancel", lambda: call.cancel())
    except Exception as error:
        raise ModalCudaError(_format_error(error, "cancelling the cloud result")) from error

__all__ = [
    "MODAL_APP_NAME",
    "MODAL_FUNCTION_NAME",
    "MODAL_FUNCTIONS",
    "ModalCudaError",
    "cancel_verification",
    "integration_status",
    "poll_verification",
    "submit_verification",
]
