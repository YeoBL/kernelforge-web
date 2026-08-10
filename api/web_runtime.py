"""Calls isolated Modal CPU checkers from the public API container."""

from __future__ import annotations

import modal


APP_NAME = "kernelforge-web"


class WebRuntimeError(RuntimeError):
    pass


def _call(function_name: str, task_id: str, code: str, runtime_id: str | None = None) -> dict:
    try:
        function = modal.Function.from_name(APP_NAME, function_name)
        if runtime_id is None:
            result = function.remote(task_id, code)
        else:
            result = function.remote(task_id, code, runtime_id)
    except Exception as error:
        raise WebRuntimeError(f"The isolated checker is temporarily unavailable: {error}") from error
    if not isinstance(result, dict):
        raise WebRuntimeError("The isolated checker returned an invalid result.")
    return result


def check_pytorch(task_id: str, code: str) -> dict:
    return _call("check_pytorch", task_id, code)


__all__ = ["WebRuntimeError", "check_pytorch"]
