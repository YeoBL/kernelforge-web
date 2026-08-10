"""Run untrusted correctness checks in a disposable child process.

The Modal checker container is intentionally reusable so repeated interactive
checks do not pay a several-second container restore on every click.  User code
never executes in that long-lived process: each request gets a fresh working
directory, Python interpreter, process group, resource limits, and (on Modal)
an unprivileged uid/gid.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


CHECKER_TIMEOUT_SECONDS = 85.0
MAX_RESULT_BYTES = 16 * 1024 * 1024
_NOBODY_UID = 65_534
_NOBODY_GID = 65_534
_PACKAGE_ROOT = str(Path(__file__).resolve().parents[1])


class IsolatedCheckerError(RuntimeError):
    """The disposable checker process could not return a valid result."""


def _child_setup() -> None:
    os.setsid()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    # CUDA emulation may legitimately create up to 1,024 worker threads.
    if hasattr(resource, "RLIMIT_NPROC"):
        resource.setrlimit(resource.RLIMIT_NPROC, (2_048, 2_048))
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(_NOBODY_GID)
        os.setuid(_NOBODY_UID)


def _terminate_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_isolated_checker(
    checker: str,
    task_id: str,
    code: str,
    runtime_id: str | None = None,
    *,
    timeout_seconds: float = CHECKER_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute one checker request in a disposable, resource-limited process."""

    workdir = tempfile.mkdtemp(prefix="kernelforge-check-")
    started = time.perf_counter()
    try:
        if os.geteuid() == 0:
            os.chown(workdir, _NOBODY_UID, _NOBODY_GID)
        os.chmod(workdir, 0o700)
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH")
        environment.update({
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONPATH": os.pathsep.join(filter(None, (_PACKAGE_ROOT, existing_pythonpath))),
        })
        payload = json.dumps(
            {"checker": checker, "task_id": task_id, "code": code, "runtime_id": runtime_id}
        ).encode("utf-8")
        stdout_path = os.path.join(workdir, "result.json")
        stderr_path = os.path.join(workdir, "worker.stderr")
        with open(stdout_path, "wb") as stdout_file, open(stderr_path, "wb") as stderr_file:
            process = subprocess.Popen(
                [sys.executable, "-m", "api.isolated_checker_worker"],
                stdin=subprocess.PIPE,
                stdout=stdout_file,
                stderr=stderr_file,
                cwd=workdir,
                env=environment,
                preexec_fn=_child_setup,
            )
            try:
                process.communicate(payload, timeout=timeout_seconds)
            except subprocess.TimeoutExpired as error:
                _terminate_group(process)
                process.communicate()
                raise IsolatedCheckerError(
                    f"The correctness checker exceeded {timeout_seconds:.0f} seconds."
                ) from error
            finally:
                _terminate_group(process)

        with open(stdout_path, "rb") as stdout_file:
            stdout = stdout_file.read(MAX_RESULT_BYTES + 1)
        with open(stderr_path, "rb") as stderr_file:
            stderr = stderr_file.read(2_001)

        if len(stdout) > MAX_RESULT_BYTES:
            raise IsolatedCheckerError("The correctness checker returned too much output.")
        if process.returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            raise IsolatedCheckerError(detail[-2_000:] or "The correctness checker exited unexpectedly.")
        try:
            result = json.loads(stdout)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise IsolatedCheckerError("The correctness checker returned an invalid result.") from error
        if not isinstance(result, dict):
            raise IsolatedCheckerError("The correctness checker returned an invalid result.")
        result["checker_wall_time_ms"] = round((time.perf_counter() - started) * 1_000, 3)
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


__all__ = ["IsolatedCheckerError", "run_isolated_checker"]
