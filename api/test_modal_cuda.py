from __future__ import annotations

import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from api import modal_cuda
from gpu_judge.modal_worker import run_cuda_verification


class _FakeCall:
    object_id = "fc-123"

    def get(self, timeout: int):
        if timeout != 0:
            raise AssertionError("polling must be nonblocking")
        return {"success": True}


class _FakeFunction:
    def spawn(self, *arguments):
        self.arguments = arguments
        return _FakeCall()


class ModalClientTests(unittest.TestCase):
    def test_deployed_callable_lives_in_bundled_gpu_judge_package(self):
        self.assertEqual(run_cuda_verification.__module__, "gpu_judge.modal_worker")

        worker_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_cuda_worker.py"
        specification = importlib.util.spec_from_file_location("modal_cuda_worker", worker_path)
        self.assertIsNotNone(specification)
        self.assertIsNotNone(specification.loader)
        worker = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(worker)

        self.assertEqual(worker.verify_cuda.tag, "verify_cuda")

    def test_submit_uses_deployed_function_and_returns_call_id(self):
        function = _FakeFunction()
        fake_modal = SimpleNamespace(
            Function=SimpleNamespace(from_name=lambda app, name: function),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            result = modal_cuda.submit_verification("vector_add", "source", "basic")

        self.assertEqual(result["job_id"], "fc-123")
        self.assertEqual(function.arguments, ("vector_add", "source", "basic"))

    def test_submit_selects_each_dialect_function(self):
        selected: list[tuple[str, str]] = []

        def from_name(app: str, name: str):
            selected.append((app, name))
            return _FakeFunction()

        fake_modal = SimpleNamespace(Function=SimpleNamespace(from_name=from_name))
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            for runtime_id, function_name in modal_cuda.MODAL_FUNCTIONS.items():
                result = modal_cuda.submit_verification(
                    "vector_add", "source", "basic", runtime_id
                )
                self.assertEqual(result["runtime_id"], runtime_id)
                self.assertEqual(selected[-1][1], function_name)

    def test_poll_returns_completed_result(self):
        fake_modal = SimpleNamespace(
            FunctionCall=SimpleNamespace(from_id=lambda job_id: _FakeCall()),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            result = modal_cuda.poll_verification("fc-123")

        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["result"]["success"])

    def test_poll_distinguishes_modal_queue(self):
        class PendingCall:
            def get(self, timeout: int):
                raise TimeoutError()

            def get_call_graph(self):
                return [SimpleNamespace(status=SimpleNamespace(name="PENDING"))]

        fake_modal = SimpleNamespace(
            FunctionCall=SimpleNamespace(from_id=lambda job_id: PendingCall()),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            result = modal_cuda.poll_verification("fc-queued")

        self.assertEqual(result["status"], "queued")

    def test_cancel_stops_untracked_call(self):
        call = SimpleNamespace(cancel=lambda: None)
        fake_modal = SimpleNamespace(
            FunctionCall=SimpleNamespace(from_id=lambda job_id: call),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal):
            modal_cuda.cancel_verification("fc-123")

    def test_missing_credentials_fails_without_remote_call(self):
        with patch.object(modal_cuda, "_modal_module", return_value=SimpleNamespace()), patch.object(
            modal_cuda, "_has_credentials", return_value=False
        ):
            with self.assertRaisesRegex(modal_cuda.ModalCudaError, "not authenticated"):
                modal_cuda.submit_verification("vector_add", "source", "basic")

    def test_remote_function_timeout_is_terminal_not_running(self):
        class FunctionTimeoutError(Exception):
            pass

        class TimedOutCall:
            def get(self, timeout: int):
                raise FunctionTimeoutError("worker exceeded its limit")

        fake_modal = SimpleNamespace(
            FunctionCall=SimpleNamespace(from_id=lambda job_id: TimedOutCall()),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            with self.assertRaisesRegex(modal_cuda.ModalCudaError, "exceeded"):
                modal_cuda.poll_verification("fc-timeout")

    def test_call_graph_timeout_is_terminal_not_running(self):
        class TimedOutCall:
            def get(self, timeout: int):
                raise TimeoutError()

            def get_call_graph(self):
                return [SimpleNamespace(status=SimpleNamespace(name="TIMEOUT"))]

        fake_modal = SimpleNamespace(
            FunctionCall=SimpleNamespace(from_id=lambda job_id: TimedOutCall()),
        )
        with patch.object(modal_cuda, "_modal_module", return_value=fake_modal), patch.object(
            modal_cuda, "_has_credentials", return_value=True
        ):
            with self.assertRaisesRegex(
                modal_cuda.ModalCudaError,
                r"^Modal verification exceeded the worker time limit\.$",
            ):
                modal_cuda.poll_verification("fc-timeout")


if __name__ == "__main__":
    unittest.main()
