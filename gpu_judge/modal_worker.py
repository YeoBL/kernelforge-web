"""Small Modal entrypoint bundled with the GPU judge package.

The deployment intentionally excludes general repository source.  Keeping the
raw callable in this package means ``add_local_python_source('gpu_judge')``
includes the module Modal imports when a GPU container starts.
"""

from __future__ import annotations

import hashlib
import time


def _runner_sha256() -> str:
    """Fingerprint the deployed judge sources used by this container."""

    from pathlib import Path
    import gpu_judge

    root = Path(gpu_judge.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _toolchain(runtime_id: str) -> str:
    """Return the compiler/framework version relevant to one native run."""

    try:
        if runtime_id == "cuda":
            import subprocess

            output = subprocess.check_output(
                ["nvcc", "--version"], text=True, timeout=5
            ).strip().splitlines()
            return output[-1] if output else "nvcc unknown"
        if runtime_id in {"pytorch", "triton", "cute"}:
            import importlib.metadata

            package = {
                "pytorch": "torch",
                "triton": "triton",
                "cute": "nvidia-cutlass-dsl",
            }[runtime_id]
            return f"{package} {importlib.metadata.version(package)}"
        if runtime_id == "jax":
            import jax

            return f"jax {jax.__version__}"
        if runtime_id == "mojo":
            import subprocess

            output = subprocess.check_output(
                ["mojo", "--version"], text=True, timeout=5
            ).strip()
            return output or "mojo unknown"
    except Exception:
        pass
    return f"{runtime_id} toolchain unknown"


def _cloud_metadata(runtime_id: str, started: float) -> dict:
    import subprocess

    device = "NVIDIA GPU"
    compute_capability = "unknown"
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        device, compute_capability = [part.strip() for part in output.split(",", 1)]
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        pass
    requested_gpu = "L4" if runtime_id == "cute" else "T4"
    return {
        "provider": "modal",
        "device": device,
        "compute_capability": compute_capability,
        "runtime_id": runtime_id,
        "runner_sha256": _runner_sha256(),
        "toolchain": _toolchain(runtime_id),
        "worker_time_ms": (time.perf_counter() - started) * 1000,
        "resource_request": {"gpu": requested_gpu, "cpu_cores": 2.0, "memory_gib": 4.0},
    }


def run_cuda_verification(
    task_id: str,
    source: str,
    sanitizer_mode: str = "basic",
) -> dict:
    """Compile one submission with NVCC and run it in an isolated GPU container."""

    from gpu_judge.runtimes.cuda_native import execute_native_cuda

    started = time.perf_counter()
    result = execute_native_cuda(task_id, source, sanitizer_mode=sanitizer_mode)
    result["runtime_id"] = "cuda"
    execution = result.setdefault("execution", {})
    execution.update(
        mode="nvidia_cloud",
        authority="modal_native",
        authoritative=True,
    )
    cloud = result.setdefault("cloud", {})
    cuda_metadata = _cloud_metadata("cuda", started)
    cloud.update(cuda_metadata, provider="modal", runtime_id="cuda")
    cloud["resource_request"] = {"gpu": "T4", "cpu_cores": 2.0, "memory_gib": 2.0}
    return result


def run_framework_verification(
    task_id: str,
    source: str,
    sanitizer_mode: str = "basic",
    *,
    runtime_id: str,
) -> dict:
    """Run one real framework/compiler submission on an NVIDIA GPU."""

    del sanitizer_mode  # CUDA memcheck modes apply only to native CUDA C++.
    from gpu_judge.engine import _SPECS_BY_ID, _make_cases

    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {
            "success": False,
            "error": f"Unknown GPU task '{task_id}'.",
            "passed": 0,
            "total": 0,
            "tests": [],
        }
    cases = _make_cases(spec)
    started = time.perf_counter()
    try:
        if runtime_id == "pytorch":
            from gpu_judge.runtimes.tensor_pytorch import execute_pytorch_code

            result = execute_pytorch_code(source, cases, device="cuda")
        elif runtime_id == "jax":
            from gpu_judge.runtimes.tensor_jax_native import execute_jax_code

            result = execute_jax_code(source, cases)
        elif runtime_id == "triton":
            from gpu_judge.runtimes.triton_native import execute_native_triton

            result = execute_native_triton(source, cases)
        elif runtime_id == "cute":
            from gpu_judge.runtimes.cute_native import execute_native_cute

            result = execute_native_cute(source, cases, task_id=task_id)
        elif runtime_id == "mojo":
            from gpu_judge.runtimes.mojo_native import execute_native_mojo

            result = execute_native_mojo(task_id, source, cases)
        else:
            result = {
                "success": False,
                "error": f"Native Modal checker for '{runtime_id}' is not deployed yet.",
                "passed": 0,
                "total": len(cases),
                "tests": [],
            }
    except Exception as error:
        import traceback

        result = {
            "success": False,
            "error": f"{runtime_id} setup or validation failed.",
            "traceback": "".join(
                traceback.format_exception_only(type(error), error)
            ).strip(),
            "passed": 0,
            "total": len(cases),
            "tests": [],
        }
    result["cloud"] = _cloud_metadata(runtime_id, started)
    result["runtime_id"] = runtime_id
    result["execution"] = {
        "mode": "nvidia_cloud",
        "authority": "modal_native",
        "authoritative": True,
        "checker": f"Native {runtime_id} on Modal",
        "performance_valid": False,
        "disclosure": "Executed by the real framework/compiler on an isolated NVIDIA GPU container.",
    }
    return result


def run_pytorch_verification(task_id: str, source: str, sanitizer_mode: str = "basic") -> dict:
    return run_framework_verification(
        task_id, source, sanitizer_mode, runtime_id="pytorch"
    )


def run_jax_verification(task_id: str, source: str, sanitizer_mode: str = "basic") -> dict:
    return run_framework_verification(task_id, source, sanitizer_mode, runtime_id="jax")


def run_triton_verification(task_id: str, source: str, sanitizer_mode: str = "basic") -> dict:
    return run_framework_verification(
        task_id, source, sanitizer_mode, runtime_id="triton"
    )


def run_cute_verification(task_id: str, source: str, sanitizer_mode: str = "basic") -> dict:
    return run_framework_verification(task_id, source, sanitizer_mode, runtime_id="cute")


def run_mojo_verification(task_id: str, source: str, sanitizer_mode: str = "basic") -> dict:
    return run_framework_verification(task_id, source, sanitizer_mode, runtime_id="mojo")
