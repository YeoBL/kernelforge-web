"""One-shot native compiler probes for KernelForge's optional dialects."""

from __future__ import annotations

import modal


app = modal.App("kernelforge-dialect-probe")

MOJO_IMAGE = (
    modal.Image.from_registry(
        "modular/max-nvidia-full:latest",
        add_python="3.12",
    )
    .entrypoint([])
)

CUTE_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("nvidia-cutlass-dsl", "torch")
)


@app.function(image=MOJO_IMAGE, gpu="T4", timeout=180)
def probe_mojo() -> dict:
    import importlib.metadata
    import subprocess
    import tempfile
    from pathlib import Path

    source = """from std.gpu.host import DeviceContext

def kernel():
    pass

def main() raises:
    var ctx = DeviceContext()
    ctx.enqueue_function[kernel](grid_dim=1, block_dim=1)
    ctx.synchronize()
    print(\"MOJO_GPU_OK\")
"""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "probe.mojo"
        path.write_text(source, encoding="utf-8")
        run = subprocess.run(
            ["mojo", str(path)], capture_output=True, text=True, timeout=120, check=False
        )
    version = subprocess.run(
        ["mojo", "--version"], capture_output=True, text=True, timeout=15, check=False
    )
    try:
        mojo_files = importlib.metadata.files("mojo-compiler-mojo-libs") or []
    except importlib.metadata.PackageNotFoundError:
        mojo_files = []
    gpu_files = [str(path) for path in mojo_files if "gpu" in str(path).lower()][:40]
    return {
        "success": run.returncode == 0 and "MOJO_GPU_OK" in run.stdout,
        "version": version.stdout.strip() or version.stderr.strip(),
        "stdout": run.stdout,
        "stderr": run.stderr,
        "returncode": run.returncode,
        "gpu_library_files": gpu_files,
    }


@app.function(image=CUTE_IMAGE, gpu="T4", timeout=180)
def probe_cute() -> dict:
    import importlib.metadata
    import torch
    import cutlass.cute as cute

    return {
        "success": torch.cuda.is_available() and cute is not None,
        "version": importlib.metadata.version("nvidia-cutlass-dsl"),
        "device": torch.cuda.get_device_name(0),
    }


@app.local_entrypoint()
def main():
    print({"mojo": probe_mojo.remote(), "cute": probe_cute.remote()})
