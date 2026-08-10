"""Deployable Modal worker for KernelForge's native CUDA verification.

Deploy from the repository root:
    python -m modal deploy scripts/modal_cuda_worker.py
"""

from __future__ import annotations

import modal

from gpu_judge.cloud_limits import CLOUD_TIMEOUT_SECONDS
from gpu_judge.modal_worker import (
    run_cuda_verification,
    run_cute_verification,
    run_jax_verification,
    run_mojo_verification,
    run_pytorch_verification,
    run_triton_verification,
)


CUDA_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .add_local_python_source("gpu_judge")
)

TORCH_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("torch")
    .add_local_python_source("gpu_judge")
)

JAX_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("jax[cuda12]")
    .add_local_python_source("gpu_judge")
)

CUTE_IMAGE = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("nvidia-cutlass-dsl", "torch")
    .add_local_python_source("gpu_judge")
)

MOJO_IMAGE = (
    modal.Image.from_registry(
        "modular/max-nvidia-full:latest",
        add_python="3.12",
    )
    .entrypoint([])
    .add_local_python_source("gpu_judge")
)

app = modal.App("kernelforge-cuda-verifier", image=CUDA_IMAGE, include_source=False)


verify_cuda = app.function(
    name="verify_cuda",
    gpu="T4",
    cpu=2.0,
    # These checks compile one small translation unit at a time.  Keeping the
    # reservation modest improves T4 scheduling availability and limits cost.
    memory=2048,
    timeout=CLOUD_TIMEOUT_SECONDS["cuda"],
    block_network=True,
    restrict_modal_access=True,
    single_use_containers=True,
)(run_cuda_verification)


def _gpu_function(
    name: str,
    image: modal.Image,
    *,
    runtime_id: str,
    gpu: str = "T4",
):
    return app.function(
        name=name,
        image=image,
        gpu=gpu,
        cpu=2.0,
        memory=4096,
        timeout=CLOUD_TIMEOUT_SECONDS[runtime_id],
        block_network=True,
        restrict_modal_access=True,
        single_use_containers=True,
    )


verify_pytorch = _gpu_function(
    "verify_pytorch", TORCH_IMAGE, runtime_id="pytorch"
)(run_pytorch_verification)
verify_triton = _gpu_function(
    "verify_triton", TORCH_IMAGE, runtime_id="triton"
)(run_triton_verification)
verify_jax = _gpu_function(
    "verify_jax", JAX_IMAGE, runtime_id="jax"
)(run_jax_verification)
verify_cute = _gpu_function(
    "verify_cute", CUTE_IMAGE, runtime_id="cute", gpu="L4"
)(run_cute_verification)
verify_mojo = _gpu_function(
    "verify_mojo", MOJO_IMAGE, runtime_id="mojo"
)(run_mojo_verification)
