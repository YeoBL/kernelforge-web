"""Modal deployment for the authenticated KernelForge Web API and CPU checkers."""

from __future__ import annotations

import modal


APP_NAME = "kernelforge-web"

COMMON_BASE = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi>=0.115",
        "httpx>=0.27",
        "modal>=1.3,<2",
        "numpy>=1.26",
        "pydantic>=2",
    )
    # Checker children drop to uid/gid 65534. They need traverse-only access to
    # /root so Python can import the read-only source mounts below.
    .run_commands("chmod 0755 /root")
)


def _with_sources(image: modal.Image) -> modal.Image:
    """Mount project sources after all dependency-building image steps."""
    return (
        image.add_local_python_source("api", "gpu_judge", "torch_judge")
        .add_local_file(
            "gpu_judge/runtimes/cuda_emulator_runtime.hpp",
            "/root/gpu_judge/runtimes/cuda_emulator_runtime.hpp",
        )
        .add_local_dir("templates", "/root/templates")
        .add_local_dir("solutions", "/root/solutions")
    )

# Keep the request-serving image small. The public API only reads curriculum
# metadata and delegates untrusted execution to the isolated checker Functions;
# it does not need a compiler or the 700+ MB PyTorch wheel.
API_IMAGE = _with_sources(COMMON_BASE)
CPU_TORCH_BASE = COMMON_BASE.uv_pip_install(
    "torch",
    index_url="https://download.pytorch.org/whl/cpu",
)
PYTORCH_IMAGE = _with_sources(CPU_TORCH_BASE)

with API_IMAGE.imports():
    from api.main import app as _fastapi_app

app = modal.App(APP_NAME)
WEB_SECRETS = [
    modal.Secret.from_name("kernelforge-web-secrets"),
    modal.Secret.from_name("kernelforge-reconcile-secret"),
]


@app.function(
    name="check_pytorch",
    image=PYTORCH_IMAGE,
    cpu=2.0,
    memory=3072,
    timeout=90,
    block_network=True,
    restrict_modal_access=True,
    # Keep only a short retry window. Longer edit sessions should scale to zero
    # rather than costing more than a native GPU verification.
    scaledown_window=30,
    enable_memory_snapshot=True,
)
def check_pytorch(task_id: str, code: str) -> dict:
    from api.isolated_checker import run_isolated_checker

    return run_isolated_checker("pytorch", task_id, code)


@app.function(
    name="reconcile_submission",
    image=API_IMAGE,
    secrets=WEB_SECRETS,
    cpu=0.125,
    memory=128,
    timeout=1900,
    scaledown_window=2,
    single_use_containers=True,
)
def reconcile_submission_worker(submission_id: str) -> dict:
    """Track one grading call only for as long as that call is active."""
    from api.web_cloud_submissions import follow_submission

    return follow_submission(submission_id)


@app.function(
    name="resume_active_submissions",
    image=API_IMAGE,
    secrets=WEB_SECRETS,
    cpu=0.125,
    memory=128,
    timeout=60,
    scaledown_window=2,
    single_use_containers=True,
)
def resume_active_submissions() -> dict[str, int]:
    """Attach reconcilers to rows left active by an interrupted deployment."""
    from api.web_submission_store import active_submission_ids

    identifiers = active_submission_ids(user_id=None, limit=250)
    for submission_id in identifiers:
        reconcile_submission_worker.spawn(submission_id)
    return {"resumed": len(identifiers)}


@app.function(
    name="web_api",
    image=API_IMAGE,
    secrets=WEB_SECRETS,
    cpu=1.0,
    memory=2048,
    timeout=300,
    # Most curriculum data is served statically; authenticated API traffic can
    # scale down quickly between interactions.
    scaledown_window=2,
    enable_memory_snapshot=True,
)
@modal.concurrent(max_inputs=64, target_inputs=48)
@modal.asgi_app()
def web_api():
    return _fastapi_app
