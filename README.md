# KernelForge

KernelForge is an interactive learning platform for PyTorch exercises and GPU-kernel challenges. It combines worked examples, progressive hints, reference solutions, account-scoped progress, asynchronous cloud grading, profiles, and a public leaderboard.

The hosted application uses a static Next.js frontend, a FastAPI control plane, Supabase authentication and persistence, and isolated Modal workers for native GPU verification.

## Highlights

- 41 PyTorch exercises and 110 GPU-kernel challenges
- CUDA C++, Triton, PyTorch, JAX, Mojo, and CuTe DSL authoring modes
- Thirty targeted correctness cases per GPU challenge
- Native GPU timing for supported CUDA submissions
- Per-user submission history, solve progress, profiles, and leaderboard
- Role-separated user, admin, and superadmin controls
- KaTeX problem statements and contextual explanations for unfamiliar terms

## Architecture

```text
Browser
  |
  +-- Next.js frontend
  |     +-- static curriculum bundle
  |     +-- Supabase Auth session
  |
  +-- FastAPI control plane
        +-- authorization and quotas
        +-- submission persistence
        +-- asynchronous Modal dispatch
              +-- isolated native GPU worker
```

The public repository intentionally excludes production database migrations, credentials, account data, grading records, and environment-specific deployment state.

## Native grading authority

Every learner-facing GPU check is an asynchronous Modal job using the selected
native compiler or framework on an NVIDIA GPU: CUDA, Triton, PyTorch, JAX,
Mojo, or CuTe DSL. The API accepts a result only when it contains the native
Modal authority attestation, the matching runtime and device metadata, and all
30 passing correctness cases.

CPU compatibility interpreters remain in the repository solely as fast
developer unit-test scaffolding. They are not exposed as a check or submission
path and cannot produce learner acceptance, model-solution readiness,
calibration eligibility, or leaderboard baselines. CUDA is currently the only
dialect with performance-valid results; its baseline evidence must additionally
contain native CUDA-event timing provenance and pass the reference certification
gate.

## Local development

Prerequisites:

- Python 3.12 or newer
- Node.js 20 or newer
- npm

Create an environment and install the backend dependencies:

```bash
python3 -m venv .venv
./.venv/bin/pip install -r api/requirements.txt
```

Install and start the frontend:

```bash
cd web
npm ci
npm run dev
```

Run the API in a second terminal:

```bash
./.venv/bin/uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Copy `.env.example` into the appropriate local and hosting-provider environment settings. Never commit real credentials. Browser-visible variables must use only Supabase's public project URL and anonymous key; the service-role key belongs exclusively in the backend secret store.

## Quality checks

```bash
./.venv/bin/python -m unittest discover -s api -p 'test_*.py'
./.venv/bin/python -m unittest discover -s gpu_judge -p 'test_*.py'
cd web
npm run lint
npm run build
```

GPU integration tests require the corresponding Modal deployment and credentials. Unit tests do not require production secrets.

## Security model

- The backend derives identity and privileges from a verified access token.
- User-scoped queries cannot select another user's submissions by changing a URL or request body.
- Admin and superadmin checks are enforced server-side.
- Submission quotas are applied before cloud jobs are dispatched.
- Source code is graded in isolated remote workers.
- Secrets are supplied at deployment time and are not stored in this repository.

If you find a security issue, report it privately to the repository owner rather than opening a public issue with exploit details.

## Acknowledgements

KernelForge's original PyTorch learning track was inspired by and developed from ideas in [duoan/TorchCode](https://github.com/duoan/TorchCode). We are grateful to Duo An and the TorchCode contributors for making a practical, exercise-driven PyTorch curriculum available to learners. KernelForge has since grown into a separate web platform with its own GPU curriculum, cloud graders, account system, and user experience.

The interface also uses open-source projects including Next.js, React, Monaco Editor, FastAPI, Supabase, Modal, KaTeX, and PyTorch.
