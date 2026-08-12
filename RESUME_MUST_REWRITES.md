# Must-rewrite deployment checkpoint

Checkpoint created on 2026-08-13 before native deployment.

## Completed locally

- CUDA: 28/28 rewrites implemented and local suites passed.
- Triton: 35/35 rewrites implemented; 110/110 compatibility sweep passed.
- PyTorch: 8/8 rewrites implemented; 110 tasks / 3,300 cases passed.
- JAX: 8/8 rewrites implemented; 110 tasks / 3,300 cases passed.
- Mojo: 9/9 rewrites implemented; focused 22-test suite and prior 110-task sweep passed.
- CuTe: 38/38 sources implemented; compatibility sweep passed before the final native-syntax review.
- Exact 126-pair, hash-locked Modal validation gate implemented.

No Modal deployment, native audit, web build, web deployment, push, or time-limit recalibration has been performed for this checkpoint.

## Resume blocker

Finish the CuTe native-syntax pass:

1. Convert solve-side launch loops to `cutlass.const_expr` / `cutlass.range_constexpr` for scans, sorting, FFT, grid BFS, and APSP.
2. Add compatibility support for `range_constexpr`.
3. Remove unused top-p and window-max scratch arguments.
4. Rerun focused CuTe cases, custom `n=513` scan/sort, `n=8` FFT, and the full 110-task CuTe compatibility sweep.

## Then validate and deploy

1. Run all focused/local suites using `/Users/bingl/Documents/Apps/TorchCode/.venv/bin/python`.
2. Build `.run/must-rewrite-stable.json` with `scripts/build_must_rewrite_manifest.py`.
3. Run `scripts/validate_must_rewrites_local.py` against that manifest.
4. Deploy `scripts/modal_cuda_worker.py`.
5. Run the exact 126-pair native audit with `--concurrency 10` and `--sanitizer-mode full`.
6. Patch and rerun only native failures until all 126 pass.
7. Build and deploy the web application, then commit/push the final production result.

