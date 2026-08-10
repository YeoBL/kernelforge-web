"""Representative smoke checks for the isolated CUDA emulator prototype."""

from __future__ import annotations

from gpu_judge.runtimes.cuda_emulator import execute_cuda_code


SAMPLES = {
    "vector_add": r"""
__global__ void kernel(const float* a, const float* b, float* out, int n) {
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {
        out[index] = a[index] + b[index];
    }
}
""",
    "matrix_add": r"""
__global__ void kernel(const float* a, const float* b, float* out, int rows, int cols) {
    int col = int(blockIdx.x * blockDim.x + threadIdx.x);
    int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (row < rows && col < cols) {
        int index = row * cols + col;
        out[index] = a[index] + b[index];
    }
}
""",
    "count_volume_value": r"""
__global__ void kernel(const int* x, int* out, int depth, int rows, int cols, int target) {
    int col = int(blockIdx.x * blockDim.x + threadIdx.x);
    int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    int layer = int(blockIdx.z * blockDim.z + threadIdx.z);
    if (layer < depth && row < rows && col < cols) {
        int index = (layer * rows + row) * cols + col;
        if (x[index] == target) {
            atomicAdd(out, 1);
        }
    }
}
""",
}


def main() -> int:
    failed = False
    for task_id, source in SAMPLES.items():
        result = execute_cuda_code(task_id, source)
        print(f"{task_id}: {result.get('passed', 0)}/{result.get('total', 0)}")
        if not result.get("success"):
            failed = True
            print(result)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
