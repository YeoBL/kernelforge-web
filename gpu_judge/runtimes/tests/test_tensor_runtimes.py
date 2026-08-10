from __future__ import annotations

import unittest

from gpu_judge.runtimes.tensor_examples import (
    JAX_MATRIX_MULTIPLY,
    JAX_VECTOR_ADD,
    PYTORCH_ROW_SOFTMAX,
    PYTORCH_VECTOR_ADD,
)
from gpu_judge.runtimes.tensor_jax import execute_jax_compat_code
from gpu_judge.runtimes.tensor_pytorch import execute_pytorch_code


def _case(name, buffers, params, expected):
    return {"name": name, "buffers": buffers, "params": params, "expected": expected}


VECTOR_CASES = [
    _case(
        "mixed values",
        {"a": [1.0, -2.0, 3.5], "b": [4.0, 5.0, -0.5], "out": [0.0] * 3},
        {"n": 3},
        {"out": [5.0, 3.0, 3.0]},
    )
]

SOFTMAX_CASES = [
    _case(
        "two stable rows",
        {"x": [1.0, 2.0, 1000.0, 1000.0], "out": [0.0] * 4},
        {"rows": 2, "cols": 2},
        {"out": [0.2689414214, 0.7310585786, 0.5, 0.5]},
    )
]

MATMUL_CASES = [
    _case(
        "rectangular matrices",
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0], "out": [0.0] * 6},
        {"m": 2, "k": 2, "n": 3},
        {"out": [21.0, 24.0, 27.0, 47.0, 54.0, 61.0]},
    )
]


class TensorRuntimeTests(unittest.TestCase):
    def test_pytorch_vector_add(self):
        result = execute_pytorch_code(PYTORCH_VECTOR_ADD, VECTOR_CASES, device="cpu")
        self.assertTrue(result["success"], result)
        self.assertEqual(result["runtime"]["implementation"].split()[0], "PyTorch")

    def test_pytorch_stable_softmax(self):
        result = execute_pytorch_code(PYTORCH_ROW_SOFTMAX, SOFTMAX_CASES, device="cpu")
        self.assertTrue(result["success"], result)

    def test_jax_style_vector_add(self):
        result = execute_jax_compat_code(JAX_VECTOR_ADD, VECTOR_CASES)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["runtime"]["id"], "jax_compat")

    def test_jax_style_matrix_multiply(self):
        result = execute_jax_compat_code(JAX_MATRIX_MULTIPLY, MATMUL_CASES)
        self.assertTrue(result["success"], result)

    def test_rejects_unavailable_import(self):
        result = execute_jax_compat_code("import os\n\ndef solve(buffers, params):\n    return buffers['x']", SOFTMAX_CASES)
        self.assertFalse(result["success"])
        self.assertIn("not available", result["traceback"])


if __name__ == "__main__":
    unittest.main()
