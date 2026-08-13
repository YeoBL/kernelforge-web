from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from gpu_judge.runtimes import cute_native


class _FakeTensor:
    def __init__(self, values, dtype):
        self.values = list(values)
        self.dtype = dtype

    def mark_layout_dynamic(self):
        return self

    def detach(self):
        return self

    def reshape(self, *_):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


class _Temporary:
    def cleanup(self):
        pass


def _case(name: str, n: int) -> dict:
    return {
        "name": name,
        "buffers": {"x": [1.0] * n, "out": [0.0] * n},
        "params": {"n": n},
        "expected": {"out": [0.0] * n},
    }


class CuteNativeCompileCacheTests(unittest.TestCase):
    def _run(self, source: str, solve, cases):
        compile_mock = mock.Mock(side_effect=lambda *_: (lambda *_: None))
        cute_module = ModuleType("cutlass.cute")
        cute_module.compile = compile_mock
        runtime_module = ModuleType("cutlass.cute.runtime")
        runtime_module.from_dlpack = lambda tensor: tensor
        cutlass_module = ModuleType("cutlass")
        cutlass_module.__path__ = []
        cutlass_module.cute = cute_module
        cute_module.runtime = runtime_module

        fake_torch = SimpleNamespace(
            int64="int64",
            tensor=lambda values, device=None: _FakeTensor(
                values,
                "float32" if values and isinstance(values[0], float) else "int64",
            ),
            empty=lambda count, dtype=None, device=None: _FakeTensor(
                [0] * count, dtype
            ),
            cuda=SimpleNamespace(synchronize=lambda: None),
        )
        modules = {
            "cutlass": cutlass_module,
            "cutlass.cute": cute_module,
            "cutlass.cute.runtime": runtime_module,
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(cute_native, "torch", fake_torch),
            mock.patch.object(cute_native, "_load_solve", return_value=(solve, _Temporary())),
        ):
            result = cute_native.execute_native_cute(source, cases)
        self.assertTrue(result["success"], result)
        return compile_mock

    def test_dynamic_shapes_share_one_compilation(self):
        def solve(x, out, n):
            pass

        source = "def solve(x: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):\n    pass\n"
        compile_mock = self._run(source, solve, [_case("small", 3), _case("large", 17)])
        self.assertEqual(compile_mock.call_count, 1)

    def test_constexpr_values_create_distinct_specializations(self):
        def solve(x, out, n):
            pass

        source = "def solve(x: cute.Tensor, out: cute.Tensor, n: cutlass.Constexpr[int]):\n    pass\n"
        compile_mock = self._run(
            source, solve,
            [_case("n=3 first", 3), _case("n=5", 5), _case("n=3 reused", 3)],
        )
        self.assertEqual(compile_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
