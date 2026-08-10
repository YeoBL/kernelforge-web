from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.engine import _SPECS_BY_ID, _base_cases
from gpu_judge.runtimes.cuda_emulator import build_translation_unit
from gpu_judge.runtimes.cute_compat import _compile as compile_cute_compat
from gpu_judge.runtimes.mojo_compat import _compile as compile_mojo_compat
from gpu_judge.runtimes.registry import RUNTIME_IDS, starter_for
from gpu_judge.runtimes.triton_compat import compile_triton_source


class GeneratedStarterTests(unittest.TestCase):
    def test_every_generated_starter_is_accepted_by_its_checker(self):
        cuda_translation_units: dict[str, str] = {}

        for task in list_gpu_tasks():
            task_id = task["id"]
            details = get_gpu_task(task_id)
            self.assertIsNotNone(details)
            assert details is not None

            legacy_starter = details["initial_code"]
            compile(legacy_starter, f"<{task_id}:legacy-reference>", "exec")

            for runtime_id in RUNTIME_IDS:
                with self.subTest(task=task_id, runtime=runtime_id):
                    source = starter_for(
                        task_id,
                        runtime_id,
                        legacy_starter,
                    )
                    if runtime_id == "cuda":
                        spec = _SPECS_BY_ID[task_id]
                        cuda_translation_units[task_id] = build_translation_unit(
                            source,
                            _base_cases(spec)[:1],
                        )
                    elif runtime_id == "triton":
                        compile_triton_source(source)
                    elif runtime_id in {"pytorch", "jax"}:
                        compile(source, f"<{task_id}:{runtime_id}>", "exec")
                    elif runtime_id == "mojo":
                        compile_mojo_compat(source)
                    elif runtime_id == "cute":
                        compile_cute_compat(source)

        self._compile_cuda_translation_units(cuda_translation_units)

    def _compile_cuda_translation_units(self, sources: dict[str, str]) -> None:
        compiler = shutil.which("clang++")
        if compiler is None:
            self.skipTest("clang++ is required for the CUDA starter sweep")

        with tempfile.TemporaryDirectory(prefix="kernelforge_starters_") as directory:
            root = Path(directory)
            paths = []
            for task_id, source in sources.items():
                path = root / f"{task_id}.cpp"
                path.write_text(source, encoding="utf-8")
                paths.append(str(path))

            # Clang's aggregate startup/memory work grows substantially now that
            # the curriculum contains 110 translation units. Compile bounded
            # batches so a healthy sweep does not hit one monolithic timeout and
            # any diagnostic still identifies a small group of task files.
            for start in range(0, len(paths), 20):
                batch = paths[start:start + 20]
                compilation = subprocess.run(
                    [compiler, "-std=c++20", "-O0", "-pthread", "-fsyntax-only", *batch],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(
                    compilation.returncode,
                    0,
                    f"CUDA starter batch {start // 20 + 1} failed:\n{compilation.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
