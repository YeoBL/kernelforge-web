from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime


MANIFEST = (
    Path(__file__).parents[3] / ".run/should-optimize/cute-second-review.json"
)
NBODY_SHA256 = "e61cc26a1b05a374d3df2d7350aee3c8e6c32b91756e1cf26c4bd8ee2c475065"


class CuteShouldOptimizeTests(unittest.TestCase):
    def test_manifest_decisions_are_visible_in_model_sources(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        entries = manifest["entries"]
        self.assertEqual(len(entries), 31)
        counts = {
            decision: sum(item["decision"] == decision for item in entries)
            for decision in ("REWRITE", "KEEP_TUNABLE", "KEEP")
        }
        self.assertEqual(counts, {key: manifest["totals"][key] for key in counts})
        for entry in entries:
            task_id = entry["task"]
            source = model_solution_for(task_id, "cute")
            with self.subTest(task=task_id):
                compile(source, task_id, "exec")
                if entry["decision"] == "REWRITE":
                    self.assertNotIn("KF_TEACHING_REFERENCE", source)
                    self.assertIn("@cute.kernel", source)
                elif entry["decision"] == "KEEP_TUNABLE":
                    for constant in entry["named_constants"]:
                        self.assertRegex(source, rf"(?m)^{constant}\s*=\s*\d+")

    def test_keep_task_is_unchanged(self) -> None:
        source = model_solution_for("nbody_acceleration", "cute")
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), NBODY_SHA256)

    def test_changed_sources_pass_all_shared_cases(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for entry in manifest["entries"]:
            if entry["decision"] == "KEEP":
                continue
            task_id = entry["task"]
            with self.subTest(task=task_id):
                result = execute_runtime(
                    task_id, model_solution_for(task_id, "cute"), "cute"
                )
                self.assertTrue(result["success"], result)


if __name__ == "__main__":
    unittest.main()
