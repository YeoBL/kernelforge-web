#!/usr/bin/env python3
"""Run the exact stabilized 126-pair local compatibility preflight."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.must_rewrite_audit import load_manifest, run_local_compatibility_gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    result = run_local_compatibility_gate(load_manifest(args.manifest))
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(payload)
        print(f"Wrote local compatibility report to {args.report}")
    else:
        print(payload, end="")
    print(
        f"Local compatibility gate: {result['passed']}/{result['expected']} passed; "
        "native Modal verification is still required."
    )
    return 0 if result["failed"] == 0 and result["passed"] == result["expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
