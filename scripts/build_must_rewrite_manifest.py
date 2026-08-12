#!/usr/bin/env python3
"""Build or verify the exact 126-pair MUST-rewrite source manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.must_rewrite_audit import (
    assert_manifest_matches_current,
    current_manifest,
    load_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new manifest to this path.")
    parser.add_argument("--verify", type=Path, help="Verify a stabilized manifest against current sources.")
    args = parser.parse_args(argv)
    if bool(args.output) == bool(args.verify):
        parser.error("choose exactly one of --output or --verify")
    if args.verify:
        manifest = load_manifest(args.verify)
        assert_manifest_matches_current(manifest)
        print(f"Verified all {manifest['expected_pairs']} stabilized MUST-rewrite variants.")
        return 0
    manifest = current_manifest()
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {manifest['expected_pairs']}-pair manifest to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
