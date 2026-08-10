#!/usr/bin/env python3
"""Replace learner history with fresh Modal runs of previously accepted sources."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.cloud_submissions import enqueue_submission
from api.submission_store import DATABASE_PATH


def accepted_rows(database: Path) -> list[sqlite3.Row]:
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(
            """
            SELECT id, task_id, task_title, difficulty, source_code, sanitizer_mode
            FROM cloud_submissions
            WHERE verdict = 'accepted'
            ORDER BY submitted_at ASC
            """
        ).fetchall()
    finally:
        connection.close()


def clear_history() -> int:
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        count = connection.execute("SELECT COUNT(*) FROM cloud_submissions").fetchone()[0]
        connection.execute("DELETE FROM cloud_submissions")
        connection.commit()
        return int(count)
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-database", type=Path, required=True)
    parser.add_argument("--replace-history", action="store_true")
    arguments = parser.parse_args()
    source_database = arguments.source_database.expanduser().resolve()
    target_database = DATABASE_PATH.expanduser().resolve()
    if not arguments.replace_history:
        parser.error("--replace-history is required for this destructive operation")
    if source_database == target_database:
        parser.error("--source-database must be the preserved backup, not the live database")
    if not source_database.is_file():
        parser.error(f"source database does not exist: {source_database}")

    rows = accepted_rows(source_database)
    if not rows:
        parser.error("the source database contains no accepted submissions")
    removed = clear_history()
    print(f"Cleared {removed} live history records; requeueing {len(rows)} accepted sources.", flush=True)

    failures = 0
    for row in rows:
        try:
            replacement = enqueue_submission(
                task_id=row["task_id"],
                task_title=row["task_title"],
                difficulty=row["difficulty"],
                source_code=row["source_code"],
                sanitizer_mode=row["sanitizer_mode"],
            )
            print(
                f"{row['id']} -> {replacement['id']} "
                f"({row['task_id']}, {replacement['status']})",
                flush=True,
            )
        except Exception as error:  # Keep attempting the remaining preserved sources.
            failures += 1
            print(f"FAILED {row['id']} ({row['task_id']}): {error}", file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
