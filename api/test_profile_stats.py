from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from api import main
from api import web_submission_store as store


class ProfileStatsTests(unittest.TestCase):
    def test_solve_summary_counts_tracks_and_difficulties(self):
        rows = [
            {"track": "pytorch", "task_id": "relu", "solved_at": "2026-08-10T01:00:00Z"},
            {"track": "gpu", "task_id": "vector_add", "solved_at": "2026-08-10T02:00:00Z"},
        ]

        summary = main._solve_summary(rows)

        self.assertEqual(summary["total_solved"], 2)
        self.assertEqual(summary["by_track"], {"pytorch": 1, "gpu": 1})
        self.assertEqual(summary["by_difficulty"]["Easy"], 2)
        self.assertEqual(summary["history"][0]["task_id"], "vector_add")

    def test_ranking_tiebreaks_by_hard_then_medium_then_easy(self):
        profiles = [
            {"id": "a", "username": "alpha", "created_at": None},
            {"id": "b", "username": "bravo", "created_at": None},
            {"id": "c", "username": "charlie", "created_at": None},
        ]
        rows = [{"user_id": user_id} for user_id in ("a", "b", "c")]
        summaries = {
            "a": self._summary(total=4, hard=1, medium=2, easy=1),
            "b": self._summary(total=4, hard=2, medium=0, easy=2),
            "c": self._summary(total=5, hard=0, medium=0, easy=5),
        }

        with patch.object(main, "_solve_summary", side_effect=lambda user_rows: summaries[user_rows[0]["user_id"]]):
            ranking = main._rank_solve_profiles(profiles, rows)

        self.assertEqual([item["username"] for item in ranking], ["charlie", "bravo", "alpha"])
        self.assertEqual([item["rank"] for item in ranking], [1, 2, 3])

    def test_identical_scores_share_a_rank(self):
        profiles = [{"id": "a", "username": "alpha"}, {"id": "b", "username": "bravo"}]
        rows = [{"user_id": "a"}, {"user_id": "b"}]
        summary = self._summary(total=1, hard=0, medium=0, easy=1)
        with patch.object(main, "_solve_summary", return_value=summary):
            ranking = main._rank_solve_profiles(profiles, rows)
        self.assertEqual([item["rank"] for item in ranking], [1, 1])

    @patch.object(store, "_request")
    def test_public_profile_lookup_never_selects_email(self, request: Mock):
        request.return_value.json.return_value = [{"id": "user-id", "username": "example_user", "created_at": None}]
        profile = store.public_profile_by_username("example_user")
        self.assertEqual(profile["username"], "example_user")
        self.assertNotIn("email", request.call_args.kwargs["params"]["select"])

    @patch.object(store, "_request")
    def test_solved_progress_is_scoped_to_profile(self, request: Mock):
        request.return_value.json.return_value = []
        store.solved_progress_rows("user-id")
        params = request.call_args.kwargs["params"]
        self.assertEqual(params["user_id"], "eq.user-id")
        self.assertEqual(params["status"], "eq.solved")

    def test_public_routes_have_no_auth_dependency(self):
        routes = {
            route.path: route
            for route in main.app.routes
            if getattr(route, "path", None) in {"/api/profiles/{username}", "/api/leaderboard"}
        }
        self.assertEqual(set(routes), {"/api/profiles/{username}", "/api/leaderboard"})
        for route in routes.values():
            self.assertEqual(route.dependant.dependencies, [])

    @staticmethod
    def _summary(*, total: int, hard: int, medium: int, easy: int) -> dict:
        return {
            "total_solved": total,
            "by_difficulty": {"Hard": hard, "Medium": medium, "Easy": easy},
            "by_track": {"pytorch": 0, "gpu": total},
            "last_solved_at": None,
            "history": [],
        }


if __name__ == "__main__":
    unittest.main()
