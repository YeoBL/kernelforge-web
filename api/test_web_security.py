from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from api import web_submission_store as store
from api.main import AdminUserUpdate, _without_costs, administrator_update_user, app
from api.web_auth import LOCAL_USER, UserContext, require_admin, require_superadmin, require_user


class _Request:
    headers: dict[str, str] = {}


class WebSecurityTests(unittest.TestCase):
    def test_local_mode_uses_owner_without_external_auth(self):
        self.assertEqual(require_user(_Request()), LOCAL_USER)
        self.assertEqual(require_admin(_Request()), LOCAL_USER)
        self.assertEqual(require_superadmin(_Request()), LOCAL_USER)
        self.assertTrue(LOCAL_USER.is_superadmin)

    def test_normal_admin_cannot_smuggle_role_changes(self):
        normal_admin = UserContext(
            id="admin-id", email="admin@example.com", username="admin",
            is_admin=True, is_superadmin=False,
        )
        with self.assertRaises(HTTPException) as raised:
            administrator_update_user("target-id", AdminUserUpdate(is_admin=True), user=normal_admin)
        self.assertEqual(raised.exception.status_code, 403)

    def test_admin_update_rejects_unknown_privilege_fields(self):
        with self.assertRaises(ValidationError):
            AdminUserUpdate.model_validate({"is_superadmin": True})

    @patch("api.main.WEB_MODE", True)
    @patch("api.main.update_user_admin")
    def test_superadmin_can_update_own_monthly_limit(self, update_user: Mock):
        owner = UserContext(
            id="owner-id", email="owner@example.com", username="owner",
            is_admin=True, is_superadmin=True,
        )
        update_user.return_value = {
            "id": "owner-id", "username": "owner",
            "monthly_submission_limit": 250,
        }

        result = administrator_update_user(
            "owner-id",
            AdminUserUpdate(monthly_submission_limit=250),
            user=owner,
        )

        self.assertEqual(result["monthly_submission_limit"], 250)
        update_user.assert_called_once_with(
            actor_id="owner-id",
            user_id="owner-id",
            monthly_submission_limit=250,
            is_admin=None,
            suspended=None,
        )

    def test_audit_endpoint_requires_superadmin_dependency(self):
        route = next(route for route in app.routes if getattr(route, "path", None) == "/api/admin/audit-log")
        dependencies = [dependency.call for dependency in route.dependant.dependencies]
        self.assertIn(require_superadmin, dependencies)

    def test_cost_fields_are_removed_for_regular_users(self):
        original = {"id": "abc", "cost_estimate": {"estimated_cost_usd": 1.0}}
        self.assertEqual(_without_costs(original), {"id": "abc"})
        self.assertIn("cost_estimate", original)

    @patch.object(store, "_request")
    def test_quota_reservation_returns_atomic_state(self, request: Mock):
        request.return_value.json.return_value = [{"used": 7, "submission_limit": 100, "remaining": 93}]
        self.assertEqual(store.reserve_quota("user-id"), {"used": 7, "submission_limit": 100, "remaining": 93})

    @patch.object(store, "_request")
    def test_quota_limit_maps_to_specific_exception(self, request: Mock):
        request.side_effect = store.WebStoreError("monthly_submission_limit_reached")
        with self.assertRaises(store.QuotaExceeded):
            store.reserve_quota("user-id")

    @patch.object(store, "_request")
    def test_prepare_submission_returns_atomic_idempotency_state(self, request: Mock):
        request.return_value.json.return_value = [{
            "submission_id": "abc123", "created": False,
            "used": 4, "submission_limit": 100, "remaining": 96,
        }]
        result = store.prepare_submission(
            user_id="user-id", idempotency_key="request-1", task_id="vector_add",
            task_title="Vector Addition", difficulty="Easy", source_code="code",
            sanitizer_mode="basic", runtime_id="cuda",
        )
        self.assertEqual(result["submission_id"], "abc123")
        self.assertFalse(result["created"])
        self.assertEqual(result["quota"]["remaining"], 96)

    @patch.object(store, "_request")
    def test_concurrency_limit_maps_to_safe_user_error(self, request: Mock):
        request.side_effect = store.WebStoreError("concurrent_submission_limit_reached")
        with self.assertRaises(store.SubmissionRejected):
            store.prepare_submission(
                user_id="user-id", idempotency_key="request-2", task_id="vector_add",
                task_title="Vector Addition", difficulty="Easy", source_code="code",
                sanitizer_mode="basic", runtime_id="cuda",
            )

    @patch.object(store, "_request")
    def test_progress_upsert_is_scoped_to_authenticated_user(self, request: Mock):
        request.return_value.json.return_value = [{"user_id": "user-id", "track": "gpu", "task_id": "vector_add"}]
        result = store.save_progress(
            user_id="user-id", track="gpu", task_id="vector_add",
            progress_status="in_progress", draft_code="source", runtime_id="cuda",
        )
        self.assertEqual(result["user_id"], "user-id")
        self.assertEqual(request.call_args.kwargs["json_body"]["user_id"], "user-id")

    @patch.object(store, "_request")
    def test_submission_history_can_filter_pytorch_track(self, request: Mock):
        request.return_value.json.return_value = []
        request.return_value.headers = {"content-range": "0-0/0"}
        store.list_submission_page(user_id="user-id", track="pytorch")
        params = request.call_args.kwargs["params"]
        self.assertIn(("runtime_id", "eq.torch"), params)

    @patch.object(store, "_request")
    def test_submission_history_can_filter_language(self, request: Mock):
        request.return_value.json.return_value = []
        request.return_value.headers = {"content-range": "0-0/0"}
        store.list_submission_page(user_id="user-id", track="gpu", runtime_id="triton")
        params = request.call_args.kwargs["params"]
        self.assertIn(("runtime_id", "eq.triton"), params)
        self.assertNotIn(("runtime_id", "neq.torch"), params)

    @patch.object(store, "_request")
    def test_admin_submission_history_adds_owner_usernames(self, request: Mock):
        request.return_value.json.return_value = [{"id": "user-id", "username": "example_user"}]
        submissions = store.add_submission_usernames([{"id": "sub-id", "user_id": "user-id"}])
        self.assertEqual(submissions[0]["owner_username"], "example_user")

    @patch.object(store, "_request")
    def test_admin_updates_use_role_enforcing_rpc(self, request: Mock):
        request.return_value.json.return_value = [{"id": "target-id", "username": "example_admin", "is_admin": True}]
        result = store.update_user_admin(
            actor_id="actor-id", user_id="target-id",
            monthly_submission_limit=None, is_admin=True, suspended=None,
        )
        self.assertTrue(result["is_admin"])
        self.assertEqual(request.call_args.args[:2], ("POST", "rpc/admin_update_user"))
        self.assertEqual(request.call_args.kwargs["json_body"]["p_actor_id"], "actor-id")

    @patch.object(store, "_request")
    def test_role_rpc_rejection_maps_to_authorization_error(self, request: Mock):
        request.side_effect = store.WebStoreError("superadmin_required_for_role_change")
        with self.assertRaises(store.AdminAuthorizationError):
            store.update_user_admin(
                actor_id="admin-id", user_id="target-id",
                monthly_submission_limit=None, is_admin=True, suspended=None,
            )


if __name__ == "__main__":
    unittest.main()
