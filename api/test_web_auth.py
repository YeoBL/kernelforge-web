from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from api import web_auth


class _Request:
    headers: dict[str, str] = {}


def _response(payload: dict | list, status_code: int = 200) -> Mock:
    response = Mock()
    response.status_code = status_code
    response.json.return_value = payload
    response.headers = {"content-type": "application/json"}
    response.raise_for_status.return_value = None
    return response


class UsernameAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            web_auth.os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_ANON_KEY": "publishable",
                "SUPABASE_SERVICE_ROLE_KEY": "service",
            },
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()

    def test_normalizes_and_validates_username(self):
        self.assertEqual(web_auth.normalize_username("  Example_User "), "example_user")
        with self.assertRaises(HTTPException):
            web_auth.normalize_username("not valid!")

    @patch.object(web_auth.httpx, "post")
    @patch.object(web_auth.httpx, "get")
    def test_signs_in_with_username_without_exposing_lookup(self, get: Mock, post: Mock):
        get.return_value = _response([{"email": "learner@example.test"}])
        post.return_value = _response({
            "access_token": "access",
            "refresh_token": "refresh",
            "expires_in": 3600,
            "token_type": "bearer",
        })

        result = web_auth.sign_in_with_identifier("Example_User", "correct-password")

        self.assertEqual(result["access_token"], "access")
        self.assertEqual(get.call_args.kwargs["params"]["username"], "eq.example_user")
        self.assertEqual(post.call_args.kwargs["json"]["email"], "learner@example.test")

    @patch.object(web_auth.httpx, "post")
    @patch.object(web_auth.httpx, "get")
    def test_email_login_skips_username_lookup(self, get: Mock, post: Mock):
        post.return_value = _response({
            "access_token": "access",
            "refresh_token": "refresh",
        })

        web_auth.sign_in_with_identifier("Person@Example.com", "correct-password")

        get.assert_not_called()
        self.assertEqual(post.call_args.kwargs["json"]["email"], "person@example.com")

    @patch.object(web_auth.httpx, "get")
    def test_unknown_username_uses_generic_error(self, get: Mock):
        get.return_value = _response([])
        with self.assertRaisesRegex(HTTPException, "Invalid username/email or password"):
            web_auth.sign_in_with_identifier("missing_user", "password")

    @patch.object(web_auth, "_profile_state", return_value=("admin", True, False, False))
    @patch.object(web_auth, "require_user")
    def test_fresh_admin_check_does_not_grant_superadmin(self, require_user: Mock, profile_state: Mock):
        require_user.return_value = web_auth.UserContext(
            id="admin-id", email="admin@example.com", username="admin", is_admin=True,
        )
        with patch.object(web_auth, "WEB_MODE", True):
            admin = web_auth.require_admin(_Request())
            self.assertTrue(admin.is_admin)
            self.assertFalse(admin.is_superadmin)
            with self.assertRaises(HTTPException) as raised:
                web_auth.require_superadmin(_Request())
            self.assertEqual(raised.exception.status_code, 403)

    @patch.object(web_auth, "_profile_state", return_value=("site_owner", True, True, False))
    @patch.object(web_auth, "require_user")
    def test_fresh_superadmin_check_succeeds(self, require_user: Mock, profile_state: Mock):
        require_user.return_value = web_auth.UserContext(
            id="owner-id", email="owner@example.test", username="site_owner", is_admin=True,
        )
        with patch.object(web_auth, "WEB_MODE", True):
            owner = web_auth.require_superadmin(_Request())
        self.assertTrue(owner.is_superadmin)


if __name__ == "__main__":
    unittest.main()
