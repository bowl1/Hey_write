import asyncio
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
from fastapi import HTTPException
from fastapi.testclient import TestClient

import saved
from main import app
from tenancy import AuthenticatedUser, authenticate, tenant_context, tenant_id

A = "00000000-0000-0000-0000-000000000001"
B = "00000000-0000-0000-0000-000000000002"
SETTINGS = {"SUPABASE_URL": "https://example.supabase.co", "SUPABASE_PUBLISHABLE_KEY": "public-test-key"}


def supabase(status, **user):
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=user)))
    return patch("tenancy.httpx.AsyncClient", return_value=client)


class TenancyTests(unittest.TestCase):
    def test_context_is_required_and_resets(self):
        with self.assertRaises(RuntimeError):
            tenant_id()
        with tenant_context(A):
            with tenant_context(B):
                self.assertEqual(tenant_id(), B)
            self.assertEqual(tenant_id(), A)
        with self.assertRaises(RuntimeError):
            tenant_id()

    def test_only_saved_forms_need_an_account(self):
        with TestClient(app) as client, patch("db.get_connection") as connect:
            for method, path in (("GET", "/fills"), ("POST", "/fills"), ("GET", f"/fills/{A}"), ("PUT", f"/fills/{A}"),
                                 ("DELETE", f"/fills/{A}"), ("GET", f"/fills/{A}/template"), ("GET", "/docs")):
                self.assertEqual(client.request(method, path).status_code, 401, path)
            self.assertEqual(client.get("/fills", headers={"Authorization": "Bearer "}).status_code, 401)
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            self.assertEqual(client.get("/fill/samples").status_code, 200)
            connect.assert_not_called()

    def test_supabase_decides_who_the_user_is(self):
        with patch.dict(os.environ, SETTINGS):
            with supabase(200, id=A, email="a@example.com", email_confirmed_at="2026-01-01"):
                self.assertEqual(str(asyncio.run(authenticate("Bearer token")).id), A)
            for status, user, expected in ((401, {}, 401), (400, {}, 401), (500, {}, 503),
                                           (200, {"id": A, "email": "a@example.com"}, 403)):
                with supabase(status, **user), self.assertRaises(HTTPException) as caught:
                    asyncio.run(authenticate("Bearer token"))
                self.assertEqual(caught.exception.status_code, expected)

    def test_simultaneous_requests_keep_their_own_user(self):
        async def verify(header):
            return AuthenticatedUser(id=A if header == "Bearer a" else B)

        class Rows:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def execute(self, _sql, params):
                self.params = params
                return self

            def fetchall(self):
                return [{"id": self.params[0]}]
        with patch("main.authenticate", side_effect=verify), patch("main.ensure_workspace"), \
                patch.object(saved.db, "get_connection", side_effect=Rows), TestClient(app) as client, \
                ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda t: client.get("/fills", headers={"Authorization": f"Bearer {t}"}).json(), "abab"))
        self.assertEqual(replies, [[{"id": A}], [{"id": B}]] * 2)


if __name__ == "__main__":
    unittest.main()
