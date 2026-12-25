"""Saved forms against a real PostgreSQL. Run only on a disposable database; everything is rolled back."""

import json
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psycopg
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

import saved
from main import app
from tenancy import AuthenticatedUser, configure_tenant_connection, tenant_context, validate_runtime_role
from tests.migrations import RUNTIME_ROLE, apply_migrations

TEMPLATE = Path(saved.__file__).parent / "samples/rental-contract/rental-checklist.docx"


@unittest.skipUnless(os.getenv("RLS_TEST_DATABASE_URL"), "Set RLS_TEST_DATABASE_URL to a disposable PostgreSQL database with pgvector")
class SavedFormTests(unittest.TestCase):
    def setUp(self):
        self.conn = psycopg.connect(os.environ["RLS_TEST_DATABASE_URL"], row_factory=dict_row)
        self.addCleanup(self.conn.close)
        self.addCleanup(self.conn.rollback)
        apply_migrations(self.conn)
        apply_migrations(self.conn)  # applying them twice must be harmless
        self.users = {name: str(uuid4()) for name in "ab"}

    @contextmanager
    def borrowed(self):
        self.conn.execute(f"SET LOCAL ROLE {RUNTIME_ROLE}")
        validate_runtime_role(self.conn)
        configure_tenant_connection(self.conn)
        with self.conn.transaction():
            yield self.conn

    def client(self):
        async def verify(header):
            return AuthenticatedUser(id=self.users[header[-1]])
        for item in (patch("main.authenticate", side_effect=verify), patch("db.get_connection", side_effect=self.borrowed)):
            item.start()
            self.addCleanup(item.stop)
        return TestClient(app)

    def test_a_form_is_saved_changed_opened_and_deleted_by_its_owner_only(self):
        a, b = {"Authorization": "Bearer a"}, {"Authorization": "Bearer b"}
        with self.client() as client:
            sent = client.post("/fills", headers=a, data={"result": json.dumps({"edits": {"S1": "æøå"}})},
                               files={"template": ("Min skabelon.docx", TEMPLATE.read_bytes())})
            self.assertEqual(sent.status_code, 201, sent.text)
            url = f"/fills/{sent.json()['id']}"
            self.assertEqual([item["name"] for item in client.get("/fills", headers=a).json()], ["Min skabelon.docx"])
            self.assertEqual(client.put(url, headers=a, data={"result": '{"edits": {"S1": "ny"}}'}).status_code, 204)
            self.assertEqual(client.get(url, headers=a).json()["result"], {"edits": {"S1": "ny"}})
            self.assertEqual(client.get(url + "/template", headers=a).content, TEMPLATE.read_bytes())
            self.assertEqual(client.get("/fills", headers=b).json(), [])
            for method, path in (("GET", url), ("GET", url + "/template"), ("DELETE", url)):
                self.assertEqual(client.request(method, path, headers=b).status_code, 404)
            self.assertEqual(client.put(url, headers=b, data={"result": "{}"}).status_code, 404)
            self.assertEqual(client.delete(url, headers=a).status_code, 204)
            self.assertEqual(client.get(url, headers=a).status_code, 404)

    def test_bad_forms_and_too_many_forms_are_refused(self):
        a = {"Authorization": "Bearer a"}
        with self.client() as client, patch("saved.MAX_SAVED", 1):
            good = {"sample_id": "trip-spending", "result": "{}"}
            for data, status in (({"result": "{}"}, 400), (good | {"result": "[]"}, 400), (good | {"result": "x"}, 400),
                                 (good, 201), (good, 409)):
                self.assertEqual(client.post("/fills", headers=a, data=data).status_code, status, data)
            with patch("saved.MAX_RESULT_BYTES", 1):
                self.assertEqual(client.post("/fills", headers=a, data=good).status_code, 413)

    def test_the_database_itself_keeps_users_apart(self):
        insert = "INSERT INTO saved_fills (name, template, result) VALUES ('t.docx', 'x', '{}')"
        for user in self.users.values():
            with tenant_context(user), self.borrowed() as conn:
                conn.execute(insert)
        with tenant_context(self.users["a"]), self.borrowed() as conn:
            self.assertEqual([str(r["tenant_id"]) for r in conn.execute("SELECT tenant_id FROM saved_fills")], [self.users["a"]])
            for statement in ("UPDATE saved_fills SET name = 'x' WHERE tenant_id = %s", "DELETE FROM saved_fills WHERE tenant_id = %s"):
                self.assertEqual(conn.execute(statement, (self.users["b"],)).rowcount, 0)
            for forbidden in ("ALTER TABLE saved_fills DISABLE ROW LEVEL SECURITY", "TRUNCATE saved_fills"):
                with self.assertRaises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                    conn.execute(forbidden)
            with self.assertRaises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                conn.execute("UPDATE saved_fills SET tenant_id = %s", (self.users["b"],))
            conn.execute("SELECT set_config('app.tenant_id', '', true)")  # no user: nothing is visible
            self.assertEqual(conn.execute("SELECT * FROM saved_fills").fetchall(), [])

    def test_an_administrator_connection_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "BYPASSRLS"):
            validate_runtime_role(self.conn)


if __name__ == "__main__":
    unittest.main()
