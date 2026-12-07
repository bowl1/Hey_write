import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app
from tenancy import guest_context
from agent.nodes import load_session_node, persist_state_node
from template_store import get_template, search_templates_with_metadata


class GuestGenerationTests(unittest.TestCase):
    def test_guest_route_skips_auth_and_workspace(self):
        with TestClient(app) as client, patch("main.authenticate") as auth, patch("main.ensure_workspace") as workspace, patch("main.run_agent", return_value={"reply": "hello", "state": {"session_id": "guest"}, "trace": []}) as run:
            response = client.post("/agent/run", json={"action": "wild", "intent": "hello"})
        self.assertEqual(response.status_code, 200)
        run.assert_called_once()
        auth.assert_not_called()
        workspace.assert_not_called()

    def test_guest_state_never_reads_or_writes_database(self):
        with guest_context(), patch("agent.nodes.load_session") as load, patch("agent.nodes.load_memories") as memory, patch("agent.store.get_connection") as db, patch("agent.nodes.remember_accepted_request") as remember:
            state = {"session_id": "some-account-session", "reply": "New draft", "previous_draft": "Old draft", "evaluation": {"passed": True}}
            load_session_node(state)
            saved = persist_state_node(state)
            self.assertEqual(saved["current_draft"], "New draft")
            state["evaluation"] = {"passed": False}
            self.assertEqual(persist_state_node(state)["current_draft"], "Old draft")
            for mock in (load, memory, db, remember):
                mock.assert_not_called()

    def test_guest_retrieves_only_public_templates_without_database(self):
        with guest_context(), patch("template_store.get_connection") as db, patch("template_store.embed_text", return_value=[1.0, 0.0]), patch("template_store.public_embedding", return_value=(1.0, 0.0)):
            self.assertIsNone(get_template("private-template"))
            matches = search_templates_with_metadata("meeting invitation")
            self.assertTrue(matches)
            self.assertTrue(all(item["template"]["id"].startswith("default:") for item in matches))
            db.assert_not_called()

    def test_guest_full_run_uses_context_and_never_opens_database(self):
        from agent.graph import run_agent
        from agent.schemas import AgentRunRequest
        with guest_context(), patch("agent.nodes.get_llm_chain") as chain, patch("agent.store.get_connection") as db, patch("agent.nodes.evaluate_agent_output", return_value={"passed": True, "issues": [], "checks": {}, "reason": "ok"}), patch("agent.graph.agent_run_config", return_value={}):
            chain.return_value.run.return_value = "Welcome aboard!"
            response = run_agent(AgentRunRequest(action="wild", intent="write a welcome"))
            self.assertTrue(response.state.draft_accepted)
            self.assertEqual(response.state.current_draft, "Welcome aboard!")
            db.assert_not_called()
