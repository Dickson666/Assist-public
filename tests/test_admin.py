import tempfile
import unittest
from pathlib import Path

from agent.permissions import ToolPermissionPolicy
from agent.tool_call import ToolCall
from agent_tools.builtin import EchoTool
from agent_tools.registry import ToolRegistry
from webapp.backend.app.admin_state import AdminStore


class ToolRegistryDisableTest(unittest.TestCase):
    def test_disable_and_enable_filter_list_and_specs(self):
        registry = ToolRegistry()
        registry.register(EchoTool())

        self.assertIn("echo", [tool.name for tool in registry.list()])

        self.assertTrue(registry.disable("echo"))
        self.assertTrue(registry.is_disabled("echo"))
        self.assertEqual(registry.list(), [])
        self.assertEqual(registry.specs(), [])
        self.assertIn("echo", [tool.name for tool in registry.list_all()])

        with self.assertRaises(KeyError):
            registry.get("echo")

        self.assertTrue(registry.enable("echo"))
        self.assertFalse(registry.is_disabled("echo"))
        self.assertEqual(len(registry.list()), 1)


class RuntimeAutoAllowTest(unittest.TestCase):
    def test_runtime_auto_allow_overrides_require_confirmation(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        policy = ToolPermissionPolicy()

        decision = policy.allow(
            ToolCall(tool_name="echo", arguments={"text": "hi"}),
            registry=registry,
            user_message="",
        )
        self.assertTrue(decision.allowed)

        policy.set_auto_allow("echo", True)
        decision = policy.allow(
            ToolCall(tool_name="echo", arguments={"text": "hi"}),
            registry=registry,
            user_message="",
        )
        self.assertTrue(decision.allowed)


class AdminStoreTest(unittest.TestCase):
    def test_tool_and_skill_overrides_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AdminStore(Path(tmpdir) / "admin_state.json")
            store.set_tool_override("echo", enabled=False, timeout=30)
            store.set_skill_override("coding-tdd", priority=5)

            reloaded = AdminStore(Path(tmpdir) / "admin_state.json")
            self.assertEqual(
                reloaded.tool_overrides("echo"),
                {"enabled": False, "timeout": 30},
            )
            self.assertEqual(reloaded.skill_overrides("coding-tdd"), {"priority": 5})

    def test_upsert_user_keeps_existing_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AdminStore(Path(tmpdir) / "admin_state.json")
            store.upsert_user("alice", name="Alice", role="admin", token_quota=1000)
            store.upsert_user("alice", role="viewer")

            user = store.upsert_user("alice")
            self.assertEqual(user["name"], "Alice")
            self.assertEqual(user["role"], "viewer")
            self.assertEqual(user["token_quota"], 1000)

    def test_budget_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = AdminStore(Path(tmpdir) / "admin_state.json")
            self.assertIsNone(store.get_budget())

            store.set_budget("100")
            reloaded = AdminStore(Path(tmpdir) / "admin_state.json")
            self.assertEqual(reloaded.get_budget(), "100")

            store.set_budget(None)
            reloaded = AdminStore(Path(tmpdir) / "admin_state.json")
            self.assertIsNone(reloaded.get_budget())


if __name__ == "__main__":
    unittest.main()
