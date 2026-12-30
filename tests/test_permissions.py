import unittest

from agent import ToolCall, ToolPermissionPolicy
from agent_tools import build_default_registry
from config import ToolPolicyConfig


class ToolPermissionPolicyTest(unittest.TestCase):
    def test_auto_allow_by_permission(self):
        policy = ToolPermissionPolicy(
            ToolPolicyConfig(["read_only"], [], [], [])
        )
        decision = policy.allow(
            ToolCall("echo", {"text": "hi"}),
            registry=build_default_registry(),
            user_message="hi",
        )

        self.assertTrue(decision.allowed)

    def test_auto_deny_wins(self):
        policy = ToolPermissionPolicy(
            ToolPolicyConfig(["read_only"], [], ["echo"], [])
        )
        decision = policy.allow(
            ToolCall("echo", {"text": "hi"}),
            registry=build_default_registry(),
            user_message="hi",
        )

        self.assertFalse(decision.allowed)
        self.assertFalse(decision.requires_confirmation)

    def test_require_confirmation(self):
        policy = ToolPermissionPolicy(
            ToolPolicyConfig(["read_only"], [], [], ["echo"])
        )
        decision = policy.allow(
            ToolCall("echo", {"text": "hi"}),
            registry=build_default_registry(),
            user_message="hi",
        )

        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

    def test_default_deny(self):
        policy = ToolPermissionPolicy(ToolPolicyConfig([], [], [], []))
        decision = policy.allow(
            ToolCall("echo", {"text": "hi"}),
            registry=build_default_registry(),
            user_message="hi",
        )

        self.assertFalse(decision.allowed)


if __name__ == "__main__":
    unittest.main()
