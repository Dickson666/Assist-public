"""harness M1 接缝适配测试（真实 llm / 注册表 / 权限 → LoopEngine 协议）。

覆盖：
- specs_to_native_tools 包装（深拷贝、不注入旧 next_step 字段、跳过空名）；
- LLMChatBackend：有 schema 走 chat_with_tools，无则 chat_with_metadata；
- RegistryToolExecutor：ToolResult 成功/失败/异常兜底；
- RegistrySpecProvider 按名取 spec；
- PolicyPermissionGate：ToolPermissionPolicy 三态映射（放行/拒绝/需确认）。
"""

import unittest
from types import SimpleNamespace

from agent.permissions import ToolPermissionPolicy
from agent.tool_call import ToolCall
from agent_tools import build_default_registry
from config import ToolPolicyConfig
from harness import (
    LLMChatBackend,
    PolicyPermissionGate,
    RegistrySpecProvider,
    RegistryToolExecutor,
    specs_to_native_tools,
)
from harness.broker import ToolOutcome
from llm import BaseLLM, LLMResponse


class RecordingLLM(BaseLLM):
    def __init__(self) -> None:
        self.chat_calls = 0
        self.tool_calls_seen: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.chat_calls += 1
        return '{"type":"final_response","content":"完成"}'

    def chat_with_tools(self, messages, tools):
        self.tool_calls_seen.append(list(tools))
        return LLMResponse(content=self.chat(messages))

    def chat_with_metadata(self, messages):
        return LLMResponse(content=self.chat(messages))


class SpecsToNativeToolsTest(unittest.TestCase):
    def test_wraps_specs_without_mutating_or_injecting_next_step(self):
        specs = [
            {
                "name": "file_read",
                "description": "读取文件",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ]
        tools = specs_to_native_tools(specs)

        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "file_read")
        self.assertEqual(
            tools[0]["function"]["parameters"]["required"],
            ["path"],
        )
        # 旧循环强制注入的 next_step 已不再出现。
        self.assertNotIn(
            "next_step",
            tools[0]["function"]["parameters"]["properties"],
        )
        # 原 spec 未被就地修改。
        self.assertEqual(specs[0]["parameters"]["required"], ["path"])

    def test_skips_empty_names_and_returns_empty_for_none(self):
        tools = specs_to_native_tools(
            [{"name": "", "description": "x"}, {"name": "echo"}]
        )
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["function"]["name"], "echo")
        self.assertEqual(specs_to_native_tools(None), [])


class LLMChatBackendTest(unittest.TestCase):
    def test_routes_to_chat_with_tools_when_specs_given(self):
        llm = RecordingLLM()
        backend = LLMChatBackend(llm)

        backend.respond(
            [{"role": "user", "content": "hi"}],
            tool_specs=[{"name": "echo", "description": "d"}],
        )

        self.assertEqual(len(llm.tool_calls_seen), 1)
        self.assertEqual(llm.tool_calls_seen[0][0]["function"]["name"], "echo")
        self.assertEqual(llm.chat_calls, 1)

    def test_routes_to_plain_chat_without_specs(self):
        llm = RecordingLLM()
        backend = LLMChatBackend(llm)

        backend.respond([{"role": "user", "content": "hi"}])

        self.assertEqual(llm.tool_calls_seen, [])
        self.assertEqual(llm.chat_calls, 1)


class RegistryToolExecutorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_invokes_registry_and_maps_success(self):
        executor = RegistryToolExecutor(self.registry)
        outcome = executor.invoke("echo", {"text": "hi"})

        self.assertTrue(outcome.success)
        self.assertIn("hi", outcome.content)

    def test_maps_failure_and_exception_to_failed_outcome(self):
        registry = SimpleNamespace()
        registry.invoke = lambda name, arguments=None: SimpleNamespace(  # type: ignore[method-assign]
            success=False,
            content="",
            error="exit_code: 2",
            data=None,
        )
        executor = RegistryToolExecutor(registry)  # type: ignore[arg-type]
        outcome = executor.invoke("command", {})

        self.assertFalse(outcome.success)
        self.assertEqual(outcome.error, "exit_code: 2")

        def boom(name, arguments=None):
            raise RuntimeError("工具崩溃")

        registry.invoke = boom  # type: ignore[method-assign]
        executor = RegistryToolExecutor(registry)  # type: ignore[arg-type]
        outcome = executor.invoke("any", {})
        self.assertFalse(outcome.success)
        self.assertIn("RuntimeError", outcome.error)


class RegistrySpecProviderTest(unittest.TestCase):
    def test_returns_specs_by_name(self):
        registry = build_default_registry()
        provider = RegistrySpecProvider(registry, ["echo"])

        names = [spec["name"] for spec in provider.tool_specs()]
        self.assertEqual(names, ["echo"])

        provider.set_tool_names([])
        self.assertEqual(provider.tool_specs(), [])


class PolicyPermissionGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def decide(self, config: ToolPolicyConfig, name: str):
        gate = PolicyPermissionGate(
            ToolPermissionPolicy(config=config),
            self.registry,
            user_message="任务",
        )
        return gate.decide(ToolCall(tool_name=name, arguments={}))

    def test_allow_read_only_by_default(self):
        decision = self.decide(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only"],
                auto_allow_tools=[],
                auto_deny_tools=[],
                require_confirmation_tools=[],
            ),
            "echo",
        )
        self.assertTrue(decision.allowed)
        self.assertFalse(decision.requires_confirmation)

    def test_require_confirmation_tool(self):
        decision = self.decide(
            ToolPolicyConfig(
                auto_allow_permissions=[],
                auto_allow_tools=[],
                auto_deny_tools=[],
                require_confirmation_tools=["echo"],
            ),
            "echo",
        )
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)
        self.assertIn("确认", decision.reason)

    def test_auto_deny_tool(self):
        decision = self.decide(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only"],
                auto_allow_tools=[],
                auto_deny_tools=["echo"],
                require_confirmation_tools=[],
            ),
            "echo",
        )
        self.assertFalse(decision.allowed)
        self.assertFalse(decision.requires_confirmation)


if __name__ == "__main__":
    unittest.main()
