import os
import tempfile
import unittest
from pathlib import Path

from agent import AgentTraceLogger, NoopProgressSink, ToolPermissionPolicy
from agent_tools import build_default_registry
from config import create_llm, load_config, load_env
from config import ToolPolicyConfig
from harness.events import HarnessEventRouter
from harness.loop import LoopConfig
from harness.runner import HarnessRunner
from prompt import (
    load_system_prompt,
    load_tool_use_prompt,
)


RUN_LLM_TESTS = os.getenv("RUN_LLM_TESTS") == "1"


@unittest.skipUnless(
    RUN_LLM_TESTS,
    "真实 LLM smoke tests 默认跳过；设置 RUN_LLM_TESTS=1 后运行。",
)
class LLMSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_env()
        cls.app_config = load_config()
        cls._skip_without_api_key(cls.app_config.llm_provider)
        cls._skip_without_api_key(cls.app_config.utility_llm_provider)
        cls.primary_llm = create_llm(cls.app_config, role="primary")
        cls.utility_llm = create_llm(cls.app_config, role="utility")
        cls.system_prompt = load_system_prompt()
        cls.tool_use_prompt = load_tool_use_prompt()

    @classmethod
    def _skip_without_api_key(cls, provider: str) -> None:
        provider = provider.lower()
        key_by_provider = {
            "deepseek": "DEEPSEEK_API_KEY",
            "chatgpt": "OPENAI_API_KEY",
            "nvidia": "NVIDIA_API_KEY",
        }
        env_name = key_by_provider.get(provider)
        if env_name and not os.getenv(env_name):
            raise unittest.SkipTest(f"缺少 {env_name}，跳过真实 LLM smoke tests。")

    def test_direct_response(self):
        result = self._runner(
            permission_policy=ToolPermissionPolicy(
                ToolPolicyConfig(["read_only"], [], [], [])
            )
        ).run(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": "用一句话回答：1+1 等于几？"},
            ],
            "用一句话回答：1+1 等于几？",
        )

        self.assertTrue(result.final_response.strip())
        self.assertEqual(result.stop_reason, "final_response")
        self.assertEqual(result.tool_calls, [])

    def test_file_read_tool_flow(self):
        user_message = "请使用文件读取能力读取 docs/config-reference.md 的前 5 行，并简短总结。"
        result = self._runner(
            permission_policy=ToolPermissionPolicy(
                ToolPolicyConfig(["read_only"], [], [], [])
            )
        ).run(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            user_message,
        )

        self.assertTrue(result.final_response.strip())
        self.assertIn("file_read", result.selected_tools)

    def test_echo_tool_call_json_stability(self):
        user_message = "这是工具协议测试：请调用 echo 工具返回 hello-smoke。"
        result = self._runner(
            permission_policy=ToolPermissionPolicy(
                ToolPolicyConfig(["read_only"], [], [], [])
            )
        ).run(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            user_message,
        )

        self.assertTrue(result.final_response.strip())
        self.assertTrue(
            any(call["tool_name"] == "echo" for call in result.tool_calls),
            result.tool_calls,
        )

    def test_file_write_confirmation_can_resume_to_final_response(self):
        user_message = (
            "这是权限确认测试：请调用 file_write 工具创建 llm_smoke_test.txt，"
            "内容为 smoke test。"
        )
        with tempfile.TemporaryDirectory() as workspace_dir:
            runner = self._runner(
                permission_policy=ToolPermissionPolicy(
                    ToolPolicyConfig(
                        ["read_only"],
                        [],
                        [],
                        ["file_write"],
                    )
                ),
                workspace_root=workspace_dir,
                allowed_read_roots=["."],
                allowed_write_roots=["."],
            )
            result = runner.run(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
                user_message,
            )

            self.assertEqual(result.stop_reason, "pending_confirmation")
            # AgentRunResult.pending_action_id 在 harness 路径恒为 None（挂起 id
            # 由 LoopState 现场产生，见 harness/runner.py 该字段注释）；挂起的
            # 真实等价物是 runner 上记录的待审批请求。
            self.assertIsNotNone(runner.pending_request)
            output_path = Path(workspace_dir) / "llm_smoke_test.txt"
            self.assertFalse(output_path.exists())

            confirmed = runner.resume_after_approval()

            self.assertTrue(output_path.exists())
            self.assertIn("smoke test", output_path.read_text(encoding="utf-8"))
            self.assertTrue(confirmed.final_response.strip())
            self.assertIn(
                confirmed.tool_calls[-1]["status"],
                {"approved_executed", "executed"},
            )

    def test_native_tool_calling(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "查询指定城市的天气",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        response = self.primary_llm.chat_with_tools(
            [{"role": "user", "content": "请调用 get_weather 查询北京天气。"}],
            tools,
        )

        self.assertIsNotNone(response.tool_calls)
        self.assertEqual(response.tool_calls[0]["name"], "get_weather")
        self.assertIn("city", response.tool_calls[0]["arguments"])

    def _runner(
        self,
        *,
        permission_policy: ToolPermissionPolicy,
        workspace_root: str | Path = ".",
        allowed_read_roots: list[str] | None = None,
        allowed_write_roots: list[str] | None = None,
    ) -> HarnessRunner:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        temp_path = Path(temp_dir.name)
        registry = build_default_registry(
            workspace_root=workspace_root,
            allowed_read_roots=allowed_read_roots or ["."],
            allowed_write_roots=allowed_write_roots or ["data"],
            protected_paths=[".env", "config.json"],
        )
        allowed_tool_names = [str(tool.name) for tool in registry.list()]
        return HarnessRunner(
            llm_client=self.primary_llm,
            tool_registry=registry,
            permission_policy=permission_policy,
            allowed_tool_names=allowed_tool_names,
            config=LoopConfig(
                max_steps=2,
                max_same_tool_calls=1,
            ),
            event_sink=HarnessEventRouter(progress_sink=NoopProgressSink()),
        )


if __name__ == "__main__":
    unittest.main()
