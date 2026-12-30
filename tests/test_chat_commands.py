import json
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_tools import build_default_registry, register_memory_tools
from agent import (
    AgentTraceLogger,
    NoopProgressSink,
    ToolPermissionPolicy,
)
from chat import (
    CliRuntime,
    _CliModeContext,
    handle_message,
    handle_memory_command,
    handle_mode_command,
    handle_skills_command,
    handle_tool_command,
    handle_tools_command,
    handle_trace_command,
)
from runtime_prompt import build_runtime_tool_use_prompt
from agent_modes import ModeDefinition, ModeRouter, ModeRuntime, build_mode_runtimes
from harness.pending import LoopStateStore
from harness.conversation import ConversationLog
from harness.runner import AgentRunConfig
from harness.session import HarnessSession
from config import AgentModesConfig, ModeConfig, RetryConfig, ToolPolicyConfig
from cost import CostTracker
from memory import ConversationMemory, ImportantMemoryStore
from persona import PersonaProfile
from post_turn import build_turn_hooks
from prompt.assembler import TemplatePromptAssembler
from skills import MultiRootSkillProvider
from tests.helpers import SequenceLLM


def build_mode_router(temp_dir: str):
    """构造一个 default + custom（仅 echo）的两模式路由器供命令测试使用。"""
    registry = build_default_registry(
        workspace_root=temp_dir,
        allowed_read_roots=[temp_dir],
        allowed_write_roots=[temp_dir],
    )
    persona = PersonaProfile(base_persona="P", safety_boundary="S")
    runtimes = build_mode_runtimes(
        registry,
        persona,
        AgentModesConfig(
            default_mode="default",
            modes={"default": ModeConfig(), "custom": ModeConfig(tool_names=["echo"])},
        ),
        base_agent_run_config=AgentRunConfig(),
    )
    return ModeRouter(runtimes, "default")


class ChatCommandTest(unittest.TestCase):
    def capture(self, fn, *args, **kwargs) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            fn(*args, **kwargs)
        return buffer.getvalue()

    def build_registry(self, temp_dir: str):
        registry = build_default_registry(
            workspace_root=temp_dir,
            allowed_read_roots=[temp_dir],
            allowed_write_roots=[temp_dir],
        )
        return registry

    def test_tools_command_lists_and_filters_tools(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = self.build_registry(temp_dir)

            all_tools = self.capture(handle_tools_command, "/tools", registry)
            filtered = self.capture(handle_tools_command, "/tools for echo", registry)

            self.assertIn("已注册工具", all_tools)
            self.assertIn("echo", all_tools)
            self.assertIn("相关工具：echo", filtered)
            self.assertIn("echo", filtered)

    def test_runtime_tool_prompt_includes_python_command_and_test_mode(self):
        prompt = build_runtime_tool_use_prompt(
            "base tool prompt",
            python_command="python3",
            test_mode=True,
        )

        self.assertIn("系统 Python 命令：`python3`", prompt)
        self.assertIn("测试模式", prompt)

    def test_runtime_tool_prompt_declares_shell_environment(self):
        """跨平台"声明式适配"：prompt 带上本机 shell / 命令白名单 / 解释器事实。"""
        prompt = build_runtime_tool_use_prompt(
            "base tool prompt",
            python_command="python3",
            test_mode=False,
        )

        self.assertIn("运行环境", prompt)
        self.assertIn("只读白名单", prompt)
        self.assertIn("cmd.exe" if os.name == "nt" else "本机没有 Windows", prompt)

    def test_runtime_tool_prompt_can_skip_shell_environment(self):
        """无本地执行工具的模式（如 voice）跳过 shell 环境声明，test_mode 提示保留。"""
        prompt = build_runtime_tool_use_prompt(
            "base tool prompt",
            python_command="python3",
            test_mode=True,
            include_shell_env=False,
        )

        self.assertNotIn("运行环境", prompt)
        self.assertNotIn("只读白名单", prompt)
        self.assertIn("测试模式", prompt)

    def test_runtime_tool_prompt_does_not_inject_json_guidance(self):
        prompt = build_runtime_tool_use_prompt(
            "直接使用工具调用能力（function calling）。",
            python_command="python3",
            test_mode=False,
        )

        self.assertIn("直接使用工具调用能力", prompt)
        self.assertNotIn("JSON", prompt)
        self.assertNotIn("reason 字段", prompt)

    def test_test_mode_skips_memory_and_persona_maintenance_llm_calls(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            utility_llm = SequenceLLM([])
            memory = ConversationMemory(max_recent_messages=0)
            important_memory_store = ImportantMemoryStore(
                str(Path(temp_dir) / "important.sqlite")
            )
            trace_logger = AgentTraceLogger(str(Path(temp_dir) / "trace.jsonl"))
            progress_sink = NoopProgressSink()
            persona_profile = PersonaProfile(
                base_persona="base",
                safety_boundary="safe",
            )
            primary_llm = SequenceLLM(
                ['{"type":"final_response","content":"完成"}']
            )
            session = HarnessSession(
                llm_client=primary_llm,
                tool_registry=self.build_registry(temp_dir),
                prompt_assembler=TemplatePromptAssembler(),
                permission_policy=ToolPermissionPolicy(),
                agent_run_config=AgentRunConfig(),
                trace_logger=trace_logger,
                progress_sink=progress_sink,
                loop_state_store=LoopStateStore(
                    str(Path(temp_dir) / "pending_loop.json")
                ),
                hooks=build_turn_hooks(
                    memory=memory,
                    important_memory_store=important_memory_store,
                    utility_llm_client=utility_llm,
                    memory_consolidation_prompt="memory consolidation",
                    trace_logger=trace_logger,
                    progress_sink=progress_sink,
                    memory_maintenance_enabled=False,
                ),
            )

            output = self.capture(
                handle_message,
                "请直接回答",
                _CliModeContext(
                    runtime=ModeRuntime(
                        name="default",
                        definition=ModeDefinition(
                            name="default",
                            system_prompt="system",
                            tool_use_prompt="tool prompt",
                        ),
                        prefix_profile=None,
                        persona=persona_profile,
                        tool_count=0,
                        permission_policy=None,
                        agent_run_config=AgentRunConfig(),
                        max_prompt_characters=None,
                    ),
                    memory=memory,
                    conversation_log=None,
                    session=session,
                ),
                CliRuntime(
                    cost_tracker=CostTracker(enabled=False),
                    trace_logger=trace_logger,
                    important_memory_store=important_memory_store,
                    loop_state_store=LoopStateStore(
                        str(Path(temp_dir) / "pending_loop.json")
                    ),
                    tool_registry=self.build_registry(temp_dir),
                    progress_sink=progress_sink,
                    skill_provider=MultiRootSkillProvider(["skills"]),
                    retry_config=RetryConfig(max_json_repair_retries=1),
                ),
            )

        self.assertIn("完成", output)
        self.assertEqual(utility_llm.calls, [])
        self.assertEqual(len(memory.recent_messages), 2)

    def test_tool_command_invokes_echo_and_reports_bad_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = self.build_registry(temp_dir)

            success = self.capture(
                handle_tool_command,
                '/tool echo {"text": "hi"}',
                registry,
            )
            bad_json = self.capture(handle_tool_command, "/tool echo {bad", registry)

            self.assertEqual(success.strip(), "hi")
            self.assertIn("工具参数不是合法 JSON", bad_json)

    def test_skills_command_lists_skills(self):
        """`/skills` 只做展示：技能不再参与自动选择（检索分支已下线）。"""
        provider = MultiRootSkillProvider(["skills"])

        listed = self.capture(handle_skills_command, "/skills", provider)
        retired_query = self.capture(
            handle_skills_command,
            "/skills for 创建技能",
            provider,
        )

        self.assertIn("已发现 Skills", listed)
        self.assertIn("create-skill", listed)
        self.assertIn("SKILL.md", listed)
        # 带参写法（含已下线的 /skills for）给出用法与现状说明，不再打分检索。
        self.assertIn("技能检索已下线", retired_query)
        self.assertNotIn("相关 Skills", retired_query)
        self.assertNotIn("score=", retired_query)

    def test_memory_command_adds_lists_and_deletes_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ImportantMemoryStore(str(Path(temp_dir) / "important.sqlite"))

            empty = self.capture(handle_memory_command, "/memory", store)
            added = self.capture(
                handle_memory_command,
                "/memory add preference 喜欢简洁回复",
                store,
            )
            memory_id = store.list()[0].id
            listed = self.capture(handle_memory_command, "/memory", store)
            deleted = self.capture(
                handle_memory_command,
                f"/memory delete {memory_id}",
                store,
            )

        self.assertIn("暂无重要记忆", empty)
        self.assertIn("已保存重要记忆", added)
        self.assertIn("喜欢简洁回复", listed)
        self.assertIn(f"已删除重要记忆：{memory_id}", deleted)

    def test_memory_command_write_is_blocked_in_test_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ImportantMemoryStore(str(Path(temp_dir) / "important.sqlite"))

            output = self.capture(
                handle_memory_command,
                "/memory add preference 喜欢简洁回复",
                store,
                test_mode=True,
            )

            self.assertIn("测试模式不写入重要记忆", output)
            self.assertEqual(store.list(), [])

    def test_trace_command_handles_missing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = self.capture(
                handle_trace_command,
                "/trace last",
                Path(temp_dir) / "missing.jsonl",
            )

            self.assertIn("暂无 Agent trace", output)

    def test_trace_command_lists_shows_and_finds_last_trace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.jsonl"
            trace_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "trace_id": "trace-one",
                                "timestamp": "2026-08-11T00:00:00+00:00",
                                "user_message": "first request",
                                "selected_tools": ["echo"],
                                "selected_skills": [],
                                "tool_plan": {
                                    "needs_tools": True,
                                    "categories": ["debug"],
                                    "keywords": ["echo"],
                                    "reason": "needs echo",
                                },
                                "tool_calls": [
                                    {
                                        "tool_name": "echo",
                                        "status": "executed",
                                        "success": True,
                                    }
                                ],
                                "stop_reason": "final_response",
                                "final_response": "first done",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "event_type": "mediator_postprocess",
                                "timestamp": "2026-08-11T00:00:01+00:00",
                                "agent_trace_id": "trace-two",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "trace_id": "trace-two",
                                "timestamp": "2026-08-11T00:00:02+00:00",
                                "user_message": "second request",
                                "selected_tools": [],
                                "selected_skills": ["create-skill"],
                                "tool_calls": [],
                                "stop_reason": "final_response",
                                "final_response": "second done",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            listed = self.capture(handle_trace_command, "/trace list", trace_path)
            last = self.capture(handle_trace_command, "/trace last", trace_path)
            shown = self.capture(
                handle_trace_command,
                "/trace show trace-one",
                trace_path,
            )
            missing = self.capture(
                handle_trace_command,
                "/trace show unknown",
                trace_path,
            )

            self.assertIn("trace-one", listed)
            self.assertIn("trace-two", listed)
            self.assertIn("Agent trace: trace-two", last)
            self.assertIn("linked_events", last)
            self.assertIn("create-skill", last)
            self.assertIn("Agent trace: trace-one", shown)
            self.assertIn("needs echo", shown)
            self.assertIn("echo status=executed", shown)
            self.assertIn("找不到 Agent trace：unknown", missing)

    def test_memory_tools_can_be_registered_for_manual_tool_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = self.build_registry(temp_dir)
            register_memory_tools(registry, ImportantMemoryStore())

            output = self.capture(
                handle_tool_command,
                "/tool important_memory_types {}",
                registry,
            )

            self.assertIn("preference", output)


class ModeCommandTest(unittest.TestCase):
    """/mode 命令：列表标记当前、切换改指针、未知名与未启用提示。"""

    def capture(self, fn, *args, **kwargs) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            fn(*args, **kwargs)
        return buffer.getvalue()

    def test_mode_lists_all_modes_and_marks_current(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            router = build_mode_router(temp_dir)
            output = self.capture(handle_mode_command, "/mode", router)
        self.assertIn("可用模式", output)
        self.assertIn("* default（当前）", output)
        self.assertIn("custom", output)
        self.assertIn("/mode <名称>", output)

    def test_mode_switch_changes_router_pointer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            router = build_mode_router(temp_dir)
            output = self.capture(handle_mode_command, "/mode custom", router)
        self.assertIn("已切换到模式：custom", output)
        self.assertIn("下一轮对话生效", output)
        self.assertEqual(router.current_name, "custom")

    def test_mode_unknown_name_keeps_current(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            router = build_mode_router(temp_dir)
            output = self.capture(handle_mode_command, "/mode nope", router)
        self.assertIn("未知模式", output)
        self.assertIn("default", output)
        self.assertEqual(router.current_name, "default")

    def test_mode_without_router_hints_config(self):
        output = self.capture(handle_mode_command, "/mode", None)
        self.assertIn("多模式未启用", output)


class RollbackCommandTest(unittest.TestCase):
    """`/rollback` 的 CLI 分发：撤对话记录（只撤历史注入，不动文件）。"""

    def capture(self, fn, *args, **kwargs) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            fn(*args, **kwargs)
        return buffer.getvalue()

    def build(self, temp_dir: str, answers: list[str]):
        """带会话记录的 CLI 会话（其余端口最小化）。"""
        memory = ConversationMemory(max_recent_messages=0)
        utility_llm = SequenceLLM([])
        important_memory_store = ImportantMemoryStore(
            str(Path(temp_dir) / "important.sqlite")
        )
        # 真实文件路径（不用 :memory:：该库的表靠落盘路径建）。
        trace_logger = AgentTraceLogger(str(Path(temp_dir) / "trace.jsonl"))
        progress_sink = NoopProgressSink()
        loop_state_store = LoopStateStore(str(Path(temp_dir) / "pending_loop.json"))
        conversation_log = ConversationLog(
            directory=str(Path(temp_dir) / "sessions"), session_id="cli-test"
        )
        primary_llm = SequenceLLM(answers)
        session = HarnessSession(
            llm_client=primary_llm,
            tool_registry=build_default_registry(
                workspace_root=temp_dir,
                allowed_read_roots=[temp_dir],
                allowed_write_roots=[temp_dir],
            ),
            prompt_assembler=TemplatePromptAssembler(),
            permission_policy=ToolPermissionPolicy(),
            agent_run_config=AgentRunConfig(),
            trace_logger=trace_logger,
            progress_sink=progress_sink,
            loop_state_store=loop_state_store,
            conversation_log=conversation_log,
            hooks=build_turn_hooks(
                memory=memory,
                important_memory_store=important_memory_store,
                utility_llm_client=utility_llm,
                memory_consolidation_prompt="memory consolidation",
                trace_logger=trace_logger,
                progress_sink=progress_sink,
                memory_maintenance_enabled=False,
            ),
        )
        return (
            session,
            memory,
            loop_state_store,
            conversation_log,
            important_memory_store,
            trace_logger,
        )

    def message(self, parts, text: str) -> str:
        session, memory, loop_state_store, _log, important, trace_logger = parts
        return self.capture(
            handle_message,
            text,
            _CliModeContext(
                runtime=ModeRuntime(
                    name="default",
                    definition=ModeDefinition(
                        name="default",
                        system_prompt="system",
                        tool_use_prompt="tool prompt",
                    ),
                    prefix_profile=None,
                    persona=PersonaProfile(base_persona="base", safety_boundary="safe"),
                    tool_count=0,
                    permission_policy=None,
                    agent_run_config=AgentRunConfig(),
                    max_prompt_characters=None,
                ),
                memory=memory,
                conversation_log=None,
                session=session,
            ),
            CliRuntime(
                cost_tracker=CostTracker(enabled=False),
                trace_logger=trace_logger,
                important_memory_store=important,
                loop_state_store=loop_state_store,
                tool_registry=build_default_registry(),
                progress_sink=NoopProgressSink(),
                skill_provider=MultiRootSkillProvider(["skills"]),
                retry_config=RetryConfig(max_json_repair_retries=1),
            ),
        )

    def test_rollback_withdraws_last_turn_via_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parts = self.build(
                temp_dir,
                [
                    '{"type":"final_response","content":"回答1"}',
                    '{"type":"final_response","content":"回答2"}',
                ],
            )
            log = parts[3]
            self.message(parts, "问题1")
            self.message(parts, "问题2")
            self.assertEqual(log.turn_count(), 2)

            output = self.message(parts, "/rollback")

            self.assertIn("已回滚", output)
            self.assertIn("第 2 轮", output)
            # 只剩第 1 轮的 user + assistant 两条历史。user 消息是**模型真正
            # 读到的那份**（agent_task，含入口追加的当前时间戳），不是用户原话。
            history = [m["content"] for m in log.history_messages()]
            self.assertEqual(len(history), 2)
            self.assertTrue(history[0].startswith("问题1"))
            self.assertIn("当前时间", history[0])
            self.assertEqual(history[1], "回答1")
            # 幂等：再撤一次无事可做。
            again = self.message(parts, "/rollback")
            self.assertIn("无需回滚", again)

    def test_rollback_to_turn_and_bad_args(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parts = self.build(
                temp_dir,
                [
                    '{"type":"final_response","content":"回答1"}',
                    '{"type":"final_response","content":"回答2"}',
                ],
            )
            self.message(parts, "问题1")
            self.message(parts, "问题2")

            precise = self.message(parts, "/rollback --to-turn 1")
            self.assertIn("已回滚", precise)

            bad = self.message(parts, "/rollback --to-turn x")
            self.assertIn("必须是整数", bad)
            over = self.message(parts, "/rollback --to-turn 99")
            self.assertIn("超过当前轮数", over)


if __name__ == "__main__":
    unittest.main()
