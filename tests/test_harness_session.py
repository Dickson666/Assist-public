"""harness 会话门面测试（WP1）。

覆盖 docs/development-progress.md （WP1 → 「钩子异常隔离」与
「端口 / 恢复方法」小节）的 6 条：
- run_turn 只写一条 trace 且完成事件回填；
- 钩子异常不打断 turn，降级为 turn_hook trace error；
- pending 落盘 + on_turn_pending 回调 + ctx.pending_action_id；
- 恢复轮同样写 trace（回归“恢复轮无 trace”）；
- postprocess 事件类型透传（mediator_postprocess 兼容）；
- 同一 session 两次装配的 prefix_digest 稳定（不变量 3）。

另含会话记录（ConversationLog）的门面级行为：
- 历史注入位置（当前轮用户输入之前）、注入条数（ctx.history_injected）；
- 完成轮落盘、挂起轮不落盘、恢复轮落盘；
- 跨进程重启（同一份落盘文件、新 session）后历史照样可用；
- 未配置会话记录时行为与改造前一致。
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent import AgentTraceLogger
from agent.errors import AgentErrorEvent
from agent.progress import NoopProgressSink
from agent_tools import build_default_registry, describe_shell_environment
from harness import ConfirmAllPermissionGate, LoopConfig
from harness.conversation import ConversationLog
from harness.pending import LoopStateStore
from harness.runner import AgentRunConfig
from harness.session import (
    HarnessSession,
    PostprocessOutput,
    PromptParts,
    TurnContext,
    TurnHooks,
    TurnRequest,
)
from llm import BaseLLM, LLMResponse


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def text_tool() -> LLMResponse:
    payload = {
        "type": "tool_call",
        "tool_name": "echo",
        "reason": "验证",
        "intent": "调用echo",
        "arguments": {"text": "hi"},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


class RecordingLLM(BaseLLM):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)

    def _next(self) -> LLMResponse:
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0)

    def chat(self, messages: list[dict]) -> str:
        return self._next().content

    def chat_with_metadata(self, messages):
        return self._next()

    def chat_with_tools(self, messages, tools):
        return self._next()


class FakePrefix:
    """结构上满足 harness.session.PrefixSnapshot 的最小前缀快照。"""

    def __init__(self, *, system_prompt: str = "SYS") -> None:
        self.system_prompt = system_prompt
        self.safety_boundary = "SAFETY"
        self.tool_use_prompt = "TOOL_USE"
        self.tool_specs: list[dict[str, Any]] = []


class FakePersona:
    full_persona = "PERSONA"
    safety_boundary = "SAFETY"


class RecordingAssembler:
    """确定性的假装配器：相同 PromptParts → 相同 messages。"""

    def __init__(self) -> None:
        self.calls: list[PromptParts] = []

    def assemble(self, parts: PromptParts) -> list[dict[str, Any]]:
        self.calls.append(parts)
        messages = [
            {"role": "system", "content": f"system:{parts.system_prompt}"},
            {
                "role": "system",
                "content": f"safety:{parts.persona.safety_boundary}",
            },
        ]
        for spec in parts.tool_specs:
            messages.append(
                {"role": "system", "content": f"tool_schema:{spec['name']}"}
            )
        messages.append({"role": "user", "content": parts.user_message})
        return messages


class RecordingPostprocessor:
    def __init__(
        self,
        *,
        final_response: str = "改写过",
        detail: dict[str, Any] | None = None,
        error: AgentErrorEvent | None = None,
    ) -> None:
        self.final_response = final_response
        self.detail = detail if detail is not None else {"status": "mediated"}
        self.error = error
        self.seen: list[TurnContext] = []

    def postprocess(self, *, agent_response: str, ctx: TurnContext) -> PostprocessOutput:
        self.seen.append(ctx)
        return PostprocessOutput(
            final_response=self.final_response,
            detail=dict(self.detail),
            error=self.error,
        )


class SessionTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.trace_path = self.root / "traces.jsonl"
        self.trace_logger = AgentTraceLogger(str(self.trace_path))
        self.loop_state_store = LoopStateStore(str(self.root / "pending_loop.json"))
        self.registry = build_default_registry()
        self.assembler = RecordingAssembler()
        self.prefix = FakePrefix()
        self.session_log_dir = self.root / "sessions"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def make_session(self, *, llm, **kwargs) -> HarnessSession:
        params: dict[str, Any] = {
            "llm_client": llm,
            "tool_registry": self.registry,
            "prompt_assembler": self.assembler,
            "agent_run_config": AgentRunConfig(max_tool_steps=3),
            "loop_config": LoopConfig(max_steps=3),
            "trace_logger": self.trace_logger,
            "progress_sink": NoopProgressSink(),
            "loop_state_store": self.loop_state_store,
        }
        params.update(kwargs)
        return HarnessSession(**params)

    def request(self, message: str = "任务：echo hi", **kwargs) -> TurnRequest:
        params: dict[str, Any] = {
            "message": message,
            "persona": FakePersona(),
            "prefix": self.prefix,
        }
        params.update(kwargs)
        return TurnRequest(**params)

    def records(self) -> list[dict[str, Any]]:
        if not self.trace_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def traces(self) -> list[dict[str, Any]]:
        return [record for record in self.records() if record.get("trace_id")]

    def events(self, event_type: str | None = None) -> list[dict[str, Any]]:
        items = [record for record in self.records() if not record.get("trace_id")]
        if event_type is None:
            return items
        return [item for item in items if item.get("event_type") == event_type]


class RuntimeEnvironmentPrefixTest(SessionTestBase):
    """运行环境声明必须"会话创建时形成一次、固化进前缀"。

    环境段（OS / shell / 命令白名单 / 解释器）由入口在会话创建时生成一次并放进
    `PrefixProfile`；此后即使本机环境变化、或调用方在 `TurnRequest` 里传了别的
    `tool_use_prompt`，本会话也必须继续用那份固化文本（前缀字节稳定）。
    """

    def test_frozen_prefix_wins_over_per_turn_tool_use_prompt(self):
        frozen = "BASE\n" + "\n".join(describe_shell_environment("C:/frozen/python.exe"))
        prefix = FakePrefix()
        prefix.tool_use_prompt = frozen
        llm = MessageRecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm)

        session.run_turn(self.request("问题一", prefix=prefix))
        # 第二轮：环境"变了"（此刻重新生成会得到不同文本），且调用方另传了一份
        # tool_use_prompt —— 会话仍必须用创建时固化的那份。
        with patch("agent_tools.command_tools.shutil.which", return_value=None):
            session.run_turn(
                self.request("问题二", prefix=prefix, tool_use_prompt="CHANGED")
            )

        first_parts, second_parts = self.assembler.calls[-2], self.assembler.calls[-1]
        self.assertEqual(first_parts.tool_use_prompt, frozen)
        self.assertEqual(second_parts.tool_use_prompt, frozen)
        self.assertIn("运行环境", second_parts.tool_use_prompt)
        self.assertIn("只读白名单", second_parts.tool_use_prompt)

    def test_prefix_messages_stay_append_only_with_environment_declaration(self):
        prefix = FakePrefix()
        prefix.tool_use_prompt = "BASE\n" + "\n".join(
            describe_shell_environment("python3")
        )
        llm = MessageRecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm)

        session.run_turn(self.request("问题一", prefix=prefix))
        session.run_turn(self.request("问题二", prefix=prefix))

        first, second = llm.seen[0], llm.seen[1]
        # 第 2 轮消息以第 1 轮（去掉当前输入）为前缀：环境段没有逐轮重算。
        shared = len(first) - 1
        self.assertEqual(second[:shared], first[:shared])


class RunTurnTest(SessionTestBase):
    def test_run_turn_writes_single_trace_and_backfills_events(self):
        llm = RecordingLLM([text_tool(), text_final("echo 完成")])
        session = self.make_session(llm=llm)
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        ctx = session.run_turn(self.request())

        self.assertEqual(ctx.stop_reason, "final_response")
        self.assertEqual(ctx.final_response, "echo 完成")
        self.assertEqual(len(ctx.tool_calls), 1)
        traces = self.traces()
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["stop_reason"], "final_response")
        self.assertEqual(len(traces[0]["tool_calls"]), 1)
        self.assertEqual(traces[0]["selected_tools"], ["echo"])
        # 事件级回填：LLM 决策与工具执行时序都进了同一条 trace。
        self.assertTrue(traces[0]["llm_decisions"])

    def test_hook_exception_does_not_break_turn(self):
        def boom(ctx: TurnContext) -> None:
            raise RuntimeError("钩子炸了")

        llm = RecordingLLM([text_final("仍然返回")])
        session = self.make_session(
            llm=llm,
            hooks=TurnHooks(on_turn_completed=boom),
        )

        ctx = session.run_turn(self.request())

        self.assertEqual(ctx.final_response, "仍然返回")
        errors = self.events("error")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error_type"], "turn_hook")
        self.assertEqual(errors[0]["fallback"], "keep_turn_result")

    def test_pending_saves_state_and_calls_hook(self):
        seen: list[tuple[TurnContext, Any]] = []
        llm = RecordingLLM([text_tool(), text_final("批准后完成")])
        session = self.make_session(
            llm=llm,
            permission_gate=ConfirmAllPermissionGate(),
            hooks=TurnHooks(on_turn_pending=lambda ctx, state: seen.append((ctx, state))),
        )
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        ctx = session.run_turn(self.request())

        self.assertEqual(ctx.stop_reason, "pending_confirmation")
        pending = self.loop_state_store.pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(ctx.pending_action_id, pending[0].id)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][1].id, pending[0].id)

    def test_resume_after_approval_writes_trace(self):
        llm = RecordingLLM([text_tool(), text_final("批准后完成")])
        session = self.make_session(
            llm=llm,
            permission_gate=ConfirmAllPermissionGate(),
        )
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        paused = session.run_turn(self.request())
        self.assertEqual(paused.stop_reason, "pending_confirmation")
        self.assertEqual(len(self.traces()), 1)

        resumed = session.resume_after_approval(request=self.request())

        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "批准后完成")
        # 回归：恢复轮必须同样写 trace（旧实现完全没有）。
        self.assertEqual(len(self.traces()), 2)

    def test_postprocess_event_type_passthrough(self):
        postprocessor = RecordingPostprocessor(detail={"status": "mediated"})
        llm = RecordingLLM([text_final("原始回复")])
        session = self.make_session(
            llm=llm,
            response_postprocessor=postprocessor,
        )

        ctx = session.run_turn(
            self.request(postprocess_event_type="mediator_postprocess")
        )

        self.assertEqual(ctx.final_response, "改写过")
        self.assertEqual(ctx.agent_response, "原始回复")
        events = self.events("mediator_postprocess")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["status"], "mediated")
        # trace 记录 Agent 原始输出（postprocess 结果只体现在 ctx 与事件里）。
        self.assertEqual(self.traces()[0]["final_response"], "原始回复")

    def test_postprocess_error_is_written_as_trace_error(self):
        postprocessor = RecordingPostprocessor(
            error=AgentErrorEvent(
                error_type="mediator_postprocess",
                phase="mediator_postprocess",
                message="输出端 mediator 失败",
            )
        )
        llm = RecordingLLM([text_final("原始回复")])
        session = self.make_session(
            llm=llm,
            response_postprocessor=postprocessor,
        )

        ctx = session.run_turn(self.request())

        self.assertEqual(ctx.stop_reason, "final_response")
        errors = self.events("error")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error_type"], "mediator_postprocess")

    def test_resume_from_state_writes_trace_and_completes(self):
        """重启级 /confirm 路径：新会话从 LoopState 重建 runner 并补齐记账。"""
        llm = RecordingLLM([text_tool()])
        session = self.make_session(
            llm=llm,
            permission_gate=ConfirmAllPermissionGate(),
        )
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]
        paused = session.run_turn(self.request())
        self.assertEqual(paused.stop_reason, "pending_confirmation")
        state = self.loop_state_store.pending()[0]

        # 模拟进程重启：新会话、新 LLM 客户端，只带同一个 LoopStateStore。
        restarted = self.make_session(
            llm=RecordingLLM([text_final("重启后完成")]),
            permission_gate=ConfirmAllPermissionGate(),
        )
        trace_before = len(self.traces())

        resumed = restarted.resume_from_state(state, request=self.request())

        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "重启后完成")
        self.assertIsNone(resumed.pending_action_id)
        self.assertEqual(len(self.traces()), trace_before + 1)

    def test_resume_from_state_continuation_writes_trace(self):
        llm = RecordingLLM([text_tool(), text_tool()])
        session = self.make_session(
            llm=llm,
            loop_config=LoopConfig(max_steps=1, continuation_steps=2),
        )
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]
        paused = session.run_turn(self.request())
        self.assertEqual(paused.stop_reason, "pending_more_steps")
        state = self.loop_state_store.pending()[0]
        self.assertEqual(state.action_type, "continuation")

        restarted = self.make_session(llm=RecordingLLM([text_final("继续后完成")]))
        trace_before = len(self.traces())

        resumed = restarted.resume_continuation_from_state(
            state,
            request=self.request(),
        )

        self.assertEqual(resumed.final_response, "继续后完成")
        self.assertEqual(len(self.traces()), trace_before + 1)

    def test_prefix_digest_stable_across_turns(self):
        llm = RecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm)
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        first = session.run_turn(self.request("第一条"))
        second = session.run_turn(self.request("第一条"))

        self.assertTrue(first.prefix_digest)
        self.assertEqual(first.prefix_digest, second.prefix_digest)


class MessageRecordingLLM(RecordingLLM):
    """记录每次进入模型的 messages（用于断言历史注入的位置与内容）。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def _capture(self, messages) -> None:
        self.seen.append([dict(message) for message in messages])

    def chat(self, messages: list[dict]) -> str:
        self._capture(messages)
        return super().chat(messages)

    def chat_with_metadata(self, messages):
        self._capture(messages)
        return super().chat_with_metadata(messages)

    def chat_with_tools(self, messages, tools):
        self._capture(messages)
        return super().chat_with_tools(messages, tools)


class ConversationHistoryTest(SessionTestBase):
    """会话记录（harness.conversation）在门面上的行为。"""

    def make_log(self, session_id: str = "cli") -> ConversationLog:
        return ConversationLog(
            directory=self.session_log_dir,
            session_id=session_id,
        )

    def test_first_turn_injects_no_history(self):
        llm = MessageRecordingLLM([text_final("第一条回复")])
        session = self.make_session(llm=llm, conversation_log=self.make_log())

        ctx = session.run_turn(self.request("第一个问题"))

        self.assertEqual(ctx.history_injected, 0)
        # RecordingAssembler 产出 system / safety / user 三条，无历史时逐字不变。
        self.assertEqual(len(llm.seen[0]), 3)
        self.assertEqual(llm.seen[0][-1]["content"], "第一个问题")

    def test_completed_turn_is_persisted_with_log_fields(self):
        llm = MessageRecordingLLM([text_final("第一条回复")])
        log = self.make_log()
        session = self.make_session(llm=llm, conversation_log=log)

        ctx = session.run_turn(self.request("第一个问题"))

        turns = log.turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].status, "completed")
        self.assertEqual(turns[0].trace_id, ctx.trace_id)
        self.assertEqual(turns[0].stop_reason, "final_response")
        # 流里记的是这一轮的原始对话（user + assistant）。
        self.assertEqual(
            [record.message for record in log.messages()],
            [
                {"role": "user", "content": "第一个问题"},
                {"role": "assistant", "content": "第一条回复"},
            ],
        )

    def test_second_turn_injects_history_before_current_message(self):
        llm = MessageRecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm, conversation_log=self.make_log())

        session.run_turn(self.request("第一个问题"))
        ctx = session.run_turn(self.request("第二个问题"))

        messages = llm.seen[1]
        self.assertEqual(ctx.history_injected, 2)
        self.assertEqual(
            [message["role"] for message in messages[-3:]],
            ["user", "assistant", "user"],
        )
        self.assertEqual(messages[-3]["content"], "第一个问题")
        self.assertEqual(messages[-2]["content"], "一")
        self.assertEqual(messages[-1]["content"], "第二个问题")

    def test_messages_are_append_only_across_turns(self):
        """第 2 轮的消息序列以第 1 轮（去掉当前输入）为前缀 → 缓存可一路命中。"""
        llm = MessageRecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm, conversation_log=self.make_log())

        session.run_turn(self.request("第一个问题"))
        session.run_turn(self.request("第二个问题"))

        first, second = llm.seen[0], llm.seen[1]
        shared = len(first) - 1
        self.assertEqual(second[:shared], first[:shared])

    def test_restart_reads_history_from_disk(self):
        first = self.make_session(
            llm=MessageRecordingLLM([text_final("第一轮回复")]),
            conversation_log=self.make_log(),
        )
        first.run_turn(self.request("第一个问题"))

        # 模拟进程重启：新 session、新的 LLM，但共享同一份落盘记录。
        restarted_llm = MessageRecordingLLM([text_final("第二轮回复")])
        restarted = self.make_session(
            llm=restarted_llm,
            conversation_log=self.make_log(),
        )
        ctx = restarted.run_turn(self.request("第二个问题"))

        self.assertEqual(ctx.history_injected, 2)
        self.assertEqual(restarted_llm.seen[0][-3]["content"], "第一个问题")
        self.assertEqual(restarted_llm.seen[0][-2]["content"], "第一轮回复")

    def test_full_history_is_injected_without_window(self):
        llm = MessageRecordingLLM(
            [text_final("一"), text_final("二"), text_final("三")]
        )
        session = self.make_session(
            llm=llm,
            conversation_log=self.make_log(),
        )

        session.run_turn(self.request("问题一"))
        session.run_turn(self.request("问题二"))
        ctx = session.run_turn(self.request("问题三"))

        # 历史不做窗口裁剪：前两轮（4 条消息）全部进入本轮 prompt。
        self.assertEqual(ctx.history_injected, 4)
        contents = [message["content"] for message in llm.seen[2]]
        self.assertIn("问题一", contents)
        self.assertIn("问题二", contents)

    def test_pending_turn_is_recorded_only_after_resume(self):
        llm = MessageRecordingLLM([text_tool(), text_final("批准后完成")])
        log = self.make_log()
        session = self.make_session(
            llm=llm,
            conversation_log=log,
            permission_gate=ConfirmAllPermissionGate(),
        )
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        paused = session.run_turn(self.request("需要确认的任务"))

        self.assertEqual(paused.stop_reason, "pending_confirmation")
        # 挂起轮不落盘：现场在 LoopState 里，等 /confirm 或拒绝时再闭合。
        self.assertEqual(log.turns(), [])
        self.assertEqual(log.messages(), [])

        resumed = session.resume_after_approval(request=self.request("需要确认的任务"))

        self.assertEqual(resumed.final_response, "批准后完成")
        turns = log.turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].status, "completed")
        self.assertEqual(turns[0].stop_reason, "final_response")
        # 恢复后落盘的是**整轮**的流：user → assistant(tool_calls) → tool → 终答。
        self.assertEqual(
            [record.message["role"] for record in log.messages()],
            ["user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(log.messages()[0].message["content"], "需要确认的任务")
        self.assertEqual(log.messages()[-1].message["content"], "批准后完成")

    def test_recorded_reply_is_the_user_visible_one(self):
        """流里记的是**模型自己的输出**；改写后的用户可见文本只进 ctx / 记忆。

        改写（mediator 输出端）是展示层的事：把改写文本写进流会让下一轮模型看到
        自己从没说过的话（违反 I2「记录 = 流，不重写」）。
        """
        postprocessor = RecordingPostprocessor(final_response="改写后的最终回复")
        llm = MessageRecordingLLM([text_final("原始回复")])
        log = self.make_log()
        session = self.make_session(
            llm=llm,
            conversation_log=log,
            response_postprocessor=postprocessor,
        )

        ctx = session.run_turn(self.request("问题"))

        self.assertEqual(ctx.final_response, "改写后的最终回复")
        self.assertEqual(log.messages()[-1].message["content"], "原始回复")

    def test_sessions_do_not_share_history(self):
        other_llm = MessageRecordingLLM([text_final("别的会话回复")])
        other = self.make_session(
            llm=other_llm,
            conversation_log=self.make_log("other"),
        )
        other.run_turn(self.request("别的会话问题"))

        llm = MessageRecordingLLM([text_final("本会话回复")])
        session = self.make_session(llm=llm, conversation_log=self.make_log("cli"))
        ctx = session.run_turn(self.request("本会话问题"))

        self.assertEqual(ctx.history_injected, 0)
        contents = [message["content"] for message in llm.seen[0]]
        self.assertNotIn("别的会话问题", contents)

    def test_compacted_turns_leave_the_prompt(self):
        """WP8.3 端到端：压缩标记生效后，被压缩轮不再进提示词，摘要进历史块。"""
        llm = MessageRecordingLLM(
            [text_final("回答A"), text_final("回答B"), text_final("回答C")]
        )
        log = self.make_log()
        session = self.make_session(llm=llm, conversation_log=log)
        session.run_turn(self.request("问题A"))
        session.run_turn(self.request("问题B"))

        log.append_compaction(
            up_to_seq=log.turn_end_seq(1), summary="更早对话的摘要"
        )
        ctx = session.run_turn(self.request("问题C"))

        contents = [message["content"] for message in llm.seen[2]]
        self.assertNotIn("问题A", contents)
        self.assertNotIn("回答A", contents)
        self.assertIn("问题B", contents)
        self.assertIn("回答B", contents)
        self.assertIn("更早的对话摘要：\n更早对话的摘要", contents)
        # 摘要 + 第二轮的两条消息
        self.assertEqual(ctx.history_injected, 3)

    def test_retracted_turn_is_not_injected_again(self):
        """WP8.3 端到端：撤回轮不再进提示词，撤回后的新轮照常进历史。"""
        llm = MessageRecordingLLM([text_final("回答A"), text_final("回答A2")])
        log = self.make_log()
        session = self.make_session(llm=llm, conversation_log=log)
        session.run_turn(self.request("问题A"))

        log.append_retract(
            seqs=[record.seq for record in log.messages() if record.turn == 1]
        )
        ctx = session.run_turn(self.request("问题A"))

        # 撤回的那一轮不再注入：本轮 prompt 只剩装配结果本身（历史为空）。
        self.assertEqual(ctx.history_injected, 0)
        self.assertEqual(len(llm.seen[1]), 3)
        # 记录层仍保留被撤回的那一轮（只跳过、不删除），新轮另占 seq。
        self.assertEqual([turn.turn for turn in log.turns()], [1, 2])

    def test_without_log_behavior_is_unchanged(self):
        llm = MessageRecordingLLM([text_final("一"), text_final("二")])
        session = self.make_session(llm=llm)

        session.run_turn(self.request("第一个问题"))
        ctx = session.run_turn(self.request("第二个问题"))

        self.assertEqual(ctx.history_injected, 0)
        # 没有会话记录时不注入任何历史：仍是装配结果的 3 条。
        self.assertEqual(len(llm.seen[1]), 3)

    def test_tool_exchanges_persist_and_are_injected_next_turn(self):
        """2026-10 端到端：工具往返以 **wire 原样**落盘，下一轮逐字节回放。

        覆盖用户验收的期望 B（跨轮逐轮）与 C（工具往返不整条丢弃）；截断只发生在
        轮内（`agent.max_tool_result_chars`），记录层存的就是当时下发的字节。
        """
        llm = MessageRecordingLLM(
            [text_tool(), text_final("echo 完成"), text_final("第二轮回复")]
        )
        log = self.make_log()
        session = self.make_session(llm=llm, conversation_log=log)
        self.prefix.tool_specs = [{"name": "echo", "description": "echo"}]

        session.run_turn(self.request("任务：echo hi"))

        records = log.messages()
        self.assertEqual(
            [record.message["role"] for record in records],
            ["user", "assistant", "tool", "assistant"],
        )
        call = records[1].message["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "echo")
        self.assertIn("hi", call["function"]["arguments"])
        self.assertTrue(records[2].message["content"])  # echo 有真实输出

        # 下一轮：历史就是这一串消息本身（同一个 tool_call_id，不重造）。
        session.run_turn(self.request("继续"))
        history = llm.seen[1]
        roles = [message["role"] for message in history]
        self.assertIn("tool", roles)
        tool_index = roles.index("tool")
        self.assertEqual(roles[tool_index - 1], "assistant")
        assistant = history[tool_index - 1]
        self.assertIn("tool_calls", assistant)
        self.assertEqual(
            assistant["tool_calls"][0]["function"]["name"], "echo"
        )
        self.assertEqual(assistant["tool_calls"][0]["id"], call["id"])
        self.assertEqual(history[tool_index]["tool_call_id"], call["id"])
        self.assertIn("hi", history[tool_index]["content"])


if __name__ == "__main__":
    unittest.main()
