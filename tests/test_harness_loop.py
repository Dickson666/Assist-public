"""harness 阶段 3 验收测试（内部重构记录）。

用 FakeLLM 覆盖 6 类分支：final / one tool / multi tools / invalid /
permission pending / loop exhausted；并验证：
- 事件流顺序与负载（tool_start/tool_end/permission_request/llm_*/decision）；
- 观测回灌绑定 request_id、只追加 tail、stable_prefix 字节不变；
- AllowedToolGate / RepeatGuard / FailurePolicy 各自独立生效；
- import 卫生：harness.loop 不 import chat/task_planner/prompt/persona/skills。
"""

import copy
import json
import pathlib
import subprocess
import sys
import unittest

from harness import (
    AllowedToolGate,
    ConfirmAllPermissionGate,
    FailurePolicy,
    HarnessContext,
    LoopConfig,
    LoopEngine,
    ToolOutcome,
    user_message,
)
from harness.broker import ToolExecutor
from harness.context import (
    final_assistant_text,
    tool_observation_message,
    truncate_observation,
)
from harness.protocol import (
    EVENT_DECISION,
    EVENT_LLM_END,
    EVENT_LLM_START,
    EVENT_PERMISSION_REQUEST,
    EVENT_TOOL_END,
    EVENT_TOOL_START,
)
from llm import LLMResponse

PREFIX = [
    {"role": "system", "content": "你是编码助手。"},
    user_message("任务：阅读 example.py 并汇报"),
]


def final_text(context: HarnessContext) -> str:
    """本轮终答 = 流尾最后一条不带 tool_calls 的 assistant 消息（空串 = 没产出）。"""
    return final_assistant_text(context.ephemeral_tail)


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def text_tool(
    tool_name: str = "file_read",
    arguments: dict | None = None,
    reason: str = "测试原因",
) -> LLMResponse:
    payload = {
        "type": "tool_call",
        "tool_name": tool_name,
        "reason": reason,
        "intent": f"调用{tool_name}",
        "arguments": arguments or {},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def native_tool(
    call_id: str,
    tool_name: str = "file_read",
    arguments: str = "{}",
) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "name": tool_name,
                "arguments": arguments,
            }
        ],
    )


def invalid_text() -> LLMResponse:
    return LLMResponse(content="{not valid json")


class FakeModel:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[dict], list[dict] | None]] = []

    def respond(self, messages, tool_specs=None):
        self.calls.append((copy.deepcopy(list(messages)), tool_specs))
        if not self.responses:
            raise AssertionError("FakeModel 没有更多响应。")
        return self.responses.pop(0)


class FakeExecutor(ToolExecutor):
    def __init__(self, outcomes: list[ToolOutcome] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.invoked: list[tuple[str, dict]] = []

    def invoke(self, tool_name, arguments):
        self.invoked.append((tool_name, arguments))
        if self.outcomes:
            return self.outcomes.pop(0)
        return ToolOutcome(success=True, content=f"{tool_name} 输出 ok")


class LoopEngineTest(unittest.TestCase):
    def make_engine(
        self,
        model: FakeModel,
        *,
        executor: FakeExecutor | None = None,
        **kwargs,
    ) -> LoopEngine:
        executor = executor or FakeExecutor()
        kwargs.setdefault("config", LoopConfig(max_steps=5))
        return LoopEngine(model=model, executor=executor, **kwargs)

    def make_context(self) -> HarnessContext:
        return HarnessContext(stable_prefix=PREFIX)

    # ---------- 6 类分支 ----------

    def test_final_decision_branch(self):
        model = FakeModel([text_final("直接完成")])
        engine = self.make_engine(model)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(final_text(context), "直接完成")
        self.assertEqual(len(model.calls), 1)
        # 终答是流里的一条普通 assistant 消息（不再由运行结果另行携带）。
        self.assertEqual(
            context.ephemeral_tail,
            [{"role": "assistant", "content": "直接完成"}],
        )

    def test_cancel_check_stops_between_steps(self):
        """取消检查在**步与步之间**生效：命中后一次模型调用都不会发生。

        GUI 的"停止生成"依赖这一点 —— 修复前它只能丢弃返回值，而已发出的
        LLM / 工具调用会照跑完（费用照计）。
        """
        model = FakeModel([text_tool("file_read", {"path": "a.py"}), text_final()])
        engine = self.make_engine(model, cancel_check=lambda: True)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "cancelled")
        self.assertEqual(model.calls, [])
        self.assertEqual(context.ephemeral_tail, [])

    def test_cancel_check_absent_keeps_default_behaviour(self):
        """不注入取消检查时行为不变（默认路径零影响）。"""
        model = FakeModel([text_final("直接完成")])
        engine = self.make_engine(model)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(len(model.calls), 1)

    def test_set_cancel_check_switches_per_run(self):
        """引擎可复用：`set_cancel_check` 支持按 run 切换（runner 会复用引擎）。"""
        model = FakeModel([text_final("直接完成"), text_final("第二次")])
        engine = self.make_engine(model)

        engine.set_cancel_check(lambda: True)
        first = engine.run(self.make_context())
        self.assertEqual(first.result.stop_reason, "cancelled")

        engine.set_cancel_check(None)
        second = engine.run(self.make_context())
        self.assertEqual(second.result.stop_reason, "final_response")

    def test_one_tool_then_final_branch(self):
        model = FakeModel([text_tool("file_read", {"path": "a.py"}), text_final()])
        executor = FakeExecutor(
            [ToolOutcome(success=True, content="文件内容 hello")]
        )
        engine = self.make_engine(model, executor=executor)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(len(executor.invoked), 1)
        self.assertEqual(executor.invoked[0][0], "file_read")
        self.assertEqual(run.result.tool_requests[0].tool_name, "file_read")

        tail = context.ephemeral_tail
        self.assertEqual(
            [message.get("role") for message in tail],
            ["assistant", "tool", "assistant"],
        )
        # 观测回灌绑定该请求的稳定 request_id，内容是工具输出。
        request = run.result.tool_requests[0]
        self.assertEqual(tail[1]["tool_call_id"], request.request_id)
        self.assertEqual(tail[1]["content"], "文件内容 hello")

    def test_multi_tools_branch_executed_in_order(self):
        model = FakeModel(
            [
                LLMResponse(
                    content=(
                        '{"type":"tool_call","tool_name":"file_read",'
                        '"arguments":{"path":"a.py"}}\n'
                        '{"type":"tool_call","tool_name":"file_write",'
                        '"arguments":{"path":"a.py","content":"x"}}'
                    )
                ),
                text_final(),
            ]
        )
        executor = FakeExecutor()
        engine = self.make_engine(model, executor=executor)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(
            [name for name, _ in executor.invoked],
            ["file_read", "file_write"],
        )
        self.assertEqual(len(run.result.tool_requests), 2)
        # 一条助手决策消息 + 两条 tool 观测 + 终答。
        roles = [message.get("role") for message in context.ephemeral_tail]
        self.assertEqual(roles, ["assistant", "tool", "tool", "assistant"])

    def test_invalid_decision_repaired_then_final(self):
        model = FakeModel([invalid_text(), text_final("修复后完成")])
        engine = self.make_engine(model)
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(final_text(context), "修复后完成")
        # 修复提示以 system 消息追加在 tail。
        self.assertIn(
            "不符合工具调用协议",
            context.ephemeral_tail[0]["content"],
        )
        # 决策事件出现过两次（invalid + 修复后）。
        decision_events = [
            event for event in run.events if event.kind == EVENT_DECISION
        ]
        self.assertEqual(len(decision_events), 2)

    def test_invalid_decision_stops_when_retries_exhausted(self):
        """修复重试耗尽 → 补一次收尾调用：回答来自模型，不是 harness 的提示文本。"""
        model = FakeModel([invalid_text(), text_final("基于已有信息的回答")])
        engine = self.make_engine(
            model,
            failure_policy=FailurePolicy(max_json_repair_retries=0),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "invalid_tool_decision")
        # 收尾调用把"请基于已有信息给出最终回复"真的发给了模型（此前这句话被
        # 直接当成给用户的回答）。
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(final_text(context), "基于已有信息的回答")
        self.assertNotIn("请基于已有信息", final_text(context))
        self.assertIn(
            "请基于已有信息给出最终回复",
            [message.get("content") for message in context.ephemeral_tail if message["role"] == "system"][-1],
        )

    def test_lenient_final_converts_invalid_to_final(self):
        # lenient_final=True：修复重试耗尽后，模型最后的实质输出（裸文本）
        # 原样作为 final 内容收尾，不再判 invalid 终局。
        model = FakeModel([invalid_text()])
        engine = self.make_engine(
            model,
            failure_policy=FailurePolicy(max_json_repair_retries=0),
            config=LoopConfig(max_steps=5, lenient_final=True),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(final_text(context), "{not valid json")
        self.assertEqual(len(model.calls), 1)
        # 注：空输出的"宽容"由解析层既有语义处理（无 JSON → final），不经过
        # 本开关；本开关只兜"解析得出对象但 type 无效 / 语法坏"的 invalid。

    def test_broken_final_envelope_salvaged_as_final(self):
        """损坏的终答信封在重试耗尽后原样收尾（2026-10 web GUI 死法回归）。

        模型已完工、想给终答，但 content 里引号未转义导致信封 JSON 反复
        解析失败：旧语义判死（stop=invalid_tool_decision、无终答，GUI 显示
        "空回复"+反复协议报错）。现在信封意图明确（含 final_response、不含
        tool_call）即原样收尾——主聊天路径没有验收兜底，判死的代价是用户
        什么都收不到。
        """
        broken = '{"type": "final_response", "content": "He said "hi" loudly"}'
        model = FakeModel([LLMResponse(content=broken) for _ in range(2)])
        engine = self.make_engine(model)  # 默认 max_json_repair_retries=1
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        self.assertEqual(final_text(context), broken)
        # 修复重试先真实发生过（两次模型调用），降级只发生在耗尽之后。
        self.assertEqual(len(model.calls), 2)

    def test_broken_final_envelope_salvaged_in_wrap_up_call(self):
        """首输出无信封意图、收尾调用里才产出损坏信封：同样原样收尾。

        （重试预算为 0 且首次输出就带信封意图时，降级发生在 `_run_step`，
        见 test_broken_final_envelope_salvaged_as_final；本例覆盖 `_finish`
        收尾调用这条更深的兜底路径。）
        """
        broken = '{"type": "final_response", "content": "未转义 " 引号"}'
        model = FakeModel([invalid_text(), LLMResponse(content=broken)])
        engine = self.make_engine(
            model,
            failure_policy=FailurePolicy(max_json_repair_retries=0),
        )
        context = self.make_context()

        run = engine.run(context)

        # stop_reason 保留非终答原因，但"有没有回答"以流为准：信封原文成了终答。
        self.assertEqual(run.result.stop_reason, "invalid_tool_decision")
        self.assertEqual(final_text(context), broken)
        self.assertEqual(len(model.calls), 2)

    def test_broken_tool_call_envelope_not_salvaged(self):
        """损坏输出指向工具调用（含 tool_call）时**不**降级：仍按 invalid 收尾。

        终答降级只认"final_response 意图"；把残缺的工具调用当终答展示给
        用户是错误行为，保持严格判死 + 收尾调用。
        """
        broken = '{"type": "tool_call", "tool_name": "file_read", "arg'
        model = FakeModel([LLMResponse(content=broken) for _ in range(2)])
        engine = self.make_engine(
            model,
            failure_policy=FailurePolicy(max_json_repair_retries=0),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "invalid_tool_decision")
        self.assertEqual(final_text(context), "")
        self.assertEqual(len(model.calls), 2)

    def test_permission_pending_branch(self):
        model = FakeModel([text_tool("python_run", {"code": "print(1)"})])
        executor = FakeExecutor()
        engine = self.make_engine(
            model,
            executor=executor,
            permission_gate=ConfirmAllPermissionGate(),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "pending_confirmation")
        # 挂起轮没有终答（等用户确认后由恢复路径产出），也**不**补收尾调用。
        self.assertEqual(final_text(context), "")
        self.assertEqual(len(model.calls), 1)
        # 工具未被执行，也没有观测回灌。
        self.assertEqual(executor.invoked, [])
        self.assertIsNone(
            next(
                (
                    event
                    for event in run.events
                    if event.kind == EVENT_TOOL_START
                ),
                None,
            )
        )
        permission_events = [
            event
            for event in run.events
            if event.kind == EVENT_PERMISSION_REQUEST
        ]
        self.assertEqual(len(permission_events), 1)
        self.assertEqual(
            permission_events[0].payload.get("tool_name"),
            "python_run",
        )
        self.assertIn("需要用户确认", permission_events[0].payload.get("reason"))

    def test_loop_exhausted_branch(self):
        """步数耗尽：先补一次收尾调用，回答由模型给出（不是 harness 的提示文本）。"""
        model = FakeModel(
            [
                text_tool("file_read", {"path": "a.py"}),
                text_tool("file_read", {"path": "b.py"}),
                text_final("两个文件都读过了，汇总如下。"),
            ]
        )
        engine = self.make_engine(
            model,
            config=LoopConfig(max_steps=2),
        )
        context = self.make_context()

        run = engine.run(context)

        # stop_reason 仍是 loop_exhausted（编排路径据此判失败），但"有没有回答"由流判定。
        self.assertEqual(run.result.stop_reason, "loop_exhausted")
        self.assertEqual(len(run.result.tool_requests), 2)
        self.assertEqual(final_text(context), "两个文件都读过了，汇总如下。")
        # 每轮 5 类事件，共 2 轮 + 收尾调用一轮。
        kinds = [event.kind for event in run.events]
        self.assertEqual(
            kinds,
            [
                EVENT_LLM_START,
                EVENT_LLM_END,
                EVENT_DECISION,
                EVENT_TOOL_START,
                EVENT_TOOL_END,
            ]
            * 2
            + [EVENT_LLM_START, EVENT_LLM_END, EVENT_DECISION],
        )

    # ---------- 策略独立生效 ----------

    def test_allowed_tool_gate_denies_unselected_tool(self):
        model = FakeModel(
            [text_tool("python_run", {"code": "x"}), text_final("换用已授权工具回答。")]
        )
        executor = FakeExecutor()
        engine = self.make_engine(
            model,
            executor=executor,
            allowed_gate=AllowedToolGate({"file_read"}),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "unselected_tool")
        self.assertEqual(executor.invoked, [])
        # 被拒的 tool_call 必须有响应，否则流不闭合（真实服务端 400）。
        self.assertEqual(
            [message["role"] for message in context.ephemeral_tail][:2],
            ["assistant", "tool"],
        )
        self.assertEqual(final_text(context), "换用已授权工具回答。")

    def test_repeat_guard_denies_duplicate_request_in_one_decision(self):
        # 同一文本工具调用出现两次：稳定 id 相同 → RepeatGuard 拦截第二次。
        duplicated = (
            '{"type":"tool_call","tool_name":"echo",'
            '"arguments":{"text":"hi"}}\n'
            '{"type":"tool_call","tool_name":"echo",'
            '"arguments":{"text":"hi"}}'
        )
        model = FakeModel(
            [LLMResponse(content=duplicated), text_final("重复请求已拦下。")]
        )
        executor = FakeExecutor()
        engine = self.make_engine(
            model,
            executor=executor,
            config=LoopConfig(max_steps=2, max_same_tool_calls=1),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "max_same_tool_calls")
        self.assertEqual(len(executor.invoked), 1)
        self.assertEqual(len(run.result.tool_requests), 1)
        # 被拦下的那个请求同样有占位观测（一个 tool_call 恰好一条响应）。
        self.assertEqual(final_text(context), "重复请求已拦下。")

    def test_observation_binds_native_request_id(self):
        model = FakeModel([native_tool("call_native_1", arguments='{"path":"a.py"}'), text_final()])
        executor = FakeExecutor()
        engine = self.make_engine(model, executor=executor)
        context = self.make_context()

        run = engine.run(context)

        observation = context.ephemeral_tail[-2]  # 末尾是终答，观测在它之前
        self.assertEqual(observation["tool_call_id"], "call_native_1")
        request = run.result.tool_requests[0]
        self.assertEqual(request.request_id, "call_native_1")
        self.assertEqual(observation["content"], "file_read 输出 ok")

    def test_assistant_replay_carries_tool_calls_without_duplicating_payload(self):
        """回灌的助手消息只带结构化 tool_calls，content 留空（2026-10 成本修正）。

        背景：native 路径下 `decision.raw` 就是 tool_calls 的 JSON，若同时写进
        content，服务端会把整份参数（如整份待写入的文件正文）**计费两次**；实测
        5 轮全链真跑里这部分占未命中缓存成本的约 37%、总成本的约 15%。
        """
        big = "x" * 2000
        model = FakeModel(
            [
                native_tool(
                    "call_dup_1",
                    tool_name="file_write",
                    arguments=json.dumps({"path": "a.py", "content": big}),
                ),
                text_final(),
            ]
        )
        engine = self.make_engine(model, executor=FakeExecutor())

        engine.run(self.make_context())

        # 第 2 步发出的消息里含第 1 步的助手决策消息：它必须带 tool_calls（服务端
        # 要求 tool 观测有对应请求），且不得把同一份参数再写一遍。
        sent = model.calls[1][0]
        assistant = [item for item in sent if item.get("role") == "assistant"][-1]
        self.assertEqual(assistant["content"], "")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_dup_1")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "file_write")
        self.assertEqual(json.dumps(assistant, ensure_ascii=False).count(big), 1)

    def test_fail_fast_on_tool_error(self):
        model = FakeModel(
            [
                text_tool("command", {"command": "pytest"}),
                text_final("测试失败，我看不到通过的证据。"),
            ]
        )
        executor = FakeExecutor(
            [ToolOutcome(success=False, error="exit_code: 2")]
        )
        engine = self.make_engine(
            model,
            executor=executor,
            failure_policy=FailurePolicy(fail_fast_on_tool_error=True),
        )
        context = self.make_context()

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "tool_failed_fast")
        # 失败原因随观测进流（模型能看到），而不是被当成给用户的回答。
        self.assertIn(
            "exit_code: 2",
            [message.get("content") for message in context.ephemeral_tail],
        )
        self.assertEqual(final_text(context), "测试失败，我看不到通过的证据。")

    def test_prefix_stays_stable_across_engine_run(self):
        model = FakeModel([text_tool("file_read", {"path": "a.py"}), text_final()])
        executor = FakeExecutor()
        engine = self.make_engine(model, executor=executor)
        context = self.make_context()
        digest_before = context.prefix_digest()

        engine.run(context)

        self.assertEqual(context.prefix_digest(), digest_before)
        self.assertEqual(context.messages()[: len(PREFIX)], PREFIX)

    def test_engine_requires_executor_or_broker(self):
        model = FakeModel([text_final()])
        with self.assertRaises(ValueError):
            LoopEngine(model=model)

    def test_executor_and_event_sink_invocation(self):
        seen = []
        model = FakeModel([text_tool("file_read", {"path": "a.py"}), text_final()])
        executor = FakeExecutor()
        engine = LoopEngine(
            model=model,
            executor=executor,
            config=LoopConfig(max_steps=5),
            event_sink=seen.append,
        )
        context = self.make_context()

        engine.run(context)

        self.assertEqual(
            [event.kind for event in seen],
            [
                EVENT_LLM_START,
                EVENT_LLM_END,
                EVENT_DECISION,
                EVENT_TOOL_START,
                EVENT_TOOL_END,
                EVENT_LLM_START,
                EVENT_LLM_END,
                EVENT_DECISION,
            ],
        )


class LoopApprovalResumeTest(unittest.TestCase):
    """权限确认暂停 → resume_with_approval（不重问模型直接执行）。"""

    def test_approval_resume_executes_paused_request_then_final(self):
        model = FakeModel([text_tool("echo", {"text": "hi"}), text_final("已批准完成")])
        executor = FakeExecutor()
        engine = LoopEngine(
            model=model,
            executor=executor,
            permission_gate=ConfirmAllPermissionGate(),
            config=LoopConfig(max_steps=5),
        )
        context = HarnessContext(stable_prefix=PREFIX)

        first = engine.run(context)
        self.assertEqual(first.result.stop_reason, "pending_confirmation")
        self.assertEqual(executor.invoked, [])
        self.assertEqual(len(model.calls), 1)
        self.assertIsNotNone(engine.pending_request)
        self.assertEqual(engine.pending_request.tool_name, "echo")

        second = engine.resume_with_approval(context)
        self.assertEqual(second.result.stop_reason, "final_response")
        self.assertEqual(final_text(context), "已批准完成")
        # 被暂停的请求直接执行，没有为它重问模型。
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(executor.invoked, [("echo", {"text": "hi"})])
        self.assertEqual(len(second.result.tool_requests), 1)

        roles = [message.get("role") for message in context.ephemeral_tail]
        self.assertEqual(roles, ["assistant", "tool", "assistant"])
        tool_events = [
            event
            for event in second.events
            if event.kind in {EVENT_TOOL_START, EVENT_TOOL_END}
        ]
        self.assertEqual(len(tool_events), 2)

    def test_resume_without_pending_raises(self):
        engine = LoopEngine(
            model=FakeModel([]),
            executor=FakeExecutor(),
            config=LoopConfig(max_steps=5),
        )
        context = HarnessContext(stable_prefix=PREFIX)
        with self.assertRaises(ValueError):
            engine.resume_with_approval(context)


class ObservationBudgetTest(unittest.TestCase):
    """WP4.1：工具观测进入上下文前按 max_tool_result_chars 统一截断。"""

    def make_engine(self, *, content: str, max_tool_result_chars: int) -> tuple:
        model = FakeModel([text_tool("file_read", {"path": "a.py"}), text_final()])
        executor = FakeExecutor([ToolOutcome(success=True, content=content)])
        engine = LoopEngine(
            model=model,
            executor=executor,
            config=LoopConfig(
                max_steps=5,
                max_tool_result_chars=max_tool_result_chars,
            ),
        )
        return engine, executor

    def test_long_observation_is_truncated_with_notice(self):
        content = "x" * 5000
        engine, executor = self.make_engine(
            content=content,
            max_tool_result_chars=200,
        )
        context = HarnessContext(stable_prefix=PREFIX)

        engine.run(context)

        observation = context.ephemeral_tail[1]
        self.assertLessEqual(len(observation["content"]), 200)
        self.assertIn("工具输出已截断", observation["content"])
        self.assertIn("原文 5000 字符", observation["content"])
        # 执行层与事件层拿到的仍是完整内容长度。
        self.assertEqual(len(executor.invoked), 1)

    def test_truncated_flag_appears_in_tool_end_event(self):
        engine, _ = self.make_engine(
            content="y" * 3000,
            max_tool_result_chars=100,
        )
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        tool_end = [event for event in run.events if event.kind == EVENT_TOOL_END]
        self.assertEqual(len(tool_end), 1)
        self.assertTrue(tool_end[0].payload["truncated"])
        self.assertEqual(tool_end[0].payload["content_chars"], 3000)

    def test_zero_budget_keeps_content_byte_identical(self):
        content = "z" * 3000
        engine, _ = self.make_engine(content=content, max_tool_result_chars=0)
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        self.assertEqual(context.ephemeral_tail[1]["content"], content)
        tool_end = [event for event in run.events if event.kind == EVENT_TOOL_END]
        self.assertFalse(tool_end[0].payload["truncated"])


class ToolEventPayloadTest(unittest.TestCase):
    """tool_start / tool_end 事件必须携带真实参数、完整结果与退出码。

    背景：此前两个事件的 payload 只有工具名 / 成功位 / 字符数，GUI 工具卡片
    因此永远拿不到模型下发的参数与工具输出（webapp 的 tool_call_* 特判分支
    没有任何发送方）。命令类工具 exit_code≠0 时 success 仍为 true（失败信息
    在 exit_code 与 stderr 里，agent_tools/command_tools.py 的约定），所以
    退出码必须单独下发，成败展示以它为准。
    """

    def make_engine(self, executor: FakeExecutor) -> LoopEngine:
        model = FakeModel([text_tool(), text_final()])
        return LoopEngine(
            model=model,
            executor=executor,
            config=LoopConfig(max_steps=5),
        )

    def test_tool_events_carry_arguments_result_and_exit_code(self):
        executor = FakeExecutor(
            [ToolOutcome(success=True, content="hi 输出", data={"exit_code": 0})]
        )
        engine = self.make_engine(executor)
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        start = [e for e in run.events if e.kind == EVENT_TOOL_START][0]
        end = [e for e in run.events if e.kind == EVENT_TOOL_END][0]
        self.assertEqual(start.payload["arguments"], {})
        self.assertEqual(end.payload["content"], "hi 输出")
        self.assertEqual(end.payload["exit_code"], 0)
        self.assertEqual(end.payload["error"], "")

    def test_nonzero_exit_code_is_reported_even_when_success(self):
        # 命令跑挂但工具自身没抛异常：success=True + exit_code=1（command_tools 约定）。
        executor = FakeExecutor(
            [ToolOutcome(success=True, content="traceback...", data={"exit_code": 1})]
        )
        engine = self.make_engine(executor)
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        end = [e for e in run.events if e.kind == EVENT_TOOL_END][0]
        self.assertTrue(end.payload["success"])
        self.assertEqual(end.payload["exit_code"], 1)

    def test_error_observation_carries_error_and_no_exit_code(self):
        executor = FakeExecutor([ToolOutcome(success=False, error="FileNotFound")])
        engine = self.make_engine(executor)
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        end = [e for e in run.events if e.kind == EVENT_TOOL_END][0]
        self.assertFalse(end.payload["success"])
        self.assertEqual(end.payload["error"], "FileNotFound")
        self.assertIsNone(end.payload["exit_code"])


class TruncateObservationUnitTest(unittest.TestCase):
    def test_no_limit_returns_content_unchanged(self):
        content = "a" * 100
        self.assertEqual(
            truncate_observation(content, 0),
            (content, False),
        )
        self.assertEqual(
            truncate_observation(content, -1),
            (content, False),
        )

    def test_short_content_is_not_truncated(self):
        self.assertEqual(truncate_observation("abc", 10), ("abc", False))

    def test_tiny_budget_degrades_to_head_cut(self):
        content = "b" * 60
        text, truncated = truncate_observation(content, 5)
        # 预算放不下截断提示时，退化为纯头部截断，仍然守住预算。
        self.assertTrue(truncated)
        self.assertEqual(text, "b" * 5)

    def test_budget_large_enough_keeps_notice(self):
        content = "c" * 500
        text, truncated = truncate_observation(content, 100)
        self.assertTrue(truncated)
        self.assertEqual(len(text), 100)
        self.assertIn("工具输出已截断", text)

    def test_truncation_notice_states_length_and_next_action(self):
        """提示必须"报长度 + 给可行动作"（2026-10）。

        只保留头部的截断会把 unittest 的失败明细整段切掉（明细在最后），模型看不到
        原因就只能盲改重跑——真跑实测 player 任务因此耗尽 70 步预算。提示里必须出现
        **真实存在**的能力（`file_read` 的 start_line），否则等于没说。
        """
        content = "d" * 900
        text, truncated = truncate_observation(content, 400)

        self.assertTrue(truncated)
        self.assertIn("原文 900 字符", text)
        self.assertIn("上面只是开头", text)
        self.assertIn("file_read", text)
        self.assertIn("start_line", text)

    def test_notice_is_dropped_when_budget_cannot_hold_it(self):
        """预算塞不下提示时退化为纯头部截断——这正是提示必须写短的原因。

        提示本身占预算（见 `truncate_observation` 的 keep<=0 分支）：把它写长会让
        "小预算下连提示都没有"，模型于是不知道内容被截断过。
        """
        text, truncated = truncate_observation("e" * 500, 10)

        self.assertTrue(truncated)
        self.assertEqual(text, "e" * 10)
        self.assertNotIn("已截断", text)


class ImportHygieneTest(unittest.TestCase):
    """WP2 收紧：纯循环/协议/上下文层不得 import 任何 agent.*。

    - protocol / context / loop / broker / policies：禁止一切 `import agent`
      或 `from agent`（比黑名单式检查更强）；
    - decision：唯一允许的 agent 依赖是 `from agent.tool_call import ...`
      （LLM 输出解析适配），注释里必须写明它是解析适配层。

    包级守卫（2026-10 harness 包级解耦）：以上只管**源码 import 行**，管不住
    运行期经由包 `__init__` facade 的连带导入。当时的实测：`import harness`
    → harness.adapters → `from agent_tools.registry import ...` →
    agent_tools/__init__ → builtin → command/file/git/web/… → memory →
    prompt/persona → config，一次 import 拖入 50 个仓库模块。现由三条口径守住：
    - adapters.py 的 ToolRegistry 只进 TYPE_CHECKING（运行期鸭子类型）；
    - agent/__init__ 与 cost/__init__ 是 PEP 562 惰性 facade；
    - 本用 subprocess 实测 `import harness` 后的 sys.modules（见下）。
    """

    PURE_MODULES = ("protocol", "context", "loop", "broker", "policies")
    ADAPTER_MODULE = "decision"
    ALLOWED_ADAPTER_IMPORT = "from agent.tool_call import"
    ADAPTER_COMMENT_HINT = "LLM 输出解析适配"

    # `import harness` 不得加载的产品内容层 / 上层入口（顶层包名，精确匹配）。
    FORBIDDEN_TOP_LEVEL = (
        "agent_tools",  # 工具框架与全部具体工具
        "prompt",       # 提示词装配
        "skills",       # Skill 协议与内置技能
        "memory",       # 记忆库
        "persona",      # 人格
        "mediator",     # 已废弃的交互协调器
        "config",       # 配置装配（harness 只认注入的 LoopConfig）
        "chat",         # CLI 入口装配
        "post_turn",    # 产品收尾钩子
        "agent_modes",  # 模式装配
        "voice_host",   # 语音宿主
        "web",          # 单页 GUI
        "webapp",       # FastAPI GUI
    )
    # harness 允许触碰的 agent.* 叶子（基础设施，非内容）；协议对象按 WP2 已归
    # harness.protocol，agent.tool_call 只留解析函数 + 惰性再导出。
    ALLOWED_AGENT_MODULES = frozenset(
        {"agent.errors", "agent.progress", "agent.trace", "agent.tool_call"}
    )

    def _import_lines(self, path: pathlib.Path) -> list[str]:
        source = path.read_text(encoding="utf-8")
        return [
            line.strip()
            for line in source.splitlines()
            if line.lstrip().startswith(("import ", "from "))
        ]

    def test_pure_harness_modules_do_not_import_agent_package(self):
        harness_dir = pathlib.Path(__file__).resolve().parents[1] / "harness"
        for name in self.PURE_MODULES:
            for line in self._import_lines(harness_dir / f"{name}.py"):
                self.assertFalse(
                    line.startswith("import agent")
                    or line.startswith("from agent"),
                    msg=f"harness/{name}.py 不应 import agent.*：{line}",
                )

    def test_decision_module_only_imports_tool_call_adapter(self):
        harness_dir = pathlib.Path(__file__).resolve().parents[1] / "harness"
        path = harness_dir / f"{self.ADAPTER_MODULE}.py"
        agent_imports = [
            line
            for line in self._import_lines(path)
            if line.startswith("import agent") or line.startswith("from agent")
        ]
        for line in agent_imports:
            self.assertTrue(
                line.startswith(self.ALLOWED_ADAPTER_IMPORT),
                msg=(
                    f"harness/{self.ADAPTER_MODULE}.py 只允许 "
                    f"'{self.ALLOWED_ADAPTER_IMPORT} ...'：{line}"
                ),
            )
        self.assertTrue(agent_imports, "decision.py 应保留解析适配导入")
        self.assertIn(
            self.ADAPTER_COMMENT_HINT,
            path.read_text(encoding="utf-8"),
            msg="decision.py 必须在注释里写明这是 LLM 输出解析适配层",
        )

    def test_import_harness_does_not_load_product_layers(self):
        """包级卫生：全新解释器里 `import harness` 不得带入内容层模块。

        用 subprocess 而不是进程内 purge sys.modules：进程内试探会被先行的
        其他导入污染（facade 一旦被人访问过就已缓存），只有冷启动的
        sys.modules 才是"这个包真正的导入面"。
        """
        root = pathlib.Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", "import harness, sys; print(' '.join(sorted(sys.modules)))"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"import harness 失败：\n{result.stderr}")
        modules = set(result.stdout.split())
        leaked_forbidden = sorted(
            name
            for name in modules
            if name.split(".", 1)[0] in self.FORBIDDEN_TOP_LEVEL
        )
        self.assertEqual(
            leaked_forbidden,
            [],
            msg=f"import harness 泄漏了产品内容层模块：{leaked_forbidden}",
        )
        leaked_agent = sorted(
            name
            for name in modules
            if name.startswith("agent.") and name not in self.ALLOWED_AGENT_MODULES
        )
        self.assertEqual(
            leaked_agent,
            [],
            msg=f"import harness 泄漏了 agent 非叶子模块：{leaked_agent}",
        )


if __name__ == "__main__":
    unittest.main()
