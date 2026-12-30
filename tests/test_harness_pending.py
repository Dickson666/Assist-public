"""harness 阶段 5 验收测试（内部重构记录 阶段 5）。

覆盖：
- LoopState 序列化往返（含 ToolCall.request_id、context 快照、去重状态）；
- LoopStateStore 落盘持久化（模拟重启加载）与状态流转；
- 重启恢复流程：pending → 导出 LoopState → 新 runner 恢复 → 不重问模型
  直接执行被暂停工具并续跑；
- 恢复后去重状态仍然生效（不重复执行同一工具）。
"""

import json
import tempfile
import unittest
from pathlib import Path

from agent.tool_call import ToolCall
from agent_tools import build_default_registry
from harness import ConfirmAllPermissionGate, HarnessContext, LoopConfig, user_message
from harness.context import HarnessContextSnapshot
from harness.pending import LoopState, LoopStateStore
from harness.runner import HarnessRunner
from llm import BaseLLM, LLMResponse

PREFIX = [
    {"role": "system", "content": "你是编码助手。"},
    user_message("任务：echo hi"),
]


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def text_tool(tool_name: str = "echo", arguments: dict | None = None) -> LLMResponse:
    payload = {
        "type": "tool_call",
        "tool_name": tool_name,
        "reason": "测试原因",
        "intent": f"调用{tool_name}",
        "arguments": arguments or {},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


class RecordingLLM(BaseLLM):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)

    def chat(self, messages: list[dict]) -> str:
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0).content

    def chat_with_metadata(self, messages):
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0)

    def chat_with_tools(self, messages, tools):
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0)


def make_runner(llm, *, registry, gate=None, **kwargs):
    return HarnessRunner(
        llm_client=llm,
        tool_registry=registry,
        permission_gate=gate,
        **kwargs,
    )


class LoopStateSerializationTest(unittest.TestCase):
    def test_round_trip(self):
        state = LoopState(
            id="abc123",
            user_message="任务：echo hi",
            reason="需要确认",
            tool_call=ToolCall(
                tool_name="echo",
                arguments={"text": "hi"},
                reason="r",
                intent="i",
                next_step="ns",
                request_id="call_x",
            ),
            context_snapshot=HarnessContextSnapshot(
                stable_prefix=({"role": "system", "content": "s"},),
                ephemeral_tail=({"role": "user", "content": "u"},),
                anchors={"start": 1},
            ),
            current_step=3,
            repeat_seen={"echo:{}": 2},
            event_log_pos=5,
            config=LoopConfig(max_steps=7, max_same_tool_calls=2),
            allowed_tool_names=("echo", "file_read"),
            trace_id="trace_1",
        )
        restored = LoopState.from_dict(state.to_dict())
        self.assertEqual(restored, state)
        self.assertEqual(restored.tool_call.request_id, "call_x")
        self.assertEqual(restored.context_snapshot.anchors, {"start": 1})
        self.assertEqual(restored.config.max_steps, 7)
        self.assertEqual(restored.repeat_seen, {"echo:{}": 2})
        self.assertEqual(restored.event_log_pos, 5)

    def test_from_dict_tolerates_missing_fields(self):
        state = LoopState.from_dict({"id": "x"})
        self.assertEqual(state.id, "x")
        self.assertEqual(state.status, "pending")
        self.assertEqual(state.action_type, "approval")
        self.assertIsNone(state.tool_call)
        self.assertIsNone(state.context_snapshot)
        self.assertEqual(state.allowed_tool_names, ())
        self.assertEqual(state.repeat_seen, {})


class LoopStateStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "pending_loop.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make_state(self, action_id: str) -> LoopState:
        return LoopState(
            id=action_id,
            tool_call=ToolCall(tool_name="echo", arguments={}),
            context_snapshot=HarnessContextSnapshot(),
        )

    def test_persists_across_instances(self):
        store1 = LoopStateStore(self.path)
        store1.save(self.make_state("a1"))
        store1.save(self.make_state("a2"))
        store2 = LoopStateStore(self.path)  # 模拟重启
        self.assertEqual([state.id for state in store2.pending()], ["a1", "a2"])

    def test_status_transitions(self):
        store = LoopStateStore(self.path)
        store.save(self.make_state("a1"))
        store.mark_approved("a1")
        self.assertEqual(store.get("a1").status, "approved")
        self.assertIsNotNone(store.get("a1").approved_at)
        store.complete("a1")
        self.assertEqual(store.get("a1").status, "completed")
        self.assertEqual(store.pending(), [])
        with self.assertRaises(ValueError):
            store.complete("a1")

    def test_reject(self):
        store = LoopStateStore(self.path)
        store.save(self.make_state("a1"))
        store.reject("a1")
        self.assertEqual(store.get("a1").status, "rejected")
        self.assertEqual(store.pending(), [])

    def test_ignores_foreign_format(self):
        self.path.write_text(
            json.dumps({"version": 1, "actions": []}), encoding="utf-8"
        )
        store = LoopStateStore(self.path)
        self.assertEqual(store.pending(), [])

    def test_expired_states_are_filtered(self):
        from datetime import datetime, timedelta, timezone

        old = self.make_state("old")
        old = LoopState.from_dict(
            {
                **old.to_dict(),
                "created_at": (
                    datetime.now(timezone.utc) - timedelta(hours=2)
                ).isoformat(),
            }
        )
        store1 = LoopStateStore(self.path, expire_hours=1)
        store1.save(old)
        store1.save(self.make_state("new"))
        store2 = LoopStateStore(self.path, expire_hours=1)  # 模拟重启
        self.assertEqual([state.id for state in store2.pending()], ["new"])
        with self.assertRaises(KeyError):
            store2.get("old")
        # 物理清理：文件里不再包含过期项
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual([state["id"] for state in payload["states"]], ["new"])


class RestartRecoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()
        self.tmp = tempfile.TemporaryDirectory()
        self.store = LoopStateStore(Path(self.tmp.name) / "pending_loop.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pending_state_export_requires_pause(self):
        runner = make_runner(RecordingLLM([]), registry=self.registry)
        with self.assertRaises(ValueError):
            runner.pending_state()

    def test_resume_from_state_executes_paused_tool_without_requery(self):
        # run：模型请求 echo → 权限暂停（未执行）
        llm1 = RecordingLLM([text_tool()])
        runner1 = make_runner(
            llm1,
            registry=self.registry,
            gate=ConfirmAllPermissionGate(),
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=5),
        )
        paused = runner1.run(list(PREFIX), "任务：echo hi")
        self.assertEqual(paused.stop_reason, "pending_confirmation")
        self.assertEqual(paused.tool_calls, [])

        state = runner1.pending_state(
            user_message="任务：echo hi", trace_id="trace_x"
        )
        self.assertEqual(state.tool_call.tool_name, "echo")
        self.assertIsNotNone(state.context_snapshot)
        self.assertEqual(state.current_step, 0)

        # 模拟重启：新 runner + 新 LLM（恢复不得为被暂停工具重问模型）
        llm2 = RecordingLLM([text_final("批准后完成")])
        runner2 = make_runner(
            llm2,
            registry=self.registry,
            config=LoopConfig(max_steps=5),
        )
        resumed = runner2.resume_from_state(state)
        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "批准后完成")
        self.assertEqual(len(resumed.tool_calls), 1)
        self.assertEqual(resumed.tool_calls[0]["tool_name"], "echo")
        self.assertEqual(resumed.tool_calls[0]["status"], "executed")

    def test_resume_keeps_repeat_guard_state(self):
        # 暂停现场里预置"该请求此前已执行一次"；恢复后模型再请求同一 echo
        # 应被去重拦截，不会执行第二次。
        llm1 = RecordingLLM([text_tool()])
        runner1 = make_runner(
            llm1,
            registry=self.registry,
            gate=ConfirmAllPermissionGate(),
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=5),
        )
        runner1.run(list(PREFIX), "任务：echo hi")
        data = runner1.pending_state().to_dict()
        data["repeat_seen"]["echo:{}"] = 1  # 模拟暂停前已执行过一次
        state = LoopState.from_dict(data)

        llm2 = RecordingLLM(
            [text_tool(), text_final("重复请求被拦下了。")]  # 恢复后模型又请求同一 echo
        )
        runner2 = make_runner(
            llm2,
            registry=self.registry,
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=5),
        )
        resumed = runner2.resume_from_state(state)
        self.assertEqual(resumed.stop_reason, "max_same_tool_calls")
        self.assertEqual(len(resumed.tool_calls), 1)  # echo 只执行一次

    def test_continuation_run_returns_pending_more_steps(self):
        llm = RecordingLLM(
            [
                text_tool(arguments={"text": "hi"}),
                text_tool(arguments={"text": "world"}),
                text_final("续跑完成"),
            ]
        )
        runner = make_runner(
            llm,
            registry=self.registry,
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=1, continuation_steps=2),
        )
        pending = runner.run(list(PREFIX), "任务：echo hi")
        self.assertEqual(pending.stop_reason, "pending_more_steps")
        self.assertEqual(len(pending.tool_calls), 1)  # 挂起前已执行 1 次

        resumed = runner.resume_with_continuation()
        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "续跑完成")
        self.assertEqual(len(resumed.tool_calls), 1)  # 续跑阶段又执行 1 次

    def test_continuation_disabled_keeps_loop_exhausted(self):
        llm = RecordingLLM([text_tool(), text_final("完成")])
        runner = make_runner(
            llm,
            registry=self.registry,
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=1),  # 默认 continuation_steps=0
        )
        result = runner.run(list(PREFIX), "任务：echo hi")
        self.assertEqual(result.stop_reason, "loop_exhausted")

    def test_resume_continuation_from_state_after_restart(self):
        llm1 = RecordingLLM([text_tool()])
        runner1 = make_runner(
            llm1,
            registry=self.registry,
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=1, continuation_steps=2),
        )
        pending = runner1.run(list(PREFIX), "任务：echo hi")
        self.assertEqual(pending.stop_reason, "pending_more_steps")

        state = runner1.pending_continuation_state(
            user_message="任务：echo hi", trace_id="trace_c"
        )
        self.assertEqual(state.action_type, "continuation")
        self.assertIsNone(state.tool_call)
        self.assertEqual(state.current_step, 1)
        state = LoopState.from_dict(state.to_dict())  # 序列化往返

        # 模拟重启：新 runner 从 state 恢复，模型继续决策
        llm2 = RecordingLLM([text_final("续跑完成")])
        runner2 = make_runner(
            llm2,
            registry=self.registry,
            config=LoopConfig(max_steps=1),
        )
        resumed = runner2.resume_continuation_from_state(state)
        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "续跑完成")


if __name__ == "__main__":
    unittest.main()
