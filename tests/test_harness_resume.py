import tempfile
import types
import unittest
from pathlib import Path

from agent.tool_call import ToolCall
from harness.pending import LoopState, LoopStateStore
from harness.resume import (
    PendingResumeResult,
    build_resume_request,
    complete_pending,
    resume_pending,
)


class _FakeSession:
    """记录调用形态的门面替身：四个 resume 方法与状态机断言都靠它。"""

    def __init__(self, *, name: str, pending_action_id=None, store=None, action_id=""):
        self.name = name
        self.calls: list[tuple[str, dict]] = []
        self._pending_action_id = pending_action_id
        self._store = store
        self._action_id = action_id
        self.status_seen_during_resume = None

    def _record(self, method: str, request) -> types.SimpleNamespace:
        if self._store is not None:
            # 语义 1：续跑**之前**状态就已推进到 approved。
            self.status_seen_during_resume = self._store.get(
                self._action_id
            ).status
        self.calls.append(
            (method, {"message": request.message, "agent_task": request.agent_task})
        )
        return types.SimpleNamespace(
            final_response=f"{self.name}:{method}",
            stop_reason="final_response",
            pending_action_id=self._pending_action_id,
        )

    def resume_after_approval(self, *, request):
        return self._record("resume_after_approval", request)

    def resume_with_continuation(self, *, request):
        return self._record("resume_with_continuation", request)

    def resume_from_state(self, state, *, request):
        return self._record("resume_from_state", request)

    def resume_continuation_from_state(self, state, *, request):
        return self._record("resume_continuation_from_state", request)


class ResumePendingTest(unittest.TestCase):
    """`/confirm` 的四象限恢复状态机（2026-11 收口到 harness/resume.py）。

    此前 CLI 的 `/confirm` 与 webapp 的 `/confirm` 端点各写一份，而 webapp 那条
    路径没有任何测试 —— 收口时补上了这一组。
    """

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmpdir.name) / "pending_loop.json"
        self.store = LoopStateStore(self.path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _state(self, action_id="abc123", *, action_type="approval") -> LoopState:
        state = LoopState(
            id=action_id,
            action_type=action_type,
            status="pending",
            user_message="创建文件",
            tool_call=(
                ToolCall(tool_name="file_write", arguments={"path": "a.txt"})
                if action_type == "approval"
                else None
            ),
        )
        self.store.save(state)
        return state

    # ---- 四象限 ---------------------------------------------------------

    def test_approval_in_process_uses_same_runner(self):
        self._state("a1")
        paused = _FakeSession(name="paused", store=self.store, action_id="a1")
        result = resume_pending(
            self.store,
            "a1",
            paused_session=paused,
            fresh_session_factory=lambda: self.fail("进程内命中时不该重建门面"),
        )
        self.assertEqual([name for name, _ in paused.calls], ["resume_after_approval"])
        self.assertEqual(result.context.final_response, "paused:resume_after_approval")
        # 返回的 session 必须是真正跑出这一轮的那个（挂起再登记时要用它）。
        self.assertIs(result.session, paused)

    def test_approval_from_state_rebuilds_session(self):
        state = self._state("a2")
        fresh = _FakeSession(name="fresh", store=self.store, action_id="a2")
        result = resume_pending(
            self.store,
            "a2",
            paused_session=None,
            fresh_session_factory=lambda: fresh,
        )
        self.assertEqual([name for name, _ in fresh.calls], ["resume_from_state"])
        self.assertIs(result.session, fresh)
        # 恢复轮不重新装配 prompt：message / agent_task 都取快照里的原始用户消息。
        self.assertEqual(
            fresh.calls[0][1],
            {"message": state.user_message, "agent_task": state.user_message},
        )

    def test_continuation_in_process_adds_steps(self):
        self._state("c1", action_type="continuation")
        paused = _FakeSession(name="paused", store=self.store, action_id="c1")
        result = resume_pending(
            self.store, "c1", paused_session=paused
        )
        self.assertEqual(
            [name for name, _ in paused.calls], ["resume_with_continuation"]
        )
        self.assertIs(result.session, paused)

    def test_continuation_from_state_rebuilds_session(self):
        self._state("c2", action_type="continuation")
        fresh = _FakeSession(name="fresh", store=self.store, action_id="c2")
        result = resume_pending(
            self.store, "c2", fresh_session_factory=lambda: fresh
        )
        self.assertEqual(
            [name for name, _ in fresh.calls],
            ["resume_continuation_from_state"],
        )
        self.assertIs(result.session, fresh)

    # ---- 状态机与异常 ---------------------------------------------------

    def test_mark_approved_happens_before_resume(self):
        self._state("m1")
        paused = _FakeSession(name="paused", store=self.store, action_id="m1")
        resume_pending(self.store, "m1", paused_session=paused)
        self.assertEqual(paused.status_seen_during_resume, "approved")

    def test_unknown_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            resume_pending(self.store, "nope", paused_session=_FakeSession(name="x"))

    def test_no_scene_and_no_factory_raises_value_error(self):
        self._state("n1")
        with self.assertRaises(ValueError):
            resume_pending(self.store, "n1")

    def test_complete_pending_marks_completed_when_finished(self):
        self._state("f1")
        paused = _FakeSession(name="paused", store=self.store, action_id="f1")
        result = resume_pending(self.store, "f1", paused_session=paused)
        self.assertTrue(complete_pending(self.store, "f1", result))
        self.assertEqual(self.store.get("f1").status, "completed")

    def test_complete_pending_keeps_approved_when_pending_again(self):
        """确认一次只放行一个请求：又挂起时不 completed（要再确认一轮）。"""
        self._state("p1")
        paused = _FakeSession(
            name="paused", pending_action_id="new999", store=self.store, action_id="p1"
        )
        result = resume_pending(self.store, "p1", paused_session=paused)
        self.assertFalse(complete_pending(self.store, "p1", result))
        self.assertEqual(self.store.get("p1").status, "approved")
        self.assertEqual(result.context.pending_action_id, "new999")

    def test_complete_pending_tolerates_already_terminal_state(self):
        """状态已被推到终态时补 complete 不算错（返回 True）。"""
        self._state("t1")
        paused = _FakeSession(name="paused", store=self.store, action_id="t1")
        result = resume_pending(self.store, "t1", paused_session=paused)
        self.store.complete("t1")
        self.assertTrue(complete_pending(self.store, "t1", result))


class BuildResumeRequestTest(unittest.TestCase):
    def test_message_and_agent_task_follow_user_message(self):
        state = LoopState(id="r1", status="pending", user_message="把 a 改成 b")
        request = build_resume_request(state)
        self.assertEqual(request.message, "把 a 改成 b")
        self.assertEqual(request.agent_task, "把 a 改成 b")

    def test_empty_user_message_becomes_none_agent_task(self):
        state = LoopState(id="r2", status="pending", user_message="")
        request = build_resume_request(state)
        self.assertEqual(request.message, "")
        self.assertIsNone(request.agent_task)


class PendingResumeResultTest(unittest.TestCase):
    def test_is_frozen_value_object(self):
        result = PendingResumeResult(context=object(), session=object())
        with self.assertRaises(Exception):
            result.session = object()


if __name__ == "__main__":
    unittest.main()
