import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from agent.tool_call import ToolCall
from chat import (
    handle_confirm_command,
    handle_reject_command,
    show_pending_actions,
)
from harness.pending import LoopState, LoopStateStore


class PendingCommandsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.loop_path = Path(self.tmpdir.name) / "pending_loop.json"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def loop_store(self) -> LoopStateStore:
        return LoopStateStore(self.loop_path)

    def make_loop_state(
        self,
        action_id: str = "abc123",
        *,
        tool_name: str = "file_write",
        arguments: dict | None = None,
        reason: str = "写入文件需要确认",
    ) -> LoopState:
        return LoopState(
            id=action_id,
            action_type="approval",
            status="pending",
            user_message="创建文件",
            reason=reason,
            tool_call=ToolCall(
                tool_name=tool_name,
                arguments=arguments or {"path": "a.txt"},
            ),
        )

    def test_show_pending_actions_empty(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            show_pending_actions(self.loop_store())
        self.assertIn("暂无等待确认的工具调用。", output.getvalue())

    def test_show_pending_actions_lists_action(self):
        loop_store = self.loop_store()
        state = self.make_loop_state(
            arguments={"path": "a.txt"},
            reason="写入文件需要确认",
        )
        loop_store.save(state)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            show_pending_actions(loop_store)

        text = output.getvalue()
        self.assertIn(state.id, text)
        self.assertIn("file_write", text)
        self.assertIn("写入文件需要确认", text)
        self.assertIn('"path": "a.txt"', text)

    def test_reject_requires_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            handle_reject_command("/reject", self.loop_store())
        self.assertIn("用法：/reject <id>", output.getvalue())

    def test_reject_unknown_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            handle_reject_command("/reject unknown", self.loop_store())
        self.assertIn("找不到待确认操作", output.getvalue())

    def test_reject_valid_action(self):
        loop_store = self.loop_store()
        state = self.make_loop_state()
        loop_store.save(state)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            handle_reject_command(f"/reject {state.id}", loop_store)

        self.assertIn(f"已拒绝工具调用：{state.id}", output.getvalue())
        self.assertEqual(loop_store.get(state.id).status, "rejected")

    def test_confirm_requires_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            handle_confirm_command("/confirm", self.loop_store(), None)
        self.assertIn("用法：/confirm <id>", output.getvalue())

    def test_confirm_unknown_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            handle_confirm_command(
                "/confirm unknown",
                self.loop_store(),
                None,
            )
        self.assertIn("找不到待确认操作", output.getvalue())

    def test_confirm_paused_session_resumes(self):
        import types

        from chat import _PAUSED_SESSIONS

        loop_store = self.loop_store()
        loop_store.save(LoopState(id="abc123", status="pending"))
        fake_session = types.SimpleNamespace(
            resume_after_approval=lambda *, request: types.SimpleNamespace(
                final_response="已确认执行。",
                stop_reason="final_response",
                pending_action_id=None,
            ),
            resume_with_continuation=lambda *, request: None,
        )
        _PAUSED_SESSIONS["abc123"] = fake_session
        try:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                handle_confirm_command(
                    "/confirm abc123",
                    loop_store,
                    None,
                )
        finally:
            _PAUSED_SESSIONS.pop("abc123", None)

        self.assertIn("已确认执行。", output.getvalue())
        self.assertEqual(loop_store.get("abc123").status, "completed")


if __name__ == "__main__":
    unittest.main()
