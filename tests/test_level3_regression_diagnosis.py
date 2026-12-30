"""Level 3 回归脚本的"因需确认而中止"诊断。

验收口径：
非交互跑一条 `destructive` 命令时，`status`/`reason` 要能看出是**确认门禁**导致
的中止，而不是"模型没干完活"。这里只测判定与读数，不调用 LLM。

除最后一条用例（需要真实文件，无可用临时目录时自动跳过）外都不碰文件系统，
因此在受限沙箱里也能跑（见 AGENTS.md 五·验证）。
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.run_level3_regression import (
    BLOCKED_BY_CONFIRMATION,
    TaskSpec,
    _is_pending_stop_reason,
    _last_turn_stop_reason,
    _verify,
)

# 一个不存在的运行目录：`_verify` 在"挂起等确认"与"缺期望文件"两条早退路径上都
# 不需要目录真实存在（.resolve() 对不存在的路径同样成立），据此可以把这两个用例
# 写成不依赖可写临时目录。
MISSING_RUN_ROOT = Path(tempfile.gettempdir()) / "assist-does-not-exist-run-root"


def _trace_line(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


class PendingStopReasonTest(unittest.TestCase):
    def test_pending_values_are_recognized(self):
        for stop_reason in ("pending_confirmation", "pending_more_steps"):
            self.assertTrue(_is_pending_stop_reason(stop_reason), stop_reason)

    def test_other_values_are_not_pending(self):
        for stop_reason in ("", "final_response", "loop_exhausted", "cancelled"):
            self.assertFalse(_is_pending_stop_reason(stop_reason), stop_reason)


class TurnStopReasonParsingTest(unittest.TestCase):
    """`_last_turn_stop_reason`：字段判定规则（纯函数，不需要文件）。"""

    def test_takes_last_turn_record_after_watermark(self):
        lines = [
            # 水位之前的历史记录：不该被读到。
            _trace_line({"trace_id": "old", "stop_reason": "final_response"}),
            # 本次新增的 turn 级记录（带 trace_id、无 event_type）。
            _trace_line({"trace_id": "t1", "stop_reason": "loop_exhausted"}),
            # 事件级记录（带 event_type）与坏行：都要跳过，不能覆盖结论。
            _trace_line({"event_type": "tool_start", "trace_id": "t1"}),
            "{ truncated json\n",
            _trace_line({"trace_id": "t2", "stop_reason": "pending_confirmation"}),
            _trace_line({"event_type": "tool_end", "stop_reason": "final_response"}),
        ]

        self.assertEqual(_last_turn_stop_reason(lines, 1), "pending_confirmation")

    def test_no_new_lines_yields_empty(self):
        lines = [_trace_line({"trace_id": "t1", "stop_reason": "final_response"})]
        # 水位已经到底：没有新增记录 → 不知道停止原因，不能瞎猜。
        self.assertEqual(_last_turn_stop_reason(lines, 1), "")

    def test_records_without_trace_id_are_ignored(self):
        lines = [_trace_line({"stop_reason": "pending_confirmation"})]
        self.assertEqual(_last_turn_stop_reason(lines, 0), "")


class VerifyStatusTest(unittest.TestCase):
    def _task(self, **kwargs) -> TaskSpec:
        return TaskSpec(task_id="demo", prompt="hi", **kwargs)

    def test_pending_confirmation_is_reported_as_blocked_not_failed(self):
        result = _verify(
            self._task(expected_files=["out.txt"]),
            MISSING_RUN_ROOT,
            [],
            stop_reason="pending_confirmation",
        )

        self.assertEqual(result["status"], BLOCKED_BY_CONFIRMATION)
        self.assertIn("因需确认而中止（非任务失败）", result["reason"])
        self.assertIn("pending_confirmation", result["reason"])
        # 判定没有放松：挂起轮照旧不算通过。
        self.assertFalse(result["tests_pass"])
        self.assertEqual(result["stop_reason"], "pending_confirmation")

    def test_unknown_stop_reason_keeps_missing_file_diagnosis(self):
        """读不到 stop_reason 时行为与改造前一致（不误报成确认中止）。"""
        result = _verify(self._task(expected_files=["out.txt"]), MISSING_RUN_ROOT, [])

        self.assertEqual(result["status"], "failed")
        self.assertIn("缺少期望文件", result["reason"])
        self.assertEqual(result["stop_reason"], "")

    def test_expected_files_present_and_final_response_completes(self):
        """需要真实产物文件；环境不给可写临时目录时跳过（不是逻辑失败）。"""
        try:
            temp_dir = Path(tempfile.mkdtemp())
            (temp_dir / "workspace").mkdir()
            (temp_dir / "workspace" / "out.txt").write_text("ok", encoding="utf-8")
        except OSError:
            self.skipTest("本环境没有可写临时目录（受限沙箱），跳过产物齐全用例")
        self.addCleanup(shutil.rmtree, str(temp_dir), True)

        result = _verify(
            self._task(expected_files=["out.txt"]),
            temp_dir,
            [],
            stop_reason="final_response",
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["reason"], "")


if __name__ == "__main__":
    unittest.main()
