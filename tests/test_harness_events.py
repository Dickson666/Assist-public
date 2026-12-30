"""harness 事件 → trace / progress 回填（M4-A）单元测试。"""

from __future__ import annotations

import unittest

from agent.progress import NoopProgressSink, ProgressEvent, ProgressSink
from agent.trace import AgentTrace
from harness.events import HarnessEventRouter, ProgressBackfill, TraceBackfill
from harness.protocol import (
    EVENT_DECISION,
    EVENT_LLM_END,
    EVENT_LLM_START,
    EVENT_PERMISSION_REQUEST,
    EVENT_TOOL_END,
    EVENT_TOOL_START,
    LoopEvent,
)


def make_trace() -> AgentTrace:
    return AgentTrace(
        trace_id="trace-1",
        timestamp="2026-09-01T00:00:00+00:00",
        user_message="任务",
        initial_message_count=3,
        selected_tools=["file_write", "shell_run"],
        config={},
    )


class CapturingSink(ProgressSink):
    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event)


class TraceBackfillTest(unittest.TestCase):
    def test_accumulates_llm_and_decision_events(self) -> None:
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_LLM_END,
                step=1,
                payload={"repair_attempt": 0, "content_length": 120},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_DECISION,
                step=1,
                payload={"repair_attempt": 0, "kind": "tool_requests", "request_count": 1},
            )
        )
        self.assertEqual(len(backfill.llm_decisions), 2)
        self.assertEqual(backfill.llm_decisions[0]["step"], 1)
        self.assertEqual(backfill.llm_decisions[0]["content_length"], 120)
        self.assertEqual(backfill.llm_decisions[1]["kind"], "tool_requests")
        self.assertEqual(backfill.llm_decisions[1]["request_count"], 1)

    def test_tool_events_merge_start_end_by_call_id(self) -> None:
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_START,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1"},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1", "success": True},
            )
        )
        self.assertEqual(len(backfill.tool_calls), 1)
        entry = backfill.tool_calls[0]
        self.assertEqual(entry["tool_name"], "file_write")
        self.assertEqual(entry["tool_call_id"], "req-1")
        self.assertTrue(entry["success"])
        self.assertIsNotNone(entry["start_ts"])
        self.assertIsNotNone(entry["end_ts"])
        self.assertLessEqual(entry["start_ts"], entry["end_ts"])

    def test_apply_to_trace_enriches_existing_tool_calls_by_request_id(self) -> None:
        trace = make_trace()
        trace.tool_calls = [
            {
                "tool_name": "file_write",
                "arguments": {"path": "a.txt"},
                "request_id": "req-1",
                "success": True,
                "status": "executed",
            }
        ]
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_START,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1"},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1", "success": True},
            )
        )
        backfill.apply_to_trace(trace)
        self.assertEqual(len(trace.tool_calls), 1)
        entry = trace.tool_calls[0]
        self.assertEqual(entry["step"], 2)
        self.assertTrue(entry["success"])
        self.assertIn("start_ts", entry)
        self.assertIn("ts", entry)
        self.assertEqual(entry["arguments"], {"path": "a.txt"})

    def test_apply_to_trace_appends_unmatched_event_entries(self) -> None:
        trace = make_trace()
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=3,
                payload={"tool_name": "shell_run", "tool_call_id": "req-9", "success": False},
            )
        )
        backfill.apply_to_trace(trace)
        self.assertEqual(len(trace.tool_calls), 1)
        self.assertEqual(trace.tool_calls[0]["tool_call_id"], "req-9")
        self.assertFalse(trace.tool_calls[0]["success"])

    def test_apply_to_trace_appends_llm_decisions(self) -> None:
        trace = make_trace()
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_DECISION,
                step=1,
                payload={"repair_attempt": 0, "kind": "final_response", "request_count": 0},
            )
        )
        backfill.apply_to_trace(trace)
        self.assertEqual(len(trace.llm_decisions), 1)
        self.assertEqual(trace.llm_decisions[0]["kind"], "final_response")

    def test_permission_requests_accumulated(self) -> None:
        backfill = TraceBackfill()
        backfill(
            LoopEvent(
                kind=EVENT_PERMISSION_REQUEST,
                step=1,
                payload={"tool_name": "file_write", "arguments": {}, "reason": "需要确认"},
            )
        )
        self.assertEqual(len(backfill.permission_requests), 1)
        self.assertEqual(backfill.permission_requests[0]["tool_name"], "file_write")
        self.assertEqual(backfill.permission_requests[0]["reason"], "需要确认")


class ProgressBackfillTest(unittest.TestCase):
    def test_maps_events_to_progress_stages(self) -> None:
        sink = CapturingSink()
        backfill = ProgressBackfill(sink)
        backfill(LoopEvent(kind=EVENT_LLM_START, step=1, payload={}))
        backfill(
            LoopEvent(
                kind=EVENT_DECISION,
                step=1,
                payload={"kind": "tool_requests", "request_count": 2},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_START,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1"},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=2,
                payload={"tool_name": "file_write", "tool_call_id": "req-1", "success": False},
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_PERMISSION_REQUEST,
                step=3,
                payload={"tool_name": "shell_run", "arguments": {}, "reason": "需要确认"},
            )
        )
        # 工具起止现在各发两条：人类可读进度行（stage=tool）+ 结构化事件
        # （stage=tool_call_start/end，message 空载）。
        self.assertEqual(len(sink.events), 7)
        self.assertEqual(sink.events[0].stage, "llm")
        self.assertEqual(sink.events[1].stage, "llm")
        self.assertEqual(sink.events[2].stage, "tool")
        self.assertEqual(sink.events[3].stage, "tool_call_start")
        self.assertEqual(sink.events[4].stage, "tool")
        self.assertIn("失败", sink.events[4].message)
        self.assertEqual(sink.events[5].stage, "tool_call_end")
        self.assertEqual(sink.events[6].stage, "permission")

    def test_structured_tool_events_carry_real_payloads(self) -> None:
        sink = CapturingSink()
        backfill = ProgressBackfill(sink)
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_START,
                step=1,
                payload={
                    "tool_name": "python_run",
                    "tool_call_id": "req-1",
                    "arguments": {"command": "echo hi"},
                },
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=1,
                payload={
                    "tool_name": "python_run",
                    "tool_call_id": "req-1",
                    "success": True,
                    "content": "完整输出原文",
                    "error": "",
                    "exit_code": 0,
                    "content_chars": 14,
                    "truncated": True,
                },
            )
        )
        start = sink.events[1]
        end = sink.events[3]
        # 结构化事件一律空 message：CLI 的按行 sink 不会打印它们。
        self.assertEqual(start.stage, "tool_call_start")
        self.assertEqual(start.message, "")
        self.assertEqual(start.detail["arguments"], {"command": "echo hi"})
        self.assertEqual(end.stage, "tool_call_end")
        self.assertEqual(end.message, "")
        self.assertEqual(end.detail["content"], "完整输出原文")
        self.assertEqual(end.detail["exit_code"], 0)
        self.assertTrue(end.detail["truncated"])
        self.assertEqual(end.detail["content_chars"], 14)

    def test_exit_code_drives_human_line_outcome(self) -> None:
        sink = CapturingSink()
        backfill = ProgressBackfill(sink)
        # 命令跑挂但 success=True：人行必须显示失败 + exit 1。
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=1,
                payload={
                    "tool_name": "python_run",
                    "tool_call_id": "req-1",
                    "success": True,
                    "exit_code": 1,
                },
            )
        )
        # 无退出码的工具：退回 success 语义。
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=2,
                payload={
                    "tool_name": "file_read",
                    "tool_call_id": "req-2",
                    "success": False,
                },
            )
        )
        backfill(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=3,
                payload={
                    "tool_name": "python_run",
                    "tool_call_id": "req-3",
                    "success": True,
                    "exit_code": 0,
                },
            )
        )
        human_lines = [e for e in sink.events if e.stage == "tool"]
        self.assertEqual(len(human_lines), 3)
        self.assertIn("失败", human_lines[0].message)
        self.assertIn("exit 1", human_lines[0].message)
        self.assertIn("失败", human_lines[1].message)
        self.assertNotIn("exit", human_lines[1].message)
        self.assertIn("完成", human_lines[2].message)
        self.assertIn("exit 0", human_lines[2].message)

    def test_none_sink_is_noop(self) -> None:
        backfill = ProgressBackfill(None)
        backfill(LoopEvent(kind=EVENT_TOOL_START, step=1, payload={}))
        backfill(LoopEvent(kind=EVENT_TOOL_END, step=1, payload={}))
        self.assertTrue(True)  # 不应抛错


class HarnessEventRouterTest(unittest.TestCase):
    def test_routes_to_both_backfills(self) -> None:
        sink = CapturingSink()
        router = HarnessEventRouter(progress_sink=sink)
        router(
            LoopEvent(
                kind=EVENT_TOOL_END,
                step=2,
                payload={
                    "tool_name": "file_write",
                    "tool_call_id": "req-1",
                    "success": True,
                    "exit_code": 0,
                },
            )
        )
        router(
            LoopEvent(
                kind=EVENT_LLM_START,
                step=1,
                payload={},
            )
        )
        self.assertEqual(len(router.trace_backfill.tool_calls), 1)
        self.assertEqual(len(router.trace_backfill.llm_decisions), 0)
        # tool_end 现在产生 tool + tool_call_end 两条 progress 事件。
        self.assertEqual(len(sink.events), 3)
        self.assertEqual(sink.events[0].stage, "tool")
        self.assertEqual(sink.events[1].stage, "tool_call_end")
        self.assertEqual(sink.events[2].stage, "llm")

    def test_apply_to_trace_through_router(self) -> None:
        router = HarnessEventRouter(progress_sink=NoopProgressSink())
        router(
            LoopEvent(
                kind=EVENT_DECISION,
                step=1,
                payload={"repair_attempt": 0, "kind": "final_response", "request_count": 0},
            )
        )
        trace = make_trace()
        router.apply_to_trace(trace)
        self.assertEqual(len(trace.llm_decisions), 1)


if __name__ == "__main__":
    unittest.main()
