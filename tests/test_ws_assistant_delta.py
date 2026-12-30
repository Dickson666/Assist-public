"""QueueProgressSink 的 assistant_delta 转发分支测试（P2）+ 发送循环合流节流
的纯函数测试（P3）。

webapp 是仓库里唯一允许第三方依赖的子系统（fastapi）；主套件环境未必安装，
因此整类用 `skipUnless` 守卫（AGENTS.md：平台相关用例显式跳过而不是失败）。
"""

import queue
import unittest

from agent.progress import ProgressEvent

try:
    from webapp.backend.app.ws import QueueProgressSink, coalesce_pending_events

    _WS_IMPORTABLE = True
except ImportError:  # fastapi 未安装等环境差异
    _WS_IMPORTABLE = False


def delta(text: str, *, kind: str = "content", reset: bool = False, repair: int = 0):
    return {
        "type": "assistant_delta",
        "payload": {
            "text": text,
            "kind": kind,
            "reset": reset,
            "repair_attempt": repair,
        },
    }


@unittest.skipUnless(_WS_IMPORTABLE, "webapp 依赖（fastapi）未安装，跳过")
class QueueProgressSinkToolCallTest(unittest.TestCase):
    """tool_call_start / tool_call_end 晋升为专用事件（2026-10 接线）。

    发送方是 harness/events.py 的 ProgressBackfill（message 空载的结构化事件），
    前端据此渲染工具卡片：真实参数 / 完整结果 / 失败原因 / 退出码。退出码是
    命令类工具的成败判据——success=true 也可能搭配 exit_code≠0。
    """

    def test_tool_call_start_carries_real_arguments(self):
        events = queue.Queue()
        sink = QueueProgressSink(events)
        sink.emit(
            ProgressEvent(
                stage="tool_call_start",
                message="",
                detail={
                    "step": 1,
                    "tool_name": "python_run",
                    "tool_call_id": "req-1",
                    "arguments": {"command": "cd demo && python -m pytest -q"},
                },
            )
        )
        event = events.get_nowait()
        self.assertEqual(event["type"], "tool_call_start")
        self.assertEqual(event["payload"]["tool_name"], "python_run")
        self.assertEqual(
            event["payload"]["arguments"],
            {"command": "cd demo && python -m pytest -q"},
        )

    def test_tool_call_end_carries_result_and_exit_code(self):
        events = queue.Queue()
        sink = QueueProgressSink(events)
        sink.emit(
            ProgressEvent(
                stage="tool_call_end",
                message="",
                detail={
                    "step": 1,
                    "tool_name": "python_run",
                    "tool_call_id": "req-1",
                    "success": True,
                    "content": "1 passed in 0.01s",
                    "error": "",
                    "exit_code": 0,
                    "content_chars": 18,
                    "truncated": False,
                },
            )
        )
        event = events.get_nowait()
        self.assertEqual(event["type"], "tool_call_end")
        self.assertEqual(event["payload"]["content"], "1 passed in 0.01s")
        self.assertEqual(event["payload"]["exit_code"], 0)
        self.assertEqual(event["payload"]["content_chars"], 18)
        self.assertFalse(event["payload"]["truncated"])

    def test_nonzero_exit_code_reaches_frontend(self):
        # 命令跑挂：success 仍为 true，成败必须由 exit_code 表达。
        events = queue.Queue()
        sink = QueueProgressSink(events)
        sink.emit(
            ProgressEvent(
                stage="tool_call_end",
                message="",
                detail={
                    "step": 1,
                    "tool_name": "command",
                    "tool_call_id": "req-2",
                    "success": True,
                    "content": "AssertionError: boom",
                    "error": "",
                    "exit_code": 1,
                },
            )
        )
        event = events.get_nowait()
        self.assertTrue(event["payload"]["success"])
        self.assertEqual(event["payload"]["exit_code"], 1)


@unittest.skipUnless(_WS_IMPORTABLE, "webapp 依赖（fastapi）未安装，跳过")
class CoalesceToolCallEventsTest(unittest.TestCase):
    """工具卡片事件不参与合流节流：原样透传、顺序不乱。"""

    def test_tool_call_events_pass_through_in_order(self):
        start = {
            "type": "tool_call_start",
            "payload": {"tool_name": "file_read", "arguments": {"path": "a.py"}},
        }
        end = {
            "type": "tool_call_end",
            "payload": {"tool_name": "file_read", "success": True, "exit_code": 0},
        }
        delta_event = delta("读完了")
        merged = coalesce_pending_events([start, delta_event, end])
        self.assertIs(merged[0], start)
        self.assertEqual(merged[1]["payload"]["text"], "读完了")
        self.assertIs(merged[2], end)


@unittest.skipUnless(_WS_IMPORTABLE, "webapp 依赖（fastapi）未安装，跳过")
class QueueProgressSinkDeltaTest(unittest.TestCase):
    def test_assistant_delta_is_promoted_to_dedicated_event_type(self):
        events = queue.Queue()
        sink = QueueProgressSink(events)

        sink.emit(
            ProgressEvent(
                stage="assistant_delta",
                message="",
                detail={
                    "kind": "content",
                    "text": "你",
                    "reset": False,
                    "repair_attempt": 0,
                },
            )
        )

        event = events.get_nowait()
        self.assertEqual(
            event,
            {
                "type": "assistant_delta",
                "payload": {
                    "text": "你",
                    "kind": "content",
                    "reset": False,
                    "repair_attempt": 0,
                },
            },
        )

    def test_reset_delta_carries_reset_flag(self):
        events = queue.Queue()
        sink = QueueProgressSink(events)

        sink.emit(
            ProgressEvent(
                stage="assistant_delta",
                message="",
                detail={"kind": "", "text": "", "reset": True, "repair_attempt": 1},
            )
        )

        event = events.get_nowait()
        self.assertEqual(event["type"], "assistant_delta")
        self.assertTrue(event["payload"]["reset"])
        self.assertEqual(event["payload"]["repair_attempt"], 1)

    def test_other_stages_still_map_to_progress(self):
        events = queue.Queue()
        sink = QueueProgressSink(events)

        sink.emit(
            ProgressEvent(stage="llm", message="正在调用模型", detail={"step": 0})
        )

        event = events.get_nowait()
        self.assertEqual(
            event,
            {
                "type": "progress",
                "payload": {
                    "stage": "llm",
                    "message": "正在调用模型",
                    "detail": {"step": 0},
                },
            },
        )


@unittest.skipUnless(_WS_IMPORTABLE, "webapp 依赖（fastapi）未安装，跳过")
class CoalescePendingEventsTest(unittest.TestCase):
    """发送循环合流节流（P3）：只并相邻、绝不跨界，顺序是硬契约。"""

    def test_adjacent_content_deltas_merge_into_one_frame(self):
        merged = coalesce_pending_events([delta("你"), delta("好"), delta("呀")])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["type"], "assistant_delta")
        self.assertEqual(merged[0]["payload"]["text"], "你好呀")
        # 其余字段原样保留，payload 形状不变（前端零改动）。
        self.assertEqual(merged[0]["payload"]["kind"], "content")
        self.assertFalse(merged[0]["payload"]["reset"])
        self.assertEqual(merged[0]["payload"]["repair_attempt"], 0)

    def test_reset_is_never_swallowed_and_cuts_the_run(self):
        merged = coalesce_pending_events(
            [delta("废文本"), delta("", reset=True), delta("真终答")]
        )

        self.assertEqual([e["payload"]["text"] for e in merged], ["废文本", "", "真终答"])
        self.assertTrue(merged[1]["payload"]["reset"])
        # 顺序契约：reset 必须排在被作废文本之后、新文本之前。
        texts = [e["payload"]["text"] for e in merged]
        self.assertLess(texts.index("废文本"), texts.index(""))
        self.assertLess(texts.index(""), texts.index("真终答"))
        self.assertEqual([e["payload"]["text"] for e in merged], texts)

    def test_non_delta_events_pass_through_in_order(self):
        progress_event = {
            "type": "progress",
            "payload": {"stage": "tool", "message": "执行工具", "detail": {}},
        }
        merged = coalesce_pending_events(
            [delta("前"), progress_event, delta("后")]
        )

        self.assertEqual(len(merged), 3)
        self.assertIs(merged[1], progress_event)
        self.assertEqual([e["type"] for e in merged], [
            "assistant_delta",
            "progress",
            "assistant_delta",
        ])

    def test_kind_and_repair_attempt_are_merge_boundaries(self):
        merged = coalesce_pending_events(
            [
                delta("答"),
                delta("思考", kind="reasoning"),
                delta("答2", repair=1),
            ]
        )

        # 三种 kind / repair 各不相同：不跨语义边界合并。
        self.assertEqual(len(merged), 3)

    def test_terminate_event_is_never_merged_and_goes_last(self):
        done = {"type": "done", "payload": {"final_response": "终答"}}
        merged = coalesce_pending_events([delta("a"), delta("b"), done])

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["payload"]["text"], "ab")
        self.assertIs(merged[-1], done)


if __name__ == "__main__":
    unittest.main()
