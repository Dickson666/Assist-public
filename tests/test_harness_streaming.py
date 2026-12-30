"""P1 流式接线测试：CostTrackingLLM 记账、适配层分派、LoopEngine delta 通道、
ProgressBackfill 映射、runner/session 开关联通。

核心回归点：
- 流式调用必须产生 cost 事件（防 CostTrackingLLM.__getattr__ 透传绕过记账）；
- llm_delta 只进 event_sink、**不进事件表**（LoopRun 体积与 event_log_pos 语义）；
- 开关关闭 / 后端不支持流式时，行为与从前完全一致（回退 respond）；
- 修复重试前发 reset 增量，让消费端清空半截文本。
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agent.progress import CliProgressSink, ProgressEvent
from cost import ConversationTraceLogger, CostTracker, CostTrackingLLM
from harness import HarnessContext, LoopConfig, LoopEngine, ToolOutcome, user_message
from harness.context import final_assistant_text
from harness.adapters import LLMChatBackend
from harness.broker import ToolExecutor
from harness.events import ProgressBackfill, TraceBackfill
from harness.protocol import (
    EVENT_LLM_DELTA,
    EVENT_LLM_END,
    EVENT_LLM_START,
    LoopEvent,
)
from harness.runner import HarnessRunner
from harness.session import HarnessSession
from llm import BaseLLM, LLMRequestError, LLMResponse
from llm.streaming import (
    DELTA_CONTENT,
    DELTA_FINISHED,
    DELTA_REASONING,
    DELTA_TOOL_CALL,
    LLMStreamDelta,
)


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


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


class StreamingFakeModel:
    """同时实现 respond 与 respond_streaming 的假后端。

    turns：每次调用弹出一项 (deltas, response)；respond 与 respond_streaming
    共用同一份序列，以便用 plain_calls / stream_calls 断言实际走了哪条路径。
    """

    def __init__(self, turns):
        self.turns = list(turns)
        self.plain_calls = 0
        self.stream_calls = 0

    def _next(self):
        if not self.turns:
            raise AssertionError("StreamingFakeModel 没有更多回合。")
        return self.turns.pop(0)

    def respond(self, messages, tool_specs=None):
        self.plain_calls += 1
        _deltas, response = self._next()
        return response

    def respond_streaming(self, messages, tool_specs=None, *, on_delta=None):
        self.stream_calls += 1
        deltas, response = self._next()
        if on_delta is not None:
            for delta in deltas:
                on_delta(delta)
        return response


class PlainFakeModel:
    """只有 respond 的假后端：验证引擎的能力探测回退。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.plain_calls = 0

    def respond(self, messages, tool_specs=None):
        self.plain_calls += 1
        return self.responses.pop(0)


class FakeExecutor(ToolExecutor):
    def __init__(self):
        self.invoked = []

    def invoke(self, tool_name, arguments):
        self.invoked.append((tool_name, arguments))
        return ToolOutcome(success=True, content=f"{tool_name} 输出 ok")


def make_engine(model, *, streaming_enabled, sink=None, **kwargs):
    return LoopEngine(
        model=model,
        executor=FakeExecutor(),
        event_sink=sink,
        streaming_enabled=streaming_enabled,
        **kwargs,
    )


class LoopEngineStreamingTest(unittest.TestCase):
    def test_streaming_deltas_go_to_sink_only(self):
        deltas = [
            LLMStreamDelta(kind=DELTA_CONTENT, text="你"),
            LLMStreamDelta(kind=DELTA_CONTENT, text="好"),
            LLMStreamDelta(kind=DELTA_FINISHED, finish_reason="stop"),
        ]
        model = StreamingFakeModel([(deltas, text_final("你好"))])
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)
        context = HarnessContext(stable_prefix=[user_message("hi")])

        loop_run = engine.run(context)

        self.assertEqual(loop_run.result.stop_reason, "final_response")
        self.assertEqual(final_assistant_text(context.ephemeral_tail), "你好")
        # delta 只进 sink：3 条增量按序到达，payload 携带 kind/text。
        delta_events = [e for e in sink if e.kind == EVENT_LLM_DELTA]
        self.assertEqual(
            [(e.payload["kind"], e.payload["text"]) for e in delta_events],
            [("content", "你"), ("content", "好"), ("finished", "")],
        )
        self.assertEqual(delta_events[-1].payload["finish_reason"], "stop")
        # delta 不进事件表：LoopRun.events 与 event_log_pos 都不含增量。
        self.assertNotIn(EVENT_LLM_DELTA, [e.kind for e in loop_run.events])
        self.assertEqual(engine.event_log_pos, len(loop_run.events))
        # 阶段级事件不受影响：llm_start / llm_end / decision 仍按序落表。
        self.assertEqual(
            [e.kind for e in loop_run.events],
            [EVENT_LLM_START, EVENT_LLM_END, "decision"],
        )

    def test_repair_retry_emits_reset_before_second_attempt(self):
        bad = LLMResponse(content="{not valid json")
        first_deltas = [LLMStreamDelta(kind=DELTA_CONTENT, text="半截")]
        model = StreamingFakeModel([(first_deltas, bad), ([], text_final("修复后"))])
        sink = []
        engine = make_engine(
            model,
            streaming_enabled=True,
            sink=sink.append,
            config=LoopConfig(max_json_repair_retries=1),
        )

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(final_assistant_text(context.ephemeral_tail), "修复后")
        resets = [
            e
            for e in sink
            if e.kind == EVENT_LLM_DELTA and e.payload.get("reset")
        ]
        self.assertEqual(len(resets), 1)
        # reset 发生在失败尝试的决策点（P2 收敛后唯一回撤位置），payload 里
        # 的 repair_attempt 标注**失败那轮**的 0，且早于第二次 llm_start
        # （消费端先清空半截文本，再收到新一轮增量）。
        self.assertEqual(resets[0].payload["repair_attempt"], 0)
        reset_pos = sink.index(resets[0])
        start_positions = [
            i for i, e in enumerate(sink) if e.kind == EVENT_LLM_START
        ]
        self.assertEqual(len(start_positions), 2)
        self.assertLess(reset_pos, start_positions[1])
        # delta 与 reset 都不进事件表。
        self.assertNotIn(EVENT_LLM_DELTA, [e.kind for e in loop_run.events])

    def test_nonfinal_decision_resets_streamed_text(self):
        # native 工具轮：模型先流出一段文本、决策却是调工具——解析层会忽略
        # content，这段"废文本"必须在工具执行前被 reset 回撤。
        deltas = [LLMStreamDelta(kind=DELTA_CONTENT, text="我打算先读文件")]
        model = StreamingFakeModel(
            [(deltas, native_tool("call_1")), ([], text_final("done"))]
        )
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(loop_run.result.stop_reason, "final_response")
        resets = [
            e
            for e in sink
            if e.kind == EVENT_LLM_DELTA and e.payload.get("reset")
        ]
        self.assertEqual(len(resets), 1)
        # reset 在 decision 事件之后、tool_start 之前：消费端先得知决策再清屏。
        sink_kinds = [e.kind for e in sink]
        self.assertLess(sink_kinds.index("decision"), sink.index(resets[0]))
        self.assertLess(sink.index(resets[0]), sink_kinds.index("tool_start"))

    def test_mixed_decision_resets_streamed_text(self):
        # 文本协议混合输出：tool_call 与被忽略的 final_response 同现 → kind=mixed，
        # 同样必须回撤。
        mixed_payload = (
            '{"type": "tool_call", "tool_name": "file_read", "arguments": {}}\n'
            '{"type": "final_response", "content": "被忽略的文本"}'
        )
        deltas = [LLMStreamDelta(kind=DELTA_CONTENT, text="被忽略的文本")]
        model = StreamingFakeModel(
            [(deltas, LLMResponse(content=mixed_payload)), ([], text_final("done"))]
        )
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(final_assistant_text(context.ephemeral_tail), "done")
        resets = [
            e
            for e in sink
            if e.kind == EVENT_LLM_DELTA and e.payload.get("reset")
        ]
        self.assertEqual(len(resets), 1)

    def test_final_decision_keeps_streamed_text(self):
        # 终答：不 reset（done 事件会用同一份 final_response 做权威替换）。
        deltas = [LLMStreamDelta(kind=DELTA_CONTENT, text="终答文本")]
        model = StreamingFakeModel([(deltas, text_final("终答文本"))])
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(loop_run.result.stop_reason, "final_response")
        self.assertFalse(
            any(
                e.kind == EVENT_LLM_DELTA and e.payload.get("reset")
                for e in sink
            )
        )

    def test_reasoning_deltas_reach_sink_with_their_kind(self):
        # 思考流（P3）：reasoning 增量与 content 增量同路，kind 必须原样到达
        # 消费端（前端据此把思考与终答分块展示），且同样不落事件表。
        deltas = [
            LLMStreamDelta(kind=DELTA_REASONING, text="先想"),
            LLMStreamDelta(kind=DELTA_REASONING, text="再想"),
            LLMStreamDelta(kind=DELTA_CONTENT, text="答案"),
            LLMStreamDelta(kind=DELTA_FINISHED, finish_reason="stop"),
        ]
        model = StreamingFakeModel([(deltas, text_final("答案"))])
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        delta_events = [e for e in sink if e.kind == EVENT_LLM_DELTA]
        self.assertEqual(
            [(e.payload["kind"], e.payload["text"]) for e in delta_events],
            [
                ("reasoning", "先想"),
                ("reasoning", "再想"),
                ("content", "答案"),
                ("finished", ""),
            ],
        )
        self.assertEqual(final_assistant_text(context.ephemeral_tail), "答案")
        self.assertNotIn(EVENT_LLM_DELTA, [e.kind for e in loop_run.events])

    def test_disabled_flag_uses_plain_respond(self):
        model = StreamingFakeModel([([], text_final("ok"))])
        sink = []
        engine = make_engine(model, streaming_enabled=False, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(final_assistant_text(context.ephemeral_tail), "ok")
        self.assertEqual(model.plain_calls, 1)
        self.assertEqual(model.stream_calls, 0)
        self.assertFalse(any(e.kind == EVENT_LLM_DELTA for e in sink))

    def test_backend_without_streaming_falls_back_to_respond(self):
        model = PlainFakeModel([text_final("回退路径")])
        sink = []
        engine = make_engine(model, streaming_enabled=True, sink=sink.append)

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        self.assertEqual(final_assistant_text(context.ephemeral_tail), "回退路径")
        self.assertEqual(model.plain_calls, 1)
        self.assertFalse(any(e.kind == EVENT_LLM_DELTA for e in sink))

    def test_streaming_tool_call_flow_executes_tool(self):
        deltas = [
            LLMStreamDelta(
                kind=DELTA_TOOL_CALL,
                tool_index=0,
                tool_id="call_1",
                tool_name="file_read",
                tool_arguments="{}",
            )
        ]
        model = StreamingFakeModel(
            [(deltas, native_tool("call_1")), ([], text_final("done"))]
        )
        executor = FakeExecutor()
        sink = []
        engine = LoopEngine(
            model=model,
            executor=executor,
            event_sink=sink.append,
            streaming_enabled=True,
        )

        context = HarnessContext(stable_prefix=[user_message("hi")])
        loop_run = engine.run(context)

        # 工具被执行、循环继续到终答（一条 tool_call 恰好一条 tool 响应的
        # 既有不变量不受流式影响）。
        self.assertEqual(loop_run.result.stop_reason, "final_response")
        self.assertEqual(final_assistant_text(context.ephemeral_tail), "done")
        self.assertEqual(executor.invoked, [("file_read", {})])


class LLMChatBackendStreamingTest(unittest.TestCase):
    def _spec(self):
        return [
            {
                "name": "file_read",
                "description": "读文件",
                "parameters": {"type": "object", "properties": {}},
            }
        ]

    def test_dispatches_streaming_with_native_tools(self):
        inner = RecordingStreamingLLM()
        backend = LLMChatBackend(inner)

        backend.respond_streaming(
            [{"role": "user", "content": "x"}], self._spec()
        )

        self.assertEqual(inner.stream_calls, 1)
        self.assertEqual(inner.metadata_calls, 0)
        self.assertEqual(
            inner.tools_seen,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "file_read",
                        "description": "读文件",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )

    def test_empty_specs_dispatch_streaming_without_tools(self):
        inner = RecordingStreamingLLM()
        backend = LLMChatBackend(inner)

        backend.respond_streaming([{"role": "user", "content": "x"}], [])

        self.assertEqual(inner.stream_calls, 1)
        self.assertIsNone(inner.tools_seen)

    def test_deltas_pass_through_to_llm(self):
        inner = RecordingStreamingLLM()
        backend = LLMChatBackend(inner)
        deltas = []

        backend.respond_streaming(
            [{"role": "user", "content": "x"}], None, on_delta=deltas.append
        )

        self.assertEqual([d.text for d in deltas], ["透传增量"])

    def test_llm_without_chat_streaming_falls_back_to_respond(self):
        inner = DuckLLMWithoutStreaming()
        backend = LLMChatBackend(inner)
        deltas = []

        response = backend.respond_streaming(
            [{"role": "user", "content": "x"}], [], on_delta=deltas.append
        )

        self.assertEqual(response.content, "整包回退")
        self.assertEqual(deltas, [])
        self.assertEqual(inner.metadata_calls, 1)


class RecordingStreamingLLM(BaseLLM):
    """记录 chat_streaming 收到什么的假客户端（BaseLLM 形状）。"""

    def __init__(self):
        self.stream_calls = 0
        self.metadata_calls = 0
        self.tools_seen = "未调用"

    def chat(self, messages):
        return "x"

    def chat_with_metadata(self, messages):
        self.metadata_calls += 1
        return LLMResponse(content="meta")

    def chat_streaming(self, messages, *, tools=None, on_delta=None):
        self.stream_calls += 1
        self.tools_seen = tools
        if on_delta is not None:
            on_delta(LLMStreamDelta(kind=DELTA_CONTENT, text="透传增量"))
        return LLMResponse(content="聚合回复")


class DuckLLMWithoutStreaming:
    """没有 chat_streaming 入口的鸭子类型客户端：验证适配层兜底。"""

    def __init__(self):
        self.metadata_calls = 0

    def chat_with_tools(self, messages, tools):
        raise AssertionError("不应走到非流式 tools 路径。")

    def chat_with_metadata(self, messages):
        self.metadata_calls += 1
        return LLMResponse(content="整包回退")


class StreamingInnerLLM(BaseLLM):
    """带流式入口的假客户端：返回带 usage 的聚合响应。"""

    def __init__(self, error: Exception | None = None):
        self.error = error

    def chat(self, messages):
        return "聚合回复"

    def chat_streaming(self, messages, *, tools=None, on_delta=None):
        if on_delta is not None:
            on_delta(LLMStreamDelta(kind=DELTA_CONTENT, text="聚合回复"))
        if self.error is not None:
            raise self.error
        return LLMResponse(
            content="聚合回复",
            usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            model="real-model",
        )


class CostTrackingStreamingTest(unittest.TestCase):
    """防回归核心：流式调用绝不能绕过记账（__getattr__ 透传陷阱）。"""

    def test_streaming_call_records_cost_and_conversation_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            conv_logger = ConversationTraceLogger(
                str(Path(temp_dir) / "conv.jsonl")
            )
            llm = CostTrackingLLM(
                StreamingInnerLLM(),
                provider="deepseek",
                model="test-model",
                tracker=tracker,
                conversation_logger=conv_logger,
            )
            deltas = []

            response = llm.chat_streaming(
                [{"role": "user", "content": "hi"}], on_delta=deltas.append
            )

            self.assertEqual(response.content, "聚合回复")
            self.assertEqual([d.text for d in deltas], ["聚合回复"])
            # 恰好一条成本事件，usage 取自流末 chunk（total_tokens=5）。
            self.assertEqual(len(tracker.events), 1)
            self.assertEqual(tracker.events[0].total_tokens, 5)
            self.assertEqual(tracker.events[0].model, "real-model")
            # 恰好一条 conversation 记录。
            self.assertEqual(len(conv_logger.events), 1)
            self.assertEqual(conv_logger.events[0].response_content, "聚合回复")

    def test_streaming_failure_logs_conversation_and_reraises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            conv_logger = ConversationTraceLogger(
                str(Path(temp_dir) / "conv.jsonl")
            )
            llm = CostTrackingLLM(
                StreamingInnerLLM(error=LLMRequestError("流断了")),
                provider="deepseek",
                model="test-model",
                tracker=tracker,
                conversation_logger=conv_logger,
            )

            with self.assertRaises(LLMRequestError):
                llm.chat_streaming([{"role": "user", "content": "hi"}])

            # 失败路径：无成本事件（无 usage 无从计价），但 conversation 留痕。
            self.assertEqual(len(tracker.events), 0)
            self.assertEqual(len(conv_logger.events), 1)
            self.assertIn("流断了", conv_logger.events[0].error or "")


class _ListSink:
    """ProgressSink 协议的最小实现：把事件收进列表供断言。"""

    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


class ProgressBackfillDeltaTest(unittest.TestCase):
    def test_delta_event_maps_to_assistant_delta_stage(self):
        sink = _ListSink()
        backfill = ProgressBackfill(sink)

        backfill(
            LoopEvent(
                kind=EVENT_LLM_DELTA,
                step=2,
                payload={"kind": "content", "text": "你", "repair_attempt": 0},
            )
        )

        self.assertEqual(len(sink.events), 1)
        event = sink.events[0]
        self.assertIsInstance(event, ProgressEvent)
        self.assertEqual(event.stage, "assistant_delta")
        # 逐 token 文本不是进度行：message 留空，内容只走 detail。
        self.assertEqual(event.message, "")
        self.assertEqual(event.detail["text"], "你")
        self.assertEqual(event.detail["kind"], "content")
        self.assertFalse(event.detail["reset"])

    def test_reset_delta_carries_reset_flag(self):
        sink = _ListSink()
        backfill = ProgressBackfill(sink)

        backfill(
            LoopEvent(
                kind=EVENT_LLM_DELTA,
                step=0,
                payload={"reset": True, "repair_attempt": 1},
            )
        )

        self.assertTrue(sink.events[0].detail["reset"])
        self.assertEqual(sink.events[0].detail["repair_attempt"], 1)

    def test_trace_backfill_ignores_delta(self):
        backfill = TraceBackfill()

        backfill(
            LoopEvent(
                kind=EVENT_LLM_DELTA,
                step=0,
                payload={"kind": "content", "text": "x"},
            )
        )

        # delta 不进 trace：trace 记决策不记 token。
        self.assertEqual(backfill.llm_decisions, [])
        self.assertEqual(backfill.tool_calls, [])


class CliProgressSinkDeltaTest(unittest.TestCase):
    """防回归（P3）：逐 token 增量不得把 CLI 的 stderr 刷成一片空行。

    背景：`ProgressBackfill` 刻意让 delta 事件不带 message（它是数据不是进度行），
    而 `CliProgressSink` 原先无条件打印 `[stage] message`——开着流式用 CLI 就会
    每来一条增量打一行 `[assistant_delta] `。CLI 不消费增量（打字机按设计不做），
    因此 message 为空的事件应当被跳过。
    """

    def _capture(self, event) -> str:
        buffer = io.StringIO()
        with contextlib.redirect_stderr(buffer):
            CliProgressSink().emit(event)
        return buffer.getvalue()

    def test_message_less_delta_is_not_printed(self):
        output = self._capture(
            ProgressEvent(
                stage="assistant_delta",
                message="",
                detail={"kind": "content", "text": "你"},
            )
        )

        self.assertEqual(output, "")

    def test_reset_delta_is_not_printed_either(self):
        output = self._capture(
            ProgressEvent(
                stage="assistant_delta",
                message="",
                detail={"reset": True, "repair_attempt": 0},
            )
        )

        self.assertEqual(output, "")

    def test_normal_progress_line_still_prints(self):
        output = self._capture(
            ProgressEvent(stage="llm", message="正在调用模型", detail={"step": 0})
        )

        self.assertEqual(output, "[llm] 正在调用模型\n")


class StreamingFlagThreadingTest(unittest.TestCase):
    """开关联通：session → runner → engine 的构造参数链路。"""

    def test_runner_passes_flag_to_engine(self):
        registry = _MinimalRegistry()
        runner = HarnessRunner(
            llm_client=RecordingStreamingLLM(),
            tool_registry=registry,
            streaming_enabled=True,
        )

        engine = runner._resolved_engine

        self.assertTrue(engine._streaming_enabled)

    def test_runner_default_is_disabled(self):
        registry = _MinimalRegistry()
        runner = HarnessRunner(
            llm_client=RecordingStreamingLLM(),
            tool_registry=registry,
        )

        engine = runner._resolved_engine

        self.assertFalse(engine._streaming_enabled)

    def test_session_passes_flag_to_runner(self):
        session = HarnessSession(
            llm_client=RecordingStreamingLLM(),
            tool_registry=_MinimalRegistry(),
            prompt_assembler=_PassthroughAssembler(),
            streaming_enabled=True,
        )

        runner = session._build_runner(
            [], _NullEventRouter()
        )

        self.assertTrue(runner._streaming_enabled)


class _MinimalRegistry:
    """HarnessedRunner 构造期只做惰性探测，最小鸭子注册表即可。"""

    def specs_for_names(self, names):
        return []

    def list_all(self):
        return []


class _PassthroughAssembler:
    def assemble(self, parts):
        return [{"role": "user", "content": parts.user_message}]


class _NullEventRouter:
    def __call__(self, event):
        pass

    def apply_to_trace(self, trace):
        pass


if __name__ == "__main__":
    unittest.main()
