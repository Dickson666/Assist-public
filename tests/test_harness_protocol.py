"""harness 阶段 1 验收测试（内部重构记录）。

覆盖：
- 工具观测 ToolObservation 的字段与 to_message（其余消息一律是 wire dict，
  由 `harness/context.py` 的工厂产出）；
- ToolCall.request_id 默认值与 stable_request_id 确定性；
- DecisionAdapter 把 JSON 文本与 native tool calls 两类输入转成同一类
  DecisionSet 模型对象（final / tool_requests / invalid / mixed）；
- LoopEvent 最小编解码往返、LoopResult 只是控制信号。
"""

import unittest

from agent.tool_call import ToolCall, stable_request_id
from harness import DecisionAdapter
from harness.protocol import (
    DECISION_FINAL_RESPONSE,
    DECISION_INVALID,
    DECISION_MIXED,
    DECISION_TOOL_REQUESTS,
    DecisionSet,
    LoopEvent,
    LoopResult,
    ToolObservation,
)
from llm import LLMResponse


class MessageModelTest(unittest.TestCase):
    def test_tool_observation_fields_and_message(self):
        observation = ToolObservation(
            tool_call_id="call_native_1",
            tool_name="file_read",
            status="error",
            content="出错了",
            error="traceback",
            data={"exit_code": 1},
        )

        self.assertEqual(observation.role, "tool")
        self.assertEqual(
            observation.to_message(),
            {
                "role": "tool",
                "tool_call_id": "call_native_1",
                "content": "出错了",
            },
        )
        self.assertEqual(
            ToolObservation.from_dict(observation.to_dict()),
            observation,
        )


class ToolCallRequestIdTest(unittest.TestCase):
    def test_request_id_defaults_to_empty(self):
        call = ToolCall(tool_name="echo", arguments={"text": "hi"})
        self.assertEqual(call.request_id, "")

    def test_stable_request_id_is_deterministic_and_scoped(self):
        call = ToolCall(tool_name="echo", arguments={"text": "hi"})
        other_args = ToolCall(tool_name="echo", arguments={"text": "bye"})
        other_name = ToolCall(tool_name="file_read", arguments={"text": "hi"})

        first = stable_request_id(call)
        self.assertEqual(first, stable_request_id(call))
        self.assertTrue(first.startswith("call_"))
        self.assertEqual(len(first), len("call_") + 16)
        self.assertNotEqual(first, stable_request_id(other_args))
        self.assertNotEqual(first, stable_request_id(other_name))

    def test_stable_request_id_ignores_field_order_in_arguments(self):
        a = ToolCall(tool_name="run", arguments={"b": 1, "a": 2})
        b = ToolCall(tool_name="run", arguments={"a": 2, "b": 1})
        self.assertEqual(stable_request_id(a), stable_request_id(b))


class DecisionAdapterTextPathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = DecisionAdapter()

    def test_final_response_text(self):
        text = '{"type":"final_response","content":"任务完成"}'
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_FINAL_RESPONSE)
        self.assertTrue(decision.is_final)
        self.assertEqual(decision.final_response, "任务完成")
        self.assertEqual(decision.raw, text)

    def test_single_tool_request_normalizes_stable_id(self):
        text = (
            '{"type":"tool_call","tool_name":"file_read",'
            '"reason":"需要读取实现","intent":"file_read",'
            '"arguments":{"path":"src/app.py"}}'
        )
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_TOOL_REQUESTS)
        self.assertTrue(decision.is_tool_requests)
        self.assertEqual(len(decision.tool_requests), 1)
        request = decision.tool_requests[0]
        self.assertEqual(request.tool_name, "file_read")
        self.assertEqual(request.arguments, {"path": "src/app.py"})
        self.assertEqual(request.request_id, stable_request_id(request))
        # 相同输入应产出完全相同的 DecisionSet（含确定性 request_id）。
        self.assertEqual(self.adapter.from_text(text), decision)

    def test_multiple_tool_requests_keeps_order(self):
        text = (
            '{"type":"tool_call","tool_name":"file_read",'
            '"arguments":{"path":"a.py"}}\n'
            '{"type":"tool_call","tool_name":"file_write",'
            '"arguments":{"path":"a.py","content":"x"}}'
        )
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_TOOL_REQUESTS)
        self.assertEqual(
            [request.tool_name for request in decision.tool_requests],
            ["file_read", "file_write"],
        )
        self.assertTrue(
            all(request.request_id for request in decision.tool_requests)
        )

    def test_mixed_tool_and_final_is_recorded_explicitly(self):
        text = (
            '{"type":"tool_call","tool_name":"file_read",'
            '"arguments":{"path":"a.py"}}'
            '{"type":"final_response","content":"顺便收尾"}'
        )
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_MIXED)
        self.assertTrue(decision.is_mixed)
        self.assertEqual(len(decision.tool_requests), 1)
        self.assertTrue(decision.ignored_final_response)
        self.assertIn("final_response", decision.repair_reason)

    def test_invalid_protocol_kind_with_tool_intent(self):
        """type 无效但带 tool_name：仍是协议尝试，判 invalid 走修复重试。"""
        text = '{"type":"unknown_thing","tool_name":"file_read"}'
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_INVALID)
        self.assertTrue(decision.is_invalid)
        self.assertNotEqual(decision.error, "")

    def test_unknown_type_without_protocol_markers_is_final(self):
        """无协议标记的 JSON（答案里引用的配置/数据对象）按普通文本回复。

        回归（2026-10 web GUI）：模型终答里引用 JSON 片段时，旧解析把
        `{"type": "object", ...}`（JSON Schema 自带 type 键）或无 type 的
        `{"summary": ...}` 判成"协议 type 无效"，修复重试耗尽后整轮判死，
        用户收不到任何回答。
        """
        text = '{"type":"object","properties":{"path":{"type":"string"}}}'
        decision = self.adapter.from_text(text)

        self.assertEqual(decision.kind, DECISION_FINAL_RESPONSE)
        self.assertTrue(decision.is_final)
        # 终答内容是**原文**（含引用的 JSON），不是从文本里猜出来的字段。
        self.assertEqual(decision.final_response, text)
        self.assertIn("普通文本", decision.repair_reason)

    def test_malformed_json_kind_invalid(self):
        decision = self.adapter.from_text("{not valid json")

        self.assertEqual(decision.kind, DECISION_INVALID)
        self.assertNotEqual(decision.error, "")


class DecisionAdapterNativePathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = DecisionAdapter()

    def test_native_request_preserves_provider_id(self):
        native = [
            {
                "id": "call_abc123",
                "type": "function",
                "name": "file_read",
                "arguments": '{"path": "src/app.py"}',
            }
        ]
        decision = self.adapter.from_native_tool_calls(
            native,
            reasoning_content="需要读取实现",
        )

        self.assertEqual(decision.kind, DECISION_TOOL_REQUESTS)
        self.assertEqual(len(decision.tool_requests), 1)
        request = decision.tool_requests[0]
        self.assertEqual(request.request_id, "call_abc123")
        self.assertEqual(request.arguments, {"path": "src/app.py"})
        self.assertEqual(request.reason, "需要读取实现")

    def test_text_and_native_produce_same_model_object(self):
        """两种输入路径对同一逻辑调用产出同一模型对象（阶段 1 验收核心）。"""
        text = (
            '{"type":"tool_call","tool_name":"file_read",'
            '"reason":"需要读取实现","intent":"file_read",'
            '"arguments":{"path":"src/app.py"}}'
        )
        native = [
            {
                "name": "file_read",
                "arguments": '{"path": "src/app.py"}',
            }
        ]

        from_text = self.adapter.from_text(text)
        from_native = self.adapter.from_native_tool_calls(
            native,
            reasoning_content="需要读取实现",
        )

        self.assertEqual(from_text.kind, from_native.kind)
        self.assertEqual(
            from_text.tool_requests,
            from_native.tool_requests,
        )
        request = from_native.tool_requests[0]
        self.assertEqual(request.request_id, stable_request_id(request))

    def test_native_multiple_requests(self):
        native = [
            {"id": "call_1", "name": "file_read", "arguments": "{}"},
            {"id": "call_2", "name": "file_write", "arguments": "{}"},
        ]
        decision = self.adapter.from_native_tool_calls(native, None)

        self.assertEqual(decision.kind, DECISION_TOOL_REQUESTS)
        self.assertEqual(
            [request.request_id for request in decision.tool_requests],
            ["call_1", "call_2"],
        )

    def test_native_dict_arguments_accepted(self):
        decision = self.adapter.from_native_tool_calls(
            [{"name": "python_run", "arguments": {"code": "print(1)"}}],
            "执行脚本",
        )
        self.assertEqual(
            decision.tool_requests[0].arguments,
            {"code": "print(1)"},
        )

    def test_native_empty_calls_becomes_final_response(self):
        decision = self.adapter.from_native_tool_calls([], None)

        self.assertEqual(decision.kind, DECISION_FINAL_RESPONSE)
        self.assertEqual(decision.final_response, "")

    def test_from_llm_response_dispatches_native(self):
        response = LLMResponse(
            content="",
            reasoning_content="读一下",
            tool_calls=[
                {
                    "id": "call_n1",
                    "name": "file_read",
                    "arguments": '{"path": "a.py"}',
                }
            ],
        )
        decision = self.adapter.from_llm_response(response)

        self.assertEqual(decision.kind, DECISION_TOOL_REQUESTS)
        self.assertEqual(decision.tool_requests[0].request_id, "call_n1")
        self.assertEqual(decision.tool_requests[0].reason, "读一下")

    def test_from_llm_response_dispatches_text(self):
        response = LLMResponse(
            content='{"type":"final_response","content":"直接回答"}',
            tool_calls=None,
        )
        decision = self.adapter.from_llm_response(response)

        self.assertEqual(decision.kind, DECISION_FINAL_RESPONSE)
        self.assertEqual(decision.final_response, "直接回答")


class DecisionSetRoundTripTest(unittest.TestCase):
    def test_tool_requests_round_trip(self):
        request = ToolCall(
            tool_name="command",
            arguments={"command": "pytest"},
            reason="跑测试",
            intent="运行测试",
            request_id="call_x1",
        )
        decision = DecisionSet(
            kind=DECISION_TOOL_REQUESTS,
            tool_requests=(request,),
            repair_reason="",
            raw='{"type":"tool_call",...}',
        )

        self.assertEqual(DecisionSet.from_dict(decision.to_dict()), decision)

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            DecisionSet(kind="not_a_kind")


class LoopEventResultRoundTripTest(unittest.TestCase):
    def test_loop_event_round_trip(self):
        event = LoopEvent(
            kind="tool_start",
            step=2,
            payload={"tool_name": "file_read"},
        )

        self.assertEqual(
            LoopEvent.from_dict(event.to_dict()),
            event,
        )

    def test_loop_result_is_control_signal_only(self):
        """LoopResult 只带控制信号：**没有** final_response 字段（终答在消息流里）。"""
        request = ToolCall(
            tool_name="file_read",
            arguments={"path": "a.py"},
            request_id="call_1",
        )
        result = LoopResult(
            stop_reason="final_response",
            step=3,
            tool_requests=(request,),
        )

        self.assertEqual(result.tool_requests, (request,))
        self.assertEqual(result.stop_reason, "final_response")
        self.assertFalse(hasattr(result, "final_response"))

    def test_loop_result_empty_defaults(self):
        result = LoopResult()
        self.assertEqual(result.stop_reason, "")
        self.assertEqual(result.step, 0)
        # trace_id / pending_action_id 已删（从无写入点，恒为 None）；
        # 标识由调用方持有，不挂在控制信号上。
        self.assertFalse(hasattr(result, "trace_id"))
        self.assertFalse(hasattr(result, "pending_action_id"))


if __name__ == "__main__":
    unittest.main()
