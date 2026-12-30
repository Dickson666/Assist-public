"""仍属活模块的旧 agent 单测（M4 自 test_agent_runner.py 迁移保留）。

旧 AgentRunner 循环语义已下线；以下用例只覆盖仍然存活的模块：
agent.tool_call（native 决策解析 / JSON 协议解析）、agent.trace
（AgentTraceLogger 错误事件）、agent.error_format（用户可见错误格式化）。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent import (
    AgentErrorEvent,
    AgentErrorType,
    AgentTraceLogger,
    format_user_error,
)
from agent.tool_call import decision_from_native_tool_calls, parse_tool_decision


class NativeToolDecisionTest(unittest.TestCase):
    def test_decision_from_native_tool_calls(self):
        decision = decision_from_native_tool_calls(
            [
                {
                    "name": "file_read",
                    "arguments": '{"path": "src/app.py"}',
                }
            ],
            "需要读取实现",
        )

        self.assertEqual(decision.type, "tool_call")
        self.assertEqual(decision.tool_calls[0].tool_name, "file_read")
        self.assertEqual(
            decision.tool_calls[0].arguments,
            {"path": "src/app.py"},
        )
        self.assertEqual(decision.tool_calls[0].reason, "需要读取实现")

    def test_decision_from_native_tool_calls_accepts_dict_arguments(self):
        decision = decision_from_native_tool_calls(
            [
                {
                    "name": "python_run",
                    "arguments": {"code": "print(1)"},
                }
            ],
            "执行脚本",
        )

        self.assertEqual(decision.type, "tool_call")
        self.assertEqual(
            decision.tool_calls[0].arguments,
            {"code": "print(1)"},
        )

    def test_decision_from_native_tool_calls_invalid_json_falls_back_to_empty(self):
        decision = decision_from_native_tool_calls(
            [
                {
                    "name": "file_read",
                    "arguments": "{not valid json",
                }
            ],
            None,
        )

        self.assertEqual(decision.type, "tool_call")
        self.assertEqual(decision.tool_calls[0].arguments, {})

    def test_decision_from_native_tool_calls_empty_returns_final_response(self):
        decision = decision_from_native_tool_calls([], None)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, "")

    def test_tool_call_parser_lifts_nested_arguments_reason(self):
        decision = parse_tool_decision(
            json.dumps(
                {
                    "type": "tool_call",
                    "tool_name": "echo",
                    "intent": "回显文本",
                    "arguments": {"text": "hello", "reason": "错误嵌套的原因"},
                },
                ensure_ascii=False,
            )
        )

        self.assertEqual(decision.type, "tool_call")
        self.assertEqual(decision.tool_call.reason, "错误嵌套的原因")
        self.assertEqual(decision.tool_call.arguments, {"text": "hello"})
        self.assertIn("arguments.reason", decision.repair_reason)


class TextProtocolLeniencyTest(unittest.TestCase):
    """终答宽容解析（2026-10 web GUI"终答被判协议错误"死法回归）。

    模型已完成工作、尝试给出最终回复时，以下形态此前会被判
    invalid_tool_decision（"工具协议 type 无效"/"没有找到可执行的…"），
    修复重试耗尽后整轮判死、用户收不到任何回答。现在这些形态一律按
    "模型直接说话"降级为 final_response，原文原样输出。
    """

    def test_typeless_json_object_is_final(self):
        text = '{"summary": "决策树与行为日志已实现，33 个测试全部通过"}'
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, text)
        self.assertIn("普通文本", decision.repair_reason)

    def test_json_schema_quote_in_answer_is_final(self):
        # JSON Schema 自带 "type" 键，且值不在协议词汇表里——答案不是协议尝试。
        text = '{"type": "object", "properties": {"path": {"type": "string"}}}'
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, text)

    def test_prose_with_embedded_json_is_final(self):
        text = (
            "任务已完成。最终配置如下：\n\n"
            '```json\n{"host": "127.0.0.1", "port": 8080}\n```\n\n'
            "如需调整端口请告诉我。"
        )
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        # 终答保留**完整原文**（含解释文字），不是只留 JSON 片段。
        self.assertEqual(decision.content, text)

    def test_answer_with_multiple_plain_json_blocks_is_final(self):
        text = (
            '对比结果：{"before": 100} 与 {"after": 42}，已优化完成。'
        )
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, text)

    def test_unknown_type_with_tool_name_stays_invalid(self):
        # 带 tool_name 的无效 type 仍是协议尝试：走修复重试，不降级为终答。
        decision = parse_tool_decision(
            '{"type": "tool_cal", "tool_name": "file_read"}'
        )

        self.assertEqual(decision.type, "invalid_tool_decision")
        self.assertIn("type 无效", decision.error)

    def test_tool_call_missing_tool_name_is_invalid(self):
        # 与多对象分支对齐：缺 tool_name 判 invalid（此前单对象路径漏检，
        # 空 tool_name 一路漏到执行层报误导性的"找不到工具："）。
        decision = parse_tool_decision(
            '{"type": "tool_call", "arguments": {"path": "a.py"}}'
        )

        self.assertEqual(decision.type, "invalid_tool_decision")
        self.assertIn("缺少 tool_name", decision.error)

    def test_final_response_missing_content_uses_alias_key(self):
        decision = parse_tool_decision(
            '{"type": "final_response", "message": "任务完成，全部通过"}'
        )

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, "任务完成，全部通过")
        self.assertIn("message", decision.repair_reason)

    def test_final_response_with_content_ignores_alias_keys(self):
        decision = parse_tool_decision(
            '{"type": "final_response", "content": "正文", "message": "别名"}'
        )

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, "正文")
        self.assertNotIn("别名", decision.content)

    def test_multiple_plain_objects_among_final_use_first_final(self):
        text = (
            '{"type": "final_response", "content": "结论"}\n'
            '{"detail": "补充说明"}'
        )
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, "结论")
        # 非协议对象被忽略并记录，不改变"取第一个 final"的收敛规则。
        self.assertIn("已忽略", decision.repair_reason)

    def test_multiple_plain_objects_only_is_final_raw(self):
        text = '{"a": 1}\n{"b": 2}'
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "final_response")
        self.assertEqual(decision.content, text)

    def test_tool_call_with_plain_object_still_executes_call(self):
        text = (
            '{"type": "tool_call", "tool_name": "file_read", '
            '"arguments": {"path": "a.py"}}\n'
            '{"note": "顺带记录"}'
        )
        decision = parse_tool_decision(text)

        self.assertEqual(decision.type, "tool_call")
        self.assertEqual(decision.tool_calls[0].tool_name, "file_read")
        # 非协议对象忽略后记入 repair_reason，工具调用照常执行。
        self.assertIn("已忽略", decision.repair_reason)


class TraceLoggerTest(unittest.TestCase):
    def test_trace_logger_writes_error_event(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.jsonl"
            logger = AgentTraceLogger(str(trace_path))

            logger.write_error(
                AgentErrorEvent(
                    error_type=AgentErrorType.LLM_JSON_PARSE.value,
                    # 阶段名取一个真实存在的写法：技能规划（skill_planning）已随
                    # 技能选择下线（2026-09），这里改用记忆整理阶段。
                    phase="memory_consolidation",
                    message="bad json",
                    user_message="query",
                    retryable=True,
                    degraded=True,
                    fallback="rule_based",
                    exception_type="ValueError",
                )
            )
            event = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(event["event_type"], "error")
        self.assertEqual(event["error_type"], "llm_json_parse")
        self.assertEqual(event["phase"], "memory_consolidation")
        self.assertTrue(event["retryable"])
        self.assertTrue(event["degraded"])


class ErrorFormatTest(unittest.TestCase):
    def test_format_user_error_includes_fallback_and_action(self):
        message = format_user_error(
            AgentErrorEvent(
                error_type=AgentErrorType.LLM_CALL.value,
                phase="chat_turn",
                message="模型请求失败",
                retryable=True,
                degraded=True,
                fallback="raw_user_message",
            )
        )

        self.assertIn("执行时遇到问题：模型请求失败", message)
        self.assertIn("已采取降级处理：使用原始用户输入继续。", message)
        self.assertIn("你可以：", message)


if __name__ == "__main__":
    unittest.main()
