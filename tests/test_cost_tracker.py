import tempfile
import unittest
import json
from pathlib import Path

from cost import ConversationTraceLogger, CostTracker, CostTrackingLLM, llm_call_scope
from llm import BaseLLM, LLMRequestError, LLMResponse
from tests.helpers import SequenceLLM


class FailingLLM(BaseLLM):
    def chat(self, messages):
        raise LLMRequestError("network down")


class ToolsRecordingLLM(BaseLLM):
    def __init__(self):
        self.tools_seen = None
        self.metadata_calls = 0
        self.tools_calls = 0

    def chat(self, messages):
        return "x"

    def chat_with_metadata(self, messages):
        self.metadata_calls += 1
        return LLMResponse(content="meta", tool_calls=None)

    def chat_with_tools(self, messages, tools):
        self.tools_calls += 1
        self.tools_seen = tools
        return LLMResponse(
            content="with-tools",
            tool_calls=[{"name": "python_run", "arguments": "{}"}],
        )


class CostTrackerTest(unittest.TestCase):
    """日志落盘用例统一用"临时目录 + 显式文件路径"。

    不用 `tempfile.NamedTemporaryFile`：它在 Windows 上持有句柄，日志再以 append
    打开会 PermissionError（POSIX 允许多次打开，所以只在 Windows 上炸）。
    """

    def test_scope_records_kind_and_summary_by_kind(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            llm = CostTrackingLLM(
                SequenceLLM(
                    ["ok"],
                    usage={
                        "prompt_tokens": 10,
                        "completion_tokens": 3,
                        "total_tokens": 13,
                    },
                    model="deepseek-v4-flash",
                ),
                provider="deepseek",
                model="deepseek-v4-flash",
                tracker=tracker,
            )

            with llm_call_scope(
                llm,
                "tool_planning",
                labels={"example": "true"},
                user_visible=False,
            ):
                llm.chat([{"role": "user", "content": "hello"}])

            event = tracker.events[0]
            summary = tracker.summary()

            self.assertEqual(event.kind, "tool_planning")
            self.assertEqual(event.labels["example"], "true")
            self.assertFalse(event.user_visible)
            self.assertEqual(summary["by_kind"]["tool_planning"]["total_tokens"], 13)
            self.assertGreater(event.estimated_total_tokens, 0)

    def test_reasoning_content_is_logged_separately(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "costs.jsonl"
            tracker = CostTracker(str(log_path))
            llm = CostTrackingLLM(
                SequenceLLM(
                    ['{"type":"final_response","content":"ok"}'],
                    reasoning_contents=["private reasoning"],
                    model="deepseek-v4-pro",
                ),
                provider="deepseek",
                model="deepseek-v4-pro",
                tracker=tracker,
            )

            response = llm.chat([{"role": "user", "content": "hello"}])
            record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])

        self.assertEqual(response, '{"type":"final_response","content":"ok"}')
        self.assertEqual(tracker.events[0].reasoning_content, "private reasoning")
        self.assertEqual(record["reasoning_content"], "private reasoning")

    def test_conversation_logger_records_full_messages_and_response(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            conversation_path = Path(temp_dir) / "conversations.jsonl"
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            conversation_logger = ConversationTraceLogger(str(conversation_path))
            llm = CostTrackingLLM(
                SequenceLLM(["ok"], model="deepseek-v4-flash"),
                provider="deepseek",
                model="deepseek-v4-flash",
                tracker=tracker,
                conversation_logger=conversation_logger,
            )

            with llm_call_scope(
                llm,
                "agent_tool_or_response",
                labels={"step": "0"},
                user_visible=True,
            ):
                response = llm.chat(
                    [
                        {"role": "system", "content": "system prompt"},
                        {"role": "user", "content": "hello"},
                    ]
                )

            record = json.loads(
                conversation_path.read_text(encoding="utf-8").splitlines()[0]
            )

        self.assertEqual(response, "ok")
        self.assertEqual(record["kind"], "agent_tool_or_response")
        self.assertEqual(record["labels"]["step"], "0")
        self.assertTrue(record["user_visible"])
        self.assertEqual(record["messages"][0]["content"], "system prompt")
        self.assertEqual(record["messages"][1]["content"], "hello")
        self.assertEqual(record["response_content"], "ok")
        self.assertIsNone(record["error"])

    def test_conversation_logger_records_errors_with_messages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            conversation_path = Path(temp_dir) / "conversations.jsonl"
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            conversation_logger = ConversationTraceLogger(str(conversation_path))
            llm = CostTrackingLLM(
                FailingLLM(),
                provider="deepseek",
                model="deepseek-v4-flash",
                tracker=tracker,
                conversation_logger=conversation_logger,
            )

            with self.assertRaises(LLMRequestError):
                llm.chat([{"role": "user", "content": "hello"}])

            record = json.loads(
                conversation_path.read_text(encoding="utf-8").splitlines()[0]
            )

        self.assertEqual(record["messages"][0]["content"], "hello")
        self.assertIn("LLMRequestError", record["error"])
        self.assertIsNone(record["response_content"])

    def test_chat_with_tools_forwards_tools_to_wrapped_client(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = CostTracker(str(Path(temp_dir) / "costs.jsonl"))
            wrapped = ToolsRecordingLLM()
            llm = CostTrackingLLM(
                wrapped,
                provider="deepseek",
                model="deepseek-v4-flash",
                tracker=tracker,
            )
            tools = [{"type": "function", "function": {"name": "python_run"}}]

            response = llm.chat_with_tools(
                [{"role": "user", "content": "run tests"}],
                tools,
            )

        self.assertEqual(wrapped.tools_seen, tools)
        self.assertEqual(wrapped.tools_calls, 1)
        self.assertEqual(wrapped.metadata_calls, 0)
        self.assertEqual(
            response.tool_calls,
            [{"name": "python_run", "arguments": "{}"}],
        )


if __name__ == "__main__":
    unittest.main()
