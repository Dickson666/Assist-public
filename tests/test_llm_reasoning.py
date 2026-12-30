import json
import unittest
from unittest.mock import patch

from llm.base import _extract_tool_calls
from llm.deepseek import DeepSeekLLM


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class DeepSeekReasoningConfigTest(unittest.TestCase):
    def test_disabled_reasoning_sends_thinking_disabled(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "deepseek-v4-pro",
                    "choices": [{"message": {"content": "done"}}],
                    "usage": {"total_tokens": 1},
                }
            )

        llm = DeepSeekLLM(
            api_key="test-key",
            model="deepseek-v4-pro",
            reasoning_mode="disabled",
        )

        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_with_metadata([{"role": "user", "content": "hi"}])

        self.assertEqual(response.content, "done")
        self.assertEqual(captured["payload"]["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", captured["payload"])

    def test_enabled_reasoning_records_reasoning_content_separately(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "deepseek-v4-pro",
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "private reasoning",
                                "content": "<think>hidden</think>\n{\"type\":\"final_response\",\"content\":\"ok\"}",
                            }
                        }
                    ],
                    "usage": {
                        "completion_tokens_details": {"reasoning_tokens": 5},
                        "total_tokens": 10,
                    },
                }
            )

        llm = DeepSeekLLM(
            api_key="test-key",
            model="deepseek-v4-pro",
            reasoning_mode="enabled",
            reasoning_effort="max",
            response_postprocess="strip_inline_thinking",
        )

        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_with_metadata([{"role": "user", "content": "hi"}])

        self.assertEqual(captured["payload"]["thinking"], {"type": "enabled"})
        self.assertEqual(captured["payload"]["reasoning_effort"], "max")
        self.assertEqual(response.reasoning_content, "private reasoning")
        self.assertEqual(response.content, '{"type":"final_response","content":"ok"}')

    def test_chat_with_tools_sends_tools_and_extracts_tool_calls(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "deepseek-v4-pro",
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "file_read",
                                            "arguments": '{"path": "src/app.py"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ],
                }
            )

        llm = DeepSeekLLM(api_key="test-key", model="deepseek-v4-pro")
        tools = [{"type": "function", "function": {"name": "file_read"}}]

        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_with_tools(
                [{"role": "user", "content": "read"}],
                tools,
            )

        self.assertEqual(captured["payload"]["tools"], tools)
        self.assertEqual(response.tool_calls[0]["name"], "file_read")
        self.assertEqual(
            response.tool_calls[0]["arguments"],
            '{"path": "src/app.py"}',
        )

    def test_chat_with_tools_falls_back_to_content_without_tool_calls(self):
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "deepseek-v4-pro",
                    "choices": [
                        {
                            "message": {
                                "content": '{"type":"final_response","content":"ok"}'
                            }
                        }
                    ],
                }
            )

        llm = DeepSeekLLM(api_key="test-key", model="deepseek-v4-pro")
        tools = [{"type": "function", "function": {"name": "file_read"}}]

        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_with_tools(
                [{"role": "user", "content": "read"}],
                tools,
            )

        self.assertIn("tools", captured["payload"])
        self.assertIsNone(response.tool_calls)
        self.assertEqual(
            response.content,
            '{"type":"final_response","content":"ok"}',
        )

    def test_extract_tool_calls_returns_none_for_empty_or_invalid(self):
        self.assertIsNone(_extract_tool_calls(None))
        self.assertIsNone(_extract_tool_calls("not a dict"))
        self.assertIsNone(_extract_tool_calls({"tool_calls": []}))
        self.assertIsNone(_extract_tool_calls({"tool_calls": "not a list"}))

    def test_extract_tool_calls_skips_invalid_items_and_defaults_type(self):
        tool_calls = _extract_tool_calls(
            {
                "tool_calls": [
                    "not a dict",
                    {"id": "call_1", "function": "not a dict"},
                    {"id": "call_2", "function": {"name": ""}},
                    {
                        "id": "call_3",
                        "function": {
                            "name": "file_read",
                            "arguments": {"path": "src/app.py"},
                        },
                    },
                ]
            }
        )

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["id"], "call_3")
        self.assertEqual(tool_calls[0]["type"], "function")
        self.assertEqual(tool_calls[0]["name"], "file_read")
        self.assertEqual(
            tool_calls[0]["arguments"],
            {"path": "src/app.py"},
        )


if __name__ == "__main__":
    unittest.main()
