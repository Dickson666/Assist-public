"""llm.streaming 纯函数解析器与 chat_streaming 流式客户端的单元测试。

不需要真实 API、不需要真实端口：
- SSE 帧与增量聚合用合成文本行流直测纯函数；
- 客户端行为沿用本目录既有约定（patch("urllib.request.urlopen")，见
  test_llm_reasoning.py），假响应支持**行迭代**以模拟流式 body；
- 另设非流式 payload 字节基线用例，把"行为零变化"钉进测试。
"""

import http.client
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from llm.base import BaseLLM, LLMConfigurationError, LLMRequestError, LLMResponse, OpenAICompatibleLLM
from llm.streaming import (
    DELTA_CONTENT,
    DELTA_FINISHED,
    DELTA_REASONING,
    DELTA_TOOL_CALL,
    DONE_SENTINEL,
    LLMStreamDelta,
    consume_llm_sse_stream,
    iter_sse_data_payloads,
    parse_stream_payload,
)


def _chunk(
    *,
    model: str = "test-model",
    content: str | None = None,
    reasoning: str | None = None,
    tool_fragments: list[dict] | None = None,
    finish_reason: str | None = None,
    usage: dict | None = None,
    omit_choices: bool = False,
) -> str:
    """构造一个 chat.completion.chunk 载荷（JSON 字符串）。"""
    payload: dict = {"model": model}
    if not omit_choices:
        delta: dict = {}
        if content is not None:
            delta["content"] = content
        if reasoning is not None:
            delta["reasoning_content"] = reasoning
        if tool_fragments is not None:
            delta["tool_calls"] = tool_fragments
        choice: dict = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        payload["choices"] = [choice]
    if usage is not None:
        payload["usage"] = usage
    return json.dumps(payload, ensure_ascii=False)


def _sse(*payloads: str) -> list[bytes]:
    """把若干 data 载荷编成 SSE 字节行（每事件一帧、空行结尾，同真实服务端）。"""
    lines: list[bytes] = []
    for payload in payloads:
        lines.append(f"data: {payload}\n".encode("utf-8"))
        lines.append(b"\n")
    return lines


class _FakeStreamingHTTPResponse:
    """带行迭代能力的假响应：模拟 urllib 流式 body（逐行产出 bytes）。

    raise_after：迭代产出多少行后抛出异常（模拟流中途断开）；None 表示不抛。
    """

    def __init__(self, chunks: list[bytes], raise_after: int | None = None):
        self._chunks = chunks
        self._raise_after = raise_after

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        def gen():
            for index, chunk in enumerate(self._chunks):
                if self._raise_after is not None and index >= self._raise_after:
                    raise http.client.IncompleteRead(b"partial body")
                yield chunk

        return gen()


class SseFramingTest(unittest.TestCase):
    """iter_sse_data_payloads：SSE 帧提取。"""

    def test_basic_payload_extraction(self):
        lines = ['data: {"a": 1}\n', "\n"]
        self.assertEqual(list(iter_sse_data_payloads(lines)), ['{"a": 1}'])

    def test_done_sentinel_stops_iteration(self):
        lines = _sse('{"a": 1}', DONE_SENTINEL, '{"b": 2}')
        lines = [line.decode("utf-8") for line in lines]
        self.assertEqual(list(iter_sse_data_payloads(lines)), ['{"a": 1}'])

    def test_comment_and_other_fields_ignored(self):
        lines = [
            ": keep-alive\n",
            "event: add\n",
            "id: 1\n",
            'data: {"a": 1}\n',
            "\n",
        ]
        self.assertEqual(list(iter_sse_data_payloads(lines)), ['{"a": 1}'])

    def test_crlf_line_endings(self):
        lines = ['data: {"a": 1}\r\n', "\r\n"]
        self.assertEqual(list(iter_sse_data_payloads(lines)), ['{"a": 1}'])

    def test_multiple_data_lines_join_into_one_frame(self):
        # SSE 规范：同一事件内的多行 data 以换行连接成一帧载荷。
        lines = ['data: {"a":', 'data: 1}\n', "\n"]
        self.assertEqual(list(iter_sse_data_payloads(lines)), ['{"a":\n1}'])

    def test_stream_end_without_done_flushes_buffer(self):
        lines = ['data: {"a": 1}\n', "\n", 'data: {"b": 2}\n']
        self.assertEqual(
            list(iter_sse_data_payloads(lines)), ['{"a": 1}', '{"b": 2}']
        )


class ParseStreamPayloadTest(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(parse_stream_payload('{"a": 1}'), {"a": 1})

    def test_invalid_json_returns_none(self):
        self.assertIsNone(parse_stream_payload("not-json"))

    def test_non_object_json_returns_none(self):
        self.assertIsNone(parse_stream_payload("[1, 2]"))
        self.assertIsNone(parse_stream_payload('"text"'))


class ConsumeStreamTest(unittest.TestCase):
    """consume_llm_sse_stream：增量事件与聚合。"""

    def test_content_deltas_accumulate_in_order(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(content="你"),
                _chunk(content="好"),
                _chunk(finish_reason="stop"),
                DONE_SENTINEL,
            )
        ]
        deltas: list[LLMStreamDelta] = []
        result = consume_llm_sse_stream(lines, on_delta=deltas.append)

        self.assertEqual(result.content, "你好")
        self.assertEqual(
            [(d.kind, d.text) for d in deltas],
            [("content", "你"), ("content", "好"), ("finished", "")],
        )
        self.assertEqual(deltas[-1].finish_reason, "stop")
        self.assertEqual(result.finish_reason, "stop")

    def test_reasoning_content_streamed_separately(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(reasoning="想一"),
                _chunk(reasoning="想"),
                _chunk(content="答"),
                DONE_SENTINEL,
            )
        ]
        deltas: list[LLMStreamDelta] = []
        result = consume_llm_sse_stream(lines, on_delta=deltas.append)

        self.assertEqual(result.content, "答")
        self.assertEqual(result.reasoning_content, "想一想")
        self.assertEqual(
            [d.kind for d in deltas],
            [DELTA_REASONING, DELTA_REASONING, DELTA_CONTENT],
        )

    def test_tool_call_fragments_merged_across_chunks(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(
                    tool_fragments=[
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "file_read", "arguments": ""},
                        }
                    ]
                ),
                _chunk(
                    tool_fragments=[
                        {"index": 0, "function": {"arguments": '{"path":'}}
                    ]
                ),
                _chunk(
                    tool_fragments=[
                        {"index": 0, "function": {"arguments": ' "a.py"}'}}
                    ]
                ),
                _chunk(finish_reason="tool_calls"),
                DONE_SENTINEL,
            )
        ]
        deltas: list[LLMStreamDelta] = []
        result = consume_llm_sse_stream(lines, on_delta=deltas.append)

        self.assertEqual(
            result.tool_calls,
            [
                {
                    "id": "call_1",
                    "type": "function",
                    "name": "file_read",
                    "arguments": '{"path": "a.py"}',
                }
            ],
        )
        tool_deltas = [d for d in deltas if d.kind == DELTA_TOOL_CALL]
        self.assertEqual(len(tool_deltas), 3)
        # 分片事件携带的是**本片**增量，不含历史累积。
        self.assertEqual(tool_deltas[0].tool_index, 0)
        self.assertEqual(tool_deltas[0].tool_id, "call_1")
        self.assertEqual(tool_deltas[0].tool_name, "file_read")
        self.assertEqual(tool_deltas[1].tool_arguments, '{"path":')
        self.assertEqual(tool_deltas[2].tool_arguments, ' "a.py"}')

    def test_multiple_tool_calls_kept_in_index_order(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(
                    tool_fragments=[
                        {
                            "index": 1,
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "b_tool", "arguments": "{}"},
                        },
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "a_tool", "arguments": "{}"},
                        },
                    ]
                ),
                DONE_SENTINEL,
            )
        ]
        result = consume_llm_sse_stream(lines)
        self.assertEqual(
            [call["name"] for call in result.tool_calls], ["a_tool", "b_tool"]
        )

    def test_nameless_tool_call_dropped(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(
                    tool_fragments=[
                        {"index": 0, "id": "call_x", "function": {"arguments": "{}"}}
                    ]
                ),
                DONE_SENTINEL,
            )
        ]
        result = consume_llm_sse_stream(lines)
        self.assertIsNone(result.tool_calls)

    def test_usage_and_model_captured_from_final_chunk(self):
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(model="route-real-model", content="答"),
                _chunk(model="route-real-model", usage=usage, omit_choices=True),
                DONE_SENTINEL,
            )
        ]
        result = consume_llm_sse_stream(lines)
        self.assertEqual(result.usage, usage)
        self.assertEqual(result.model, "route-real-model")

    def test_finish_reason_emitted_exactly_once(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(finish_reason="stop"),
                _chunk(finish_reason="stop"),
                DONE_SENTINEL,
            )
        ]
        deltas: list[LLMStreamDelta] = []
        consume_llm_sse_stream(lines, on_delta=deltas.append)
        finished = [d for d in deltas if d.kind == DELTA_FINISHED]
        self.assertEqual(len(finished), 1)

    def test_bad_chunk_skipped_without_killing_stream(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(_chunk(content="前"))
        ] + [
            "data: not-json\n",
            "\n",
            'data: ["not", "an", "object"]\n',
            "\n",
        ] + [
            line.decode("utf-8") for line in _sse(_chunk(content="后"), DONE_SENTINEL)
        ]
        result = consume_llm_sse_stream(lines)
        self.assertEqual(result.content, "前后")

    def test_missing_done_returns_accumulated_result(self):
        lines = [line.decode("utf-8") for line in _sse(_chunk(content="半截"))]
        result = consume_llm_sse_stream(lines)
        self.assertEqual(result.content, "半截")
        self.assertEqual(result.finish_reason, None)

    def test_empty_stream_returns_empty_result(self):
        result = consume_llm_sse_stream([])
        self.assertEqual(result.content, "")
        self.assertIsNone(result.reasoning_content)
        self.assertIsNone(result.tool_calls)
        self.assertIsNone(result.usage)

    def test_no_callback_only_aggregates(self):
        lines = [
            line.decode("utf-8") for line in _sse(_chunk(content="x"), DONE_SENTINEL)
        ]
        result = consume_llm_sse_stream(lines, on_delta=None)
        self.assertEqual(result.content, "x")

    def test_raw_response_synthesized_in_nonstreaming_shape(self):
        lines = [
            line.decode("utf-8")
            for line in _sse(
                _chunk(content="你好"),
                _chunk(finish_reason="stop"),
                DONE_SENTINEL,
            )
        ]
        result = consume_llm_sse_stream(lines)
        raw = result.raw_response
        self.assertTrue(raw["streamed"])
        self.assertEqual(raw["model"], "test-model")
        self.assertEqual(raw["choices"][0]["message"]["content"], "你好")
        self.assertEqual(raw["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", raw["choices"][0]["message"])


class PayloadByteStabilityTest(unittest.TestCase):
    """行为零变化基线：非流式 payload 字节必须与改造前逐字节一致。"""

    def test_non_streaming_payload_bytes_unchanged(self):
        llm = OpenAICompatibleLLM(api_key="k", model="m", base_url="https://x.test")
        payload = llm._build_payload([{"role": "user", "content": "hi"}])
        self.assertEqual(
            json.dumps(payload, sort_keys=True),
            '{"messages": [{"content": "hi", "role": "user"}], '
            '"model": "m", "stream": false}',
        )

    def test_non_streaming_payload_with_tools_bytes_unchanged(self):
        llm = OpenAICompatibleLLM(api_key="k", model="m", base_url="https://x.test")
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
            }
        ]
        payload = llm._build_payload(
            [{"role": "user", "content": "hi"}], tools=tools
        )
        self.assertEqual(
            json.dumps(payload, sort_keys=True),
            '{"messages": [{"content": "hi", "role": "user"}], '
            '"model": "m", "stream": false, '
            '"tools": [{"function": {"name": "f", '
            '"parameters": {"type": "object"}}, "type": "function"}]}',
        )

    def test_streaming_payload_sets_stream_and_usage_flag(self):
        llm = OpenAICompatibleLLM(api_key="k", model="m", base_url="https://x.test")
        payload = llm._build_payload(
            [{"role": "user", "content": "hi"}], stream=True
        )
        self.assertIs(payload["stream"], True)
        self.assertEqual(payload["stream_options"], {"include_usage": True})

    def test_extra_body_overrides_stream_options(self):
        llm = OpenAICompatibleLLM(
            api_key="k", model="m", base_url="https://x.test",
            stream_options={"include_usage": False},
        )
        payload = llm._build_payload([{"role": "user", "content": "hi"}], stream=True)
        self.assertEqual(payload["stream_options"], {"include_usage": False})


class _RecordingFallbackLLM(BaseLLM):
    """只记录被调方法的假供应方：验证 BaseLLM.chat_streaming 的回退语义。"""

    def __init__(self, content: str = "整段回复"):
        self.metadata_calls = 0
        self.tools_calls = 0
        self._content = content

    def chat(self, messages):
        return self._content

    def chat_with_metadata(self, messages):
        self.metadata_calls += 1
        return LLMResponse(content=self._content)

    def chat_with_tools(self, messages, tools):
        self.tools_calls += 1
        return LLMResponse(content=self._content)


class BaseFallbackStreamingTest(unittest.TestCase):
    def test_without_tools_routes_to_metadata_and_emits_single_delta(self):
        llm = _RecordingFallbackLLM()
        deltas: list[LLMStreamDelta] = []
        response = llm.chat_streaming(
            [{"role": "user", "content": "hi"}], on_delta=deltas.append
        )

        self.assertEqual(response.content, "整段回复")
        self.assertEqual(llm.metadata_calls, 1)
        self.assertEqual(llm.tools_calls, 0)
        self.assertEqual(
            [(d.kind, d.text) for d in deltas], [("content", "整段回复")]
        )

    def test_with_tools_routes_to_chat_with_tools(self):
        llm = _RecordingFallbackLLM()
        deltas: list[LLMStreamDelta] = []
        response = llm.chat_streaming(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f"}}],
            on_delta=deltas.append,
        )

        self.assertEqual(response.content, "整段回复")
        self.assertEqual(llm.tools_calls, 1)
        self.assertEqual(llm.metadata_calls, 0)
        self.assertEqual(len(deltas), 1)

    def test_without_callback_emits_nothing(self):
        llm = _RecordingFallbackLLM()
        response = llm.chat_streaming([{"role": "user", "content": "hi"}])
        self.assertEqual(response.content, "整段回复")

    def test_empty_content_emits_no_delta(self):
        llm = _RecordingFallbackLLM(content="")
        deltas: list[LLMStreamDelta] = []
        llm.chat_streaming([{"role": "user", "content": "hi"}], on_delta=deltas.append)
        self.assertEqual(deltas, [])


class ChatStreamingClientTest(unittest.TestCase):
    """OpenAICompatibleLLM.chat_streaming：网络侧行为（patch urlopen）。"""

    def _make_llm(self, **kwargs) -> OpenAICompatibleLLM:
        defaults = dict(
            api_key="test-key",
            model="test-model",
            base_url="https://stream.test",
        )
        defaults.update(kwargs)
        return OpenAICompatibleLLM(**defaults)

    def test_streaming_aggregates_and_emits_deltas(self):
        chunks = _sse(
            _chunk(content="你"),
            _chunk(content="好"),
            _chunk(finish_reason="stop"),
            _chunk(
                usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                omit_choices=True,
            ),
            DONE_SENTINEL,
        )
        captured = {}

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["url"] = request.full_url
            captured["authorization"] = request.headers.get("Authorization")
            captured["accept"] = request.headers.get("Accept")
            return _FakeStreamingHTTPResponse(chunks)

        deltas: list[LLMStreamDelta] = []
        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_streaming(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "f"}}],
                on_delta=deltas.append,
            )

        self.assertEqual(response.content, "你好")
        self.assertEqual(
            response.usage,
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        )
        self.assertEqual(response.model, "test-model")
        self.assertIsNone(response.tool_calls)
        self.assertEqual(
            [(d.kind, d.text) for d in deltas],
            [("content", "你"), ("content", "好"), ("finished", "")],
        )
        # 请求侧契约：流式端点、SSE Accept 头、鉴权、stream 开关与 usage 选项。
        self.assertEqual(captured["url"], "https://stream.test/chat/completions")
        self.assertEqual(captured["authorization"], "Bearer test-key")
        self.assertEqual(captured["accept"], "text/event-stream")
        self.assertIs(captured["payload"]["stream"], True)
        self.assertEqual(
            captured["payload"]["stream_options"], {"include_usage": True}
        )
        self.assertEqual(
            captured["payload"]["tools"],
            [{"type": "function", "function": {"name": "f"}}],
        )

    def test_streamed_tool_calls_merged_into_response(self):
        chunks = _sse(
            _chunk(
                tool_fragments=[
                    {
                        "index": 0,
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "cmd_run", "arguments": ""},
                    }
                ]
            ),
            _chunk(
                tool_fragments=[
                    {"index": 0, "function": {"arguments": '{"command": "dir"}'}}
                ]
            ),
            _chunk(finish_reason="tool_calls"),
            DONE_SENTINEL,
        )

        def fake_urlopen(request, timeout):
            return _FakeStreamingHTTPResponse(chunks)

        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_streaming([{"role": "user", "content": "hi"}])

        self.assertEqual(
            response.tool_calls,
            [
                {
                    "id": "call_9",
                    "type": "function",
                    "name": "cmd_run",
                    "arguments": '{"command": "dir"}',
                }
            ],
        )
        # finish_reason 只进合成的 raw_response（LLMResponse 无此字段，与非流式一致）。
        self.assertEqual(
            response.raw_response["choices"][0]["finish_reason"], "tool_calls"
        )

    def test_streaming_model_falls_back_to_requested_model(self):
        # 服务端 chunk 不带 model 字段时，回落到请求值（与非流式一致）。
        payload = {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]}
        chunks = _sse(json.dumps(payload), DONE_SENTINEL)

        def fake_urlopen(request, timeout):
            return _FakeStreamingHTTPResponse(chunks)

        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            response = llm.chat_streaming([{"role": "user", "content": "hi"}])
        self.assertEqual(response.model, "test-model")

    def test_mid_stream_disconnect_maps_to_request_error(self):
        chunks = _sse(_chunk(content="前"), _chunk(content="后"))

        def fake_urlopen(request, timeout):
            return _FakeStreamingHTTPResponse(chunks, raise_after=2)

        deltas: list[LLMStreamDelta] = []
        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_streaming(
                    [{"role": "user", "content": "hi"}], on_delta=deltas.append
                )

        # 断流按请求失败处理（不返回半截聚合结果）；失败前已回调的增量保留。
        self.assertIn("流式", str(ctx.exception))
        self.assertEqual([d.kind for d in deltas], [DELTA_CONTENT])

    def test_http_error_maps_to_request_error_with_body(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.HTTPError(
                "https://stream.test/chat/completions",
                500,
                "Internal Server Error",
                {},
                io.BytesIO(b'{"error": "boom"}'),
            )

        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_streaming([{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))

    def test_url_error_maps_to_request_error(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.URLError("connection refused")

        llm = self._make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_streaming([{"role": "user", "content": "hi"}])
        self.assertIn("connection refused", str(ctx.exception))

    def test_missing_api_key_raises_configuration_error(self):
        llm = self._make_llm(api_key=None)
        with self.assertRaises(LLMConfigurationError):
            llm.chat_streaming([{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
