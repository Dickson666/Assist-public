"""OpenAICompatibleLLM 非流式路径的错误映射（传输层异常 → LLMRequestError）。

背景（2026-10-10）：nvidia 供应方真跑实测发现非流式 `_chat_with_metadata`
缺传输兜底——响应读取阶段的 socket 读超时（TimeoutError，OSError 子类、
不属 URLError）会以**裸异常**穿透到 harness，违反本层"上游只需处理
LLMError 一族"的约定；流式路径 `chat_streaming` 一直有
`(HTTPException, OSError)` 兜底。本文件把非流式两条路径（对话 / 文件上传）
的错误映射钉进测试：读超时 / 响应体截断一律 LLMRequestError。

不需要真实 API：沿用 `test_llm_reasoning.py` 的
`patch("urllib.request.urlopen")` 约定，urlopen 直接抛异常或返回 read
阶段出错的假响应。流式路径的同类用例在 `test_llm_streaming.py`，勿重复。
"""

import http.client
import io
import socket
import unittest
import urllib.error
from unittest.mock import patch

from llm.base import LLMRequestError, OpenAICompatibleLLM


def _make_llm() -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        api_key="test-key", model="test-model", base_url="https://err.test"
    )


class _FakeHTTPResponse:
    """`read()` 可注入异常的假响应：模拟响应体读取阶段出问题。"""

    def __init__(self, read_action: Exception | None = None):
        self._read_action = read_action

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        if self._read_action is not None:
            raise self._read_action
        return b"{}"


class ChatErrorMappingTest(unittest.TestCase):
    """`_chat_with_metadata`：四类传输层异常全部收敛成 LLMRequestError。"""

    def test_read_timeout_maps_to_request_error(self):
        """回归护栏：读超时此前以裸 TimeoutError 穿透（2026-10-10 实测复现）。

        socket.timeout 即 TimeoutError 的别名（OSError 子类、不属 URLError），
        真实形态是响应读取阶段抛出；这里从 urlopen 处抛出以覆盖同一 try 块。
        """
        def fake_urlopen(request, timeout):
            raise socket.timeout("The read operation timed out")

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_with_metadata([{"role": "user", "content": "hi"}])
        self.assertIn("传输中断", str(ctx.exception))
        self.assertIn("timed out", str(ctx.exception))

    def test_truncated_body_maps_to_request_error(self):
        """响应体读取中途断开（IncompleteRead）同样不得裸抛。"""
        def fake_urlopen(request, timeout):
            return _FakeHTTPResponse(
                read_action=http.client.IncompleteRead(b"partial body")
            )

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_with_metadata([{"role": "user", "content": "hi"}])
        self.assertIn("传输中断", str(ctx.exception))

    def test_http_error_maps_to_request_error_with_body(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.HTTPError(
                "https://err.test/chat/completions",
                503,
                "Service Unavailable",
                {},
                io.BytesIO(b'{"error": "boom"}'),
            )

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_with_metadata([{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 503", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))

    def test_url_error_maps_to_request_error(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.URLError("connection refused")

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.chat_with_metadata([{"role": "user", "content": "hi"}])
        self.assertIn("connection refused", str(ctx.exception))


class UploadErrorMappingTest(unittest.TestCase):
    """`upload_file`：与对话路径同日补齐的传输兜底（见 llm/base.py 注释）。"""

    def test_read_timeout_maps_to_request_error(self):
        def fake_urlopen(request, timeout):
            raise socket.timeout("The read operation timed out")

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.upload_file(b"data", "a.txt", "text/plain")
        self.assertIn("传输中断", str(ctx.exception))

    def test_truncated_body_maps_to_request_error(self):
        def fake_urlopen(request, timeout):
            return _FakeHTTPResponse(
                read_action=http.client.IncompleteRead(b"partial body")
            )

        llm = _make_llm()
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                llm.upload_file(b"data", "a.txt", "text/plain")
        self.assertIn("传输中断", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
