"""llm/catalog：供应商模型列表查询（OpenAI 兼容 `GET /models`）测试。

不真实联网：沿用 `test_llm_client_errors.py` 的 `patch("urllib.request.urlopen")`
约定；Key 的存在性用 `patch.dict(os.environ)` 控制（客户端构造期读环境变量）。
"""

from __future__ import annotations

import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from llm.base import LLMConfigurationError, LLMRequestError
from llm.catalog import (
    provider_client,
    provider_has_key,
    query_provider_models,
)
from llm.deepseek import DeepSeekLLM


class _FakeResponse:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._body


def _capture_urlopen(body: str, capture: dict):
    def fake_urlopen(request, timeout):
        capture["url"] = request.full_url
        capture["authorization"] = request.get_header("Authorization")
        capture["method"] = request.get_method()
        return _FakeResponse(body)

    return fake_urlopen


MODELS_BODY = json.dumps(
    {
        "object": "list",
        "data": [
            {"id": "deepseek-v4-pro"},
            {"id": "deepseek-v4-flash"},
            {"id": "deepseek-v4-flash"},
            {"object": "model"},  # 缺 id 的条目：应被忽略而不是炸
        ],
    }
)


class ListModelsTest(unittest.TestCase):
    """基类 `OpenAICompatibleLLM.list_models` 的请求形状与解析。"""

    def test_request_shape_and_parsing(self):
        capture: dict = {}
        client = DeepSeekLLM(api_key="test-key")
        with patch(
            "urllib.request.urlopen",
            _capture_urlopen(MODELS_BODY, capture),
        ):
            models = client.list_models()
        # 端点与鉴权：/{base_url}/models + Bearer，GET 方法。
        self.assertEqual(capture["url"], "https://api.deepseek.com/models")
        self.assertEqual(capture["authorization"], "Bearer test-key")
        self.assertEqual(capture["method"], "GET")
        # 去重 + 排序；缺 id 的条目被忽略。
        self.assertEqual(models, ["deepseek-v4-flash", "deepseek-v4-pro"])

    def test_missing_key_raises_configuration_error(self):
        client = DeepSeekLLM(api_key=None)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMConfigurationError):
                client.list_models()

    def test_http_error_maps_to_request_error(self):
        def fake_urlopen(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url, 401, "Unauthorized", {}, None
            )

        client = DeepSeekLLM(api_key="test-key")
        with patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(LLMRequestError) as ctx:
                client.list_models()
        self.assertIn("查询模型列表失败", str(ctx.exception))

    def test_bad_structure_maps_to_request_error(self):
        client = DeepSeekLLM(api_key="test-key")
        with patch(
            "urllib.request.urlopen",
            lambda request, timeout: _FakeResponse('{"object": "list"}'),
        ):
            with self.assertRaises(LLMRequestError) as ctx:
                client.list_models()
        self.assertIn("响应结构异常", str(ctx.exception))


class CatalogQueryTest(unittest.TestCase):
    """llm/catalog 的 provider 映射与条目构造。"""

    def test_query_provider_models_maps_to_options(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}, clear=False):
            with patch(
                "urllib.request.urlopen",
                lambda request, timeout: _FakeResponse(
                    json.dumps({"data": [{"id": "deepseek-v4-flash"}]})
                ),
            ):
                options = query_provider_models("deepseek")
        self.assertEqual(len(options), 1)
        option = options[0]
        self.assertEqual(option.id, "deepseek-v4-flash")
        self.assertEqual(option.provider, "deepseek")
        self.assertEqual(option.model, "deepseek-v4-flash")
        self.assertIn("刷新模型列表", option.description)

    def test_unknown_provider_raises_value_error(self):
        with self.assertRaises(ValueError):
            query_provider_models("openai")

    def test_provider_has_key_follows_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(provider_has_key("deepseek"))
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k"}, clear=False):
            self.assertTrue(provider_has_key("deepseek"))

    def test_bare_client_needs_no_model(self):
        # 查询客户端的 model 传空串——/models 端点不读它；构造不该炸。
        client = provider_client("nvidia")
        self.assertEqual(client.model, "")
        self.assertEqual(client.base_url, "https://integrate.api.nvidia.com/v1")


if __name__ == "__main__":
    unittest.main()
