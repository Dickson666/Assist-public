"""NVIDIA NIM（build.nvidia.com 托管推理 API）供应方客户端。

职责：在 `OpenAICompatibleLLM` 之上只填 NVIDIA 的默认值——base_url、默认模型与
API Key 环境变量，协议细节全部复用基类。

关键设计不变量：
- **不暴露 reasoning_* 参数**：`docs/config-reference.md` 明确 `reasoning` 段当前
  只被 DeepSeek 读取；基类默认的 `provider_default` / `content_only` 即"不下发
  thinking 字段"，对 NVIDIA 端点安全。Nemotron 系列的思考开关
  （`chat_template_kwargs.enable_thinking`）属模型特有参数，经 `**extra_body`
  透传，不走配置的 `reasoning` 段。
- **API Key 走 `NVIDIA_API_KEY` 兜底**（build.nvidia.com 生成，`nvapi-` 前缀），
  且构造期不校验（同 DeepSeek / ChatGPT 客户端）——没配 Key 也能启动 CLI，
  真正请求时才由基类抛 `LLMConfigurationError`。
- **模型名是 `发布方/模型` 形式**（如 `nvidia/nemotron-3-super-120b-a12b`），
  含斜杠是正常的，不要在路径拼接处误用；`MODELS` 是说明性常量，仓库内没有
  校验逻辑读它（见 llm/deepseek.py 同类说明）。
- **超时 180s 而非基类默认 60s**：与 DeepSeek 同一理由——Nemotron 系列开启
  思考或长上下文响应可能超过一分钟，60s 会在正常请求上误判为超时。
- 价格未登记：NVIDIA 托管 API 按 credits 计费、无公开按 token 价目，
  `cost/pricing.py` 刻意不收录（查不到价格时费用记 0，见该文件的不变量）。
"""

import os
from typing import Any

from llm.base import OpenAICompatibleLLM


class NvidiaLLM(OpenAICompatibleLLM):
    """NVIDIA NIM model client (build.nvidia.com hosted inference API)."""

    # 已知模型名（说明性元数据，非白名单，见模块 docstring）。
    MODELS = (
        "nvidia/nemotron-3-super-120b-a12b",
        "meta/llama-3.3-70b-instruct",
        "qwen/qwen2.5-coder-32b-instruct",
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "nvidia/nemotron-3-super-120b-a12b",
        base_url: str = "https://integrate.api.nvidia.com/v1",
        timeout: int = 180,
        **extra_body: Any,
    ) -> None:
        # 显式传入的 key 优先，否则读环境变量；传入空串会退回环境变量。
        super().__init__(
            api_key=api_key or os.getenv("NVIDIA_API_KEY"),
            model=model,
            base_url=base_url,
            timeout=timeout,
            **extra_body,
        )
