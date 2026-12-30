"""ChatGPT（OpenAI）供应方客户端。

职责：在 `OpenAICompatibleLLM` 之上只填 OpenAI 的默认值——base_url、默认模型与
API Key 环境变量，协议细节全部复用基类。

关键设计不变量：
- **不暴露 reasoning_* 参数**：`docs/config-reference.md` 明确 `reasoning` 段当前
  只被 DeepSeek 读取；基类默认的 `provider_default` / `content_only` 即"不下发
  thinking 字段"，对 OpenAI 端点安全。
- **API Key 走 `OPENAI_API_KEY` 兜底**，且构造期不校验（同 DeepSeek 客户端）。
- `MODELS` 是说明性常量，仓库内没有校验逻辑读它（见 llm/deepseek.py 同类说明）；
  模型价格表在 cost/pricing.py，新增模型需同步。
"""

import os
from typing import Any

from llm.base import OpenAICompatibleLLM


class ChatGPTLLM(OpenAICompatibleLLM):
    """OpenAI ChatGPT model client."""

    # 已知模型名（说明性元数据，非白名单）。
    MODELS = ("gpt-5.5",)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-5.5",
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
        **extra_body: Any,
    ) -> None:
        # 显式传入的 key 优先，否则读环境变量；传入空串会退回环境变量。
        super().__init__(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            model=model,
            base_url=base_url,
            timeout=timeout,
            **extra_body,
        )
