"""DeepSeek 供应方客户端（文本与视觉两个类）。

职责：在 `OpenAICompatibleLLM` 之上只填 DeepSeek 的默认值——base_url、默认模型、
超时与推理参数；协议细节全部复用基类。

关键设计不变量：
- **API Key 走环境变量兜底**：显式传入优先，否则读 `DEEPSEEK_API_KEY`；两者都空时
  不在构造期报错，而是等真正请求时由基类抛 `LLMConfigurationError`。
- **视觉是独立类而非开关**：多模态请求（消息 content 为 parts 列表）与 reasoning
  参数互斥，故 `DeepSeekVisionLLM` 不接受 reasoning_* 参数；由
  `config.py:create_llm_client` 按角色选择（role == "vision"）。
- **超时 180s 而非基类默认 60s**：思考模式与长上下文响应可能超过一分钟，
  60s 会在正常请求上误判为超时。
- `MODELS` 只是"已知可用模型"的说明性常量，**当前仓库没有任何校验读它**
  （config.py 直接把配置里的 model 透传进来），不要据此认为配了别的模型会被拦截。
  价格另有一张表：cost/pricing.py，新增模型需两处同步。
"""

import os
from typing import Any

from llm.base import OpenAICompatibleLLM


class DeepSeekLLM(OpenAICompatibleLLM):
    """DeepSeek model client."""

    # 已知模型名（说明性元数据，非白名单，见模块 docstring）。
    MODELS = ("deepseek-v4-pro", "deepseek-v4-flash")

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "deepseek-v4-pro",
        base_url: str = "https://api.deepseek.com",
        timeout: int = 180,
        reasoning_mode: str = "provider_default",
        reasoning_effort: str | None = None,
        response_postprocess: str = "content_only",
        **extra_body: Any,
    ) -> None:
        # 推理相关参数原样下传，最终在基类 _build_payload 里决定是否真的下发
        # （如 mode=provider_default 时完全不提 thinking 字段）。
        super().__init__(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            model=model,
            base_url=base_url,
            timeout=timeout,
            reasoning_mode=reasoning_mode,
            reasoning_effort=reasoning_effort,
            response_postprocess=response_postprocess,
            **extra_body,
        )


class DeepSeekVisionLLM(OpenAICompatibleLLM):
    """DeepSeek multimodal vision model client."""

    MODELS = ("deepseek-v4-flash-vision-exp",)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "deepseek-v4-flash-vision-exp",
        base_url: str = "https://api.deepseek.com",
        timeout: int = 180,
        **extra_body: Any,
    ) -> None:
        # 特意不暴露 reasoning_*：视觉请求不参与工具 JSON 协议，思考参数无意义且
        # 部分多模态端点不支持（基类默认 provider_default / content_only 即可）。
        super().__init__(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
            model=model,
            base_url=base_url,
            timeout=timeout,
            **extra_body,
        )
