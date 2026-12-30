"""供应商模型列表查询：GUI「刷新模型列表」的数据源。

为什么需要它：`config.json` 的 `models.catalog` 是手写基线，而供应商的模型集
**会变**（新上架 / 下架 / 改名），写死的目录会过期。本模块给了一条查询通道：
按供应商拉 `OpenAI 兼容 GET {base_url}/models`（实现基类
`OpenAICompatibleLLM.list_models`，只用标准库），把返回的模型 id 转成目录条目
（`config.ModelOption`）。查询结果如何与手写目录合并、如何落盘，在
`model_switch.py`（本模块只负责"问供应商要名单"）。

边界：
- 缺 Key / 网络失败 / 响应结构异常**照原样抛 `LLMError` 子类**——由调用方按
  provider 逐个 try：一个供应商挂掉不影响另一个，也不该擦掉上次的发现；
- 与 `config.create_llm` 的映射是两份（那边管"按角色组装运行时客户端"，这边管
  "不带具体模型的查询客户端"），新增供应商时两处都要加，`llm/__init__.py` 的
  docstring 已声明这一点。
"""

from __future__ import annotations

from llm.base import OpenAICompatibleLLM
from llm.chatgpt import ChatGPTLLM
from llm.deepseek import DeepSeekLLM
from llm.nvidia import NvidiaLLM

from config import ModelOption


# provider -> 裸客户端类（列模型用：不需要具体模型名，/models 端点也不读它）。
_BARE_CLIENTS: dict[str, type[OpenAICompatibleLLM]] = {
    "deepseek": DeepSeekLLM,
    "chatgpt": ChatGPTLLM,
    "nvidia": NvidiaLLM,
}


def _normalize(provider: str) -> str:
    normalized = (provider or "").strip().lower()
    if normalized not in _BARE_CLIENTS:
        supported = ", ".join(sorted(_BARE_CLIENTS))
        raise ValueError(f"不支持的 LLM 供应商：{provider}（支持：{supported}）")
    return normalized


def provider_client(provider: str) -> OpenAICompatibleLLM:
    """造一个查询用裸客户端；`model` 传空串（/models 不读它）。"""
    return _BARE_CLIENTS[_normalize(provider)](api_key=None, model="")


def provider_has_key(provider: str) -> bool:
    """该供应商是否配了 API Key（裸客户端内部已做环境变量兜底）。"""
    return bool(provider_client(provider).api_key)


def query_provider_models(provider: str) -> list[ModelOption]:
    """查供应商的可用模型并转成目录条目（id 与 label 都用模型名本身）。

    失败照原样抛 `LLMError`：缺 Key 是 `LLMConfigurationError`、网络 / HTTP /
    结构异常是 `LLMRequestError`——调用方（`model_switch.refresh` 经服务层注入
    的 query 函数）按 provider 逐个处理，并原样把原因带回给用户。
    """
    normalized = _normalize(provider)
    client = provider_client(normalized)
    return [
        ModelOption(
            id=model,
            provider=normalized,
            model=model,
            label=model,
            description=f"由「刷新模型列表」从 {normalized} API 查询得到",
        )
        for model in client.list_models()
    ]
