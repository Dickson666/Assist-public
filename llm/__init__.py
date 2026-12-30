"""llm 包的公开导出面（对话抽象 · 供应方客户端 · 响应载体 · 错误类型）。

职责：收敛"上层要用的 LLM 名字"，让 `config.py` 等调用方只写 `from llm import ...`。

关键设计不变量：
- **只导出稳定契约，不导出协议解析器**：`json_repair` 的解析函数由各自的明确
  使用方（agent/tool_call.py、agent/task_planner.py）直接 import，避免把
  "JSON 修复细节"变成公共 API；`json_retry.retry_json_response` 的唯一使用方
  mediator 已在 2026-11 整体搬进 `旧版实现`，该模块现在是
  `旧版实现`。SSE 流式解析（`llm.streaming.consume_llm_sse_stream`
  等）同理留在子模块。唯一的例外是 `LLMStreamDelta`——它是
  `BaseLLM.chat_streaming` 回调签名的一半，属于稳定契约，必须包级可见。
- 本文件是**急性求值**的：import 任意 `llm.<子模块>` 都会连带执行这里，
  进而 import chatgpt / deepseek / nvidia 三个供应方客户端。因此新增导出项
  要留意是否会把重依赖带进只想用 `BaseLLM`/`Message` 的调用方。
- 供应方客户端与 `config.py:create_llm` 的映射是硬编码的
  （deepseek / chatgpt / nvidia 三分支），新增供应方需要同时改这里与 config.py。
- `__all__` 与 import 列表必须同步。
"""

from llm.base import (
    BaseLLM,
    LLMResponse,
    LLMConfigurationError,
    LLMError,
    LLMRequestError,
    Message,
    MultimodalMessage,
    OpenAICompatibleLLM,
    PlaceholderLLM,
)
from llm.chatgpt import ChatGPTLLM
from llm.deepseek import DeepSeekLLM, DeepSeekVisionLLM
from llm.nvidia import NvidiaLLM
from llm.streaming import LLMStreamDelta


__all__ = [
    "BaseLLM",
    "ChatGPTLLM",
    "DeepSeekLLM",
    "DeepSeekVisionLLM",
    "LLMResponse",
    "LLMConfigurationError",
    "LLMError",
    "LLMRequestError",
    "LLMStreamDelta",
    "Message",
    "MultimodalMessage",
    "NvidiaLLM",
    "OpenAICompatibleLLM",
    "PlaceholderLLM",
]
