"""LLM 客户端层的基础契约与 OpenAI 兼容实现。

职责：定义"对话抽象 + 统一响应载体 + 错误分类"，并给出一份**只用标准库**
（urllib，不引入 requests/openai SDK）的 OpenAI 兼容 chat completions 客户端。
具体供应商（DeepSeek / ChatGPT / NVIDIA）只在 `deepseek.py` / `chatgpt.py` /
`nvidia.py` 里填默认值。

关键设计不变量：
- **上游只依赖 `LLMResponse`，不依赖供应方原始 JSON**：`content` 是唯一进入主流程
  的文本，`reasoning_content` 只作观测（不参与工具 JSON 解析，见
  docs/config-reference.md `reasoning` 节），`usage` 归成本模块记账，
  `raw_response` 只进日志。
- **错误分两类**：`LLMConfigurationError`（缺 API Key 之类，配置问题，重试无用）
  与 `LLMRequestError`（HTTP / 网络 / 响应结构异常，可能值得重试）。两者都继承
  `LLMError`，调用方要区分时按子类捕获。
- **工具调用协议双轨**：支持 native tool calling 的供应方走 `chat_with_tools`；
  不支持的走默认实现——`del tools` 后忽略工具 schema，由 prompt 约定的 JSON 文本
  协议兜底（协议解析在 `agent/tool_call.py`）。因此"传了 tools 却没有 tool_calls
  返回"是合法情况，不是错误。
- **流式与非流式同构**：`chat_streaming` 是流式统一入口，默认实现退化为一次
  非流式调用（整段正文补发为单条 content 增量），`OpenAICompatibleLLM` 覆写为
  真 SSE；聚合出的 `LLMResponse` 与非流式逐字段对齐。SSE 解析细节在
  `llm/streaming.py`（纯函数、无 IO，可独立单测）——本文件只负责网络与组装。
- **请求体字节确定**：payload 以 `sort_keys=True` 序列化，同构请求字节一致，用于
  命中 DeepSeek 前缀缓存（命中价约为未命中价的 3%，见 docs/development-progress.md）。
  改动 payload 构造顺序/字段都会影响缓存命中率。
- 全仓库约束：本层只用标准库（AGENTS.md 第三节）；timeout 必须显式传给 urlopen，
  否则网络挂起会卡死整个 CLI 循环。
"""

import http.client
import json
import re
import uuid
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from llm.streaming import (
    DELTA_CONTENT,
    LLMStreamDelta,
    LLMStreamResult,
    consume_llm_sse_stream,
)


# 纯文本消息：{"role": ..., "content": "..."}，与 OpenAI 兼容协议一致。
Message = dict[str, str]
# 多模态消息：content 可能是字符串，也可能是 [{type: "text"|"image_url", ...}] 列表，
# 因此值类型放宽为 Any（具体形状由供应方与视觉工具共同约定）。
MultimodalMessage = dict[str, Any]


@dataclass
class LLMResponse:
    """一次 LLM 调用的统一返回。

    字段分工：`content` 进主流程；`reasoning_content` / `usage` / `model` /
    `raw_response` 只作观测（trace、cost）；`tool_calls` 只在 native 路径非空。
    """

    content: str
    # 思考模式下的推理文本；不参与工具 JSON 解析与用户可见文本生成。
    reasoning_content: str | None = None
    # 供应方原始 usage（token 明细），交给 cost 层解析，本层不改写。
    usage: dict[str, Any] | None = None
    # 响应里的实际模型名（可能与请求的 model 不同，如别名解析后的结果）。
    model: str | None = None
    # 完整原始响应，仅用于日志/trace 排查，禁止作为业务判据。
    raw_response: dict[str, Any] | None = None
    # 归一化后的扁平工具调用：{"id", "type", "name", "arguments"}（见 _extract_tool_calls）。
    tool_calls: list[dict[str, Any]] | None = None


class LLMError(Exception):
    """Base error for LLM calls."""


class LLMConfigurationError(LLMError):
    """Raised when required LLM configuration is missing."""


class LLMRequestError(LLMError):
    """Raised when an LLM request fails."""


class BaseLLM(ABC):
    """Base class for pluggable LLM providers."""

    @abstractmethod
    def chat(self, messages: list[Message]) -> str:
        """Return the assistant response for a list of chat messages."""

    def chat_with_metadata(self, messages: list[Message]) -> LLMResponse:
        """默认实现：只有纯文本的供应方只需实现 `chat`，元数据留空。

        这样"最小可用客户端"的接入成本只有一个方法，成本记账等附加信息按需补齐。
        """
        return LLMResponse(content=self.chat(messages))

    def chat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Return a response, preferring native structured tool calls when supported."""

        # 默认实现不支持 native tool calling：显式丢弃工具 schema，退回文本 JSON
        # 协议（解析见 agent/tool_call.py）。`del tools` 是刻意的——让"参数被忽略"
        # 在代码里可见，而不是留下未使用的形参。
        del tools
        return self.chat_with_metadata(messages)

    def chat_with_vision(self, messages: list[MultimodalMessage]) -> LLMResponse:
        """Return a response for multimodal (text + image) messages."""
        # 默认不支持视觉：抛 NotImplementedError 而不是静默降级成纯文本，
        # 否则图片会被无声丢弃、模型答出与图无关的内容。
        raise NotImplementedError("当前 LLM 客户端不支持视觉输入。")

    def chat_streaming(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        on_delta: Callable[[LLMStreamDelta], None] | None = None,
    ) -> LLMResponse:
        """流式对话统一入口；默认实现退化为一次非流式调用。

        支持真流式的供应方覆写本方法：增量经 on_delta 逐片回调，返回聚合后的
        完整响应（字段与非流式 LLMResponse 同构）。本默认实现不产出真流式，
        但保证「调用过 chat_streaming 就收到过增量」的下游状态机一致——整段
        正文作为**单条 content 增量**补发。tools 语义与 chat_with_tools 一致：
        None / 空列表表示纯文本对话。
        """
        if tools:
            response = self.chat_with_tools(messages, tools)
        else:
            response = self.chat_with_metadata(messages)
        if on_delta is not None and response.content:
            on_delta(LLMStreamDelta(kind=DELTA_CONTENT, text=response.content))
        return response

    def reply(self, message: str) -> str:
        """单轮问答便捷入口（内部包一条 user 消息）。"""
        return self.chat([{"role": "user", "content": message}])


class OpenAICompatibleLLM(BaseLLM):
    """LLM client for providers that expose OpenAI-compatible chat completions."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str,
        timeout: int = 60,
        reasoning_mode: str = "provider_default",
        reasoning_effort: str | None = None,
        response_postprocess: str = "content_only",
        **extra_body: Any,
    ) -> None:
        # api_key 允许为 None：延迟到真正发起请求时再报配置错误，
        # 这样"没配 Key 也能启动 CLI 并看帮助"。
        self.api_key = api_key
        self.model = model
        # 统一去掉尾部斜杠：拼接 "/chat/completions" 时不会出现双斜杠。
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # reasoning_mode / effort / postprocess 的取值见 docs/config-reference.md
        # `reasoning` 节；三者都原样保存，在 _build_payload 与 _postprocess_content 里生效。
        self.reasoning_mode = reasoning_mode
        self.reasoning_effort = reasoning_effort
        self.response_postprocess = response_postprocess
        # 供应商特有字段（额外 body 参数）经 **extra_body 透传，见 _build_payload 的注意事项。
        self.extra_body = extra_body

    def chat(self, messages: list[Message]) -> str:
        return self.chat_with_metadata(messages).content

    def chat_with_metadata(self, messages: list[dict[str, Any]]) -> LLMResponse:
        return self._chat_with_metadata(messages, tools=None)

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        return self._chat_with_metadata(messages, tools=tools)

    def chat_with_vision(
        self,
        messages: list[MultimodalMessage],
    ) -> LLMResponse:
        # 视觉与工具调用互斥：多模态消息直接走 /chat/completions 且不带 tools
        # （图文理解场景不需要工具，带 schema 反而增加成本与协议风险）。
        return self._chat_with_metadata(messages, tools=None)

    def chat_streaming(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        on_delta: Callable[[LLMStreamDelta], None] | None = None,
    ) -> LLMResponse:
        """SSE 流式调用：增量经 on_delta 逐片回调，返回聚合后的完整响应。

        与非流式路径的契约差异：
        - **超时语义**：urlopen 的 timeout 在流式下约束「每一次 socket 读」而
          非整次响应——流中断（服务端断连 / 读超时）统一转 LLMRequestError，
          半截聚合结果不作为业务判据返回；
        - usage 依赖 stream_options.include_usage（_build_payload 注入）；供应方
          不回 usage 时聚合结果 usage=None，成本层按既有估算兜底；
        - SSE 解析与 tool_calls 分片合并在 `llm/streaming.py`（纯函数）；
          聚合结果的 tool_calls 已按 index 跨片合并为扁平结构。
        """
        # 与 _chat_with_metadata 一致：缺 Key 属配置错误，不重试。
        if not self.api_key:
            raise LLMConfigurationError("缺少 API Key，无法调用 LLM。")

        payload = self._build_payload(messages, tools=tools, stream=True)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            # sort_keys：与非流式同一套字节确定规则（流式多出的字段也按序排列）。
            data=json.dumps(payload, sort_keys=True).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                # 声明期望 SSE：兼容实现按此切换分块传输（非流式不带该头）。
                "Accept": "text/event-stream",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                # 逐行解码后再交给纯函数解析器。按行解码是安全的：UTF-8 多字节
                # 序列不会包含换行字节，行边界不会切断字符；坏字节用替换符兜住
                # （替换后的行 JSON 解析失败会被解析器静默跳过，不炸整条流）。
                lines = (
                    raw.decode("utf-8", errors="replace") for raw in response
                )
                result: LLMStreamResult = consume_llm_sse_stream(
                    lines,
                    on_delta=on_delta,
                )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMRequestError(f"LLM 流式请求失败：HTTP {exc.code} {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMRequestError(f"LLM 流式请求失败：{exc.reason}") from exc
        except (http.client.HTTPException, OSError) as exc:
            # 流中途断开（IncompleteRead / socket 读超时 / 连接重置）。
            # 注意 URLError 也是 OSError 子类，已被上一分支接住；这里只兜真正的
            # 传输中断，避免把「半截结果」当成功返回。
            raise LLMRequestError(f"LLM 流式传输中断：{exc}") from exc

        return LLMResponse(
            content=result.content,
            reasoning_content=result.reasoning_content,
            usage=result.usage,
            # 响应里的 model 优先（别名/路由后的真实模型），聚合不到时回落请求值。
            model=result.model or self.model,
            raw_response=result.raw_response,
            tool_calls=result.tool_calls,
        )

    def list_models(self) -> list[str]:
        """查本供应商当前可用的模型 id 列表（OpenAI 兼容 `GET {base_url}/models`）。

        用途：GUI 的「刷新模型列表」——供应商的模型集会变（新上架 / 下架），
        写死在 config 里的目录会过期，因此需要一条查询通道（调用方见
        `llm/catalog.py`，落盘合并见 `model_switch.py`）。

        契约：
        - 缺 Key 抛 `LLMConfigurationError`（配置问题，重试无用，与 chat 一致）；
        - HTTP / 网络 / 结构异常抛 `LLMRequestError`（消息里带状态码或原因）；
        - 返回**去重排序**的 id 列表；结构不符（没有 data 数组 / 条目没有 id）
          同样算结构异常——宁可报错也不返回半份名单让调用方误写进目录。
        """
        if not self.api_key:
            raise LLMConfigurationError("缺少 API Key，无法查询模型列表。")

        request = urllib.request.Request(
            f"{self.base_url}/models",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMRequestError(f"查询模型列表失败：HTTP {exc.code} {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMRequestError(f"查询模型列表失败：{exc.reason}") from exc
        except (http.client.HTTPException, OSError) as exc:
            raise LLMRequestError(f"查询模型列表传输失败：{exc}") from exc

        try:
            payload = json.loads(body)
            items = payload["data"]
            if not isinstance(items, list):
                raise TypeError("data 不是数组")
            models = [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMRequestError(f"查询模型列表响应结构异常：{exc}") from exc

        return sorted(dict.fromkeys(models))

    def upload_file(
        self,
        file_bytes: bytes,
        filename: str,
        mime_type: str,
        *,
        purpose: str = "user_data",
    ) -> dict[str, Any]:
        """Upload a file and return the provider response containing its id."""
        # 配置问题（而非请求问题）：归为 LLMConfigurationError，调用方不该重试。
        if not self.api_key:
            raise LLMConfigurationError("缺少 API Key，无法上传文件。")

        # 手写 multipart/form-data：本层只用标准库（AGENTS.md 第三节）。
        # boundary 用 "codex" 前缀 + uuid4，保证与文件内容碰撞的概率可忽略。
        boundary = f"codex{uuid.uuid4().hex}"
        parts: list[bytes] = []

        def add_field(name: str, value: str) -> None:
            # 普通表单字段（非文件）：只用于 purpose 这类 ASCII 短值。
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n'
                    "\r\n"
                    f"{value}\r\n"
                ).encode("utf-8")
            )

        # 文件部分：header 与二进制体必须分开 append，避免 bytes 被 decode 破坏。
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {mime_type}\r\n"
                "\r\n"
            ).encode("utf-8")
        )
        parts.append(file_bytes)
        parts.append(b"\r\n")
        add_field("purpose", purpose)
        # 结束分隔符必须以 "--" 结尾，否则服务端会一直等下一段。
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))

        request = urllib.request.Request(
            f"{self.base_url}/files",
            data=b"".join(parts),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # HTTPError 的 body 含服务端错误详情，必须读出来再抛出，否则只剩状态码。
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMRequestError(f"文件上传失败：HTTP {exc.code} {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMRequestError(f"文件上传失败：{exc.reason}") from exc
        except (http.client.HTTPException, OSError) as exc:
            # 同 _chat_with_metadata：读超时 / 传输中断也收敛成 LLMRequestError，
            # 不让裸 TimeoutError 漏给上游（此处与对话路径同日补齐，见该处注释）。
            raise LLMRequestError(f"文件上传传输中断：{exc}") from exc

        if not isinstance(payload, dict):
            raise LLMRequestError("文件上传返回格式不符合预期。")
        return payload

    def _chat_with_metadata(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        # 与 upload_file 一致：缺 Key 属配置错误，不重试。
        if not self.api_key:
            raise LLMConfigurationError("缺少 API Key，无法调用 LLM。")

        payload = self._build_payload(messages, tools=tools)
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            # sort_keys：同构 payload 字节确定，支撑 DeepSeek 前缀缓存命中。
            data=json.dumps(payload, sort_keys=True).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMRequestError(f"LLM 请求失败：HTTP {exc.code} {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMRequestError(f"LLM 请求失败：{exc.reason}") from exc
        except (http.client.HTTPException, OSError) as exc:
            # 响应读取阶段的传输异常（socket 读超时 / IncompleteRead / 连接重置）。
            # 注意 URLError 也是 OSError 子类、已被上一分支接住；TimeoutError 虽属
            # OSError 却不属 URLError，漏出去会让上游见到裸 TimeoutError 而非
            # LLMError 一族（2026-10-10 真实调用实测复现：读超时穿透到 harness）。
            # 与 chat_streaming 的同名兜底对齐。
            raise LLMRequestError(f"LLM 请求传输中断：{exc}") from exc

        # 结构异常统一收敛成 LLMRequestError（而不是 KeyError 泄漏出去）：
        # 上层只需处理 LLMError 一族。
        try:
            message = response_data["choices"][0]["message"]
            raw_content = message.get("content")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMRequestError("LLM 返回格式不符合预期。") from exc

        # content 可能为 None（模型只产出了 tool_calls 或纯 reasoning），归一为空串，
        # 避免 None 在字符串拼接处炸掉。
        if raw_content is None:
            raw_content = ""
        content = self._postprocess_content(str(raw_content))
        reasoning_content = None
        if isinstance(message, dict):
            raw_reasoning = message.get("reasoning_content")
            if raw_reasoning is not None:
                reasoning_content = str(raw_reasoning)

        return LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            usage=response_data.get("usage"),
            # 响应里的 model 优先（别名/路由后的真实模型），缺失时回落请求值。
            model=response_data.get("model", self.model),
            raw_response=response_data,
            tool_calls=_extract_tool_calls(message),
        )

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """构造请求体。

        注意 `**self.extra_body` 放在基础字段之后展开：供应方额外参数若与
        model / messages / stream 同名会**覆盖**它们。这是既有的透传设计（用于下发
        供应方特有开关），改动顺序会影响该行为，也会改变 payload 字节。

        `stream=False`（默认）维持既有非流式请求体**逐字节不变**（前缀缓存基线）；
        `stream=True` 由 `chat_streaming` 使用，并补 `stream_options.include_usage`
        让 usage 随最后一个 chunk 下发（extra_body 已带 stream_options 时以
        extra_body 为准，兼容不支持该字段的供应方自行关闭）。
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            # 默认非流式：循环需要完整 JSON 才能解析工具决策；流式只在
            # chat_streaming 显式开启，开关值不改变非流式请求的字节。
            "stream": bool(stream),
            **self.extra_body,
        }
        # include_usage：usage 在最后一个 chunk 下发（choices 为空），流式聚合器
        # 据此拿到 token 记账数据；供应方经 extra_body 自带时以 extra_body 为准。
        if stream and "stream_options" not in payload:
            payload["stream_options"] = {"include_usage": True}
        # 空列表不发送：不带 tools 字段等同于纯文本请求，可避免部分供应方报错。
        if tools:
            payload["tools"] = tools
        # thinking 只在明确 enabled/disabled 时下发；provider_default 表示完全不提，
        # 由供应方决定默认行为（docs/config-reference.md `reasoning.mode`）。
        if self.reasoning_mode in {"enabled", "disabled"}:
            payload["thinking"] = {"type": self.reasoning_mode}
        # effort 不能与 disabled 同时出现（关闭思考时下发强度会被服务端拒绝）。
        if self.reasoning_effort and self.reasoning_mode != "disabled":
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _postprocess_content(self, content: str) -> str:
        """按 `response_postprocess` 处理正文。

        `content_only`（本类构造参数的默认值）原样返回；`strip_inline_thinking`
        额外剥掉混进正文的 `<think>...</think>`（`config.py` 读取配置时的默认值，
        见 docs/config-reference.md `reasoning.response_postprocess`）。
        """
        if self.response_postprocess == "strip_inline_thinking":
            return _strip_inline_thinking(content).strip()
        return content


class PlaceholderLLM(BaseLLM):
    """Local placeholder used before a real provider is selected."""

    def chat(self, messages: list[Message]) -> str:
        # 显式失败而不是返回假回复：占位实现若"假装能聊"，问题会被拖到很晚才暴露。
        raise NotImplementedError("LLM integration is not configured yet.")


def _strip_inline_thinking(content: str) -> str:
    """移除正文里的 `<think>...</think>` 段。

    非贪婪 + DOTALL + 忽略大小写：一次匹配一对标签（不会跨对吞掉中间正文）。
    只处理成对标签——落单的 `<think>` 无法可靠界定边界，宁可不删。
    """
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)


def _extract_tool_calls(message: Any) -> list[dict[str, Any]] | None:
    """把供应方原始 tool_calls 归一成扁平结构，供 agent 层消费。

    输出的每项固定为 ``{"id", "type", "name", "arguments"}``：name 从
    `function.name` 提上来（agent 层不关心 OpenAI 的嵌套形状），`arguments`
    **保持原始字符串**（JSON 文本），由 `agent.tool_call.decision_from_native_tool_calls`
    负责解析与容错。结构性字段缺失的条目直接跳过；一条也没有时返回 None（而非空列表），
    让调用方用 `if response.tool_calls:` 判断即可。
    """
    if not isinstance(message, dict):
        return None
    raw_tool_calls = message.get("tool_calls")
    if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
        return None
    tool_calls: list[dict[str, Any]] = []
    for item in raw_tool_calls:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not name:
            continue
        tool_calls.append(
            {
                "id": item.get("id"),
                # type 缺失时按 "function" 补默认（OpenAI 兼容协议目前只有这一种）。
                "type": item.get("type") or "function",
                "name": name,
                "arguments": function.get("arguments"),
            }
        )
    return tool_calls or None
