"""OpenAI 兼容 SSE 流式响应的纯函数解析器。

职责边界：本模块只做「字节流 → 增量事件 → 聚合结果」的协议解析——不做网络 IO、
不 import llm 包的任何名字（保持叶子模块地位，避免 base 与 streaming 构成导入
环）。网络部分由 `llm.base.OpenAICompatibleLLM.chat_streaming` 承担：urlopen 拿
到 file-like 响应后逐行解码，交给 `consume_llm_sse_stream`。

SSE 帧格式（OpenAI 兼容 /chat/completions，stream=true）：
- 事件由若干行组成，行以换行结尾（含 CRLF），事件之间以空行分隔；
- ``data: <json>`` 携带一个 chat.completion.chunk；``data: [DONE]`` 表示流结束；
- 以 ``:`` 开头的行是注释（服务端心跳），必须忽略；
- ``event:`` / ``id:`` / ``retry:`` 等字段与本项目无关，忽略。

chunk 内的增量形状（choices[*].delta）：
- ``content`` / ``reasoning_content``：文本增量（null 或缺失视为无增量）；
- ``tool_calls``：分片数组，同一 index 的 id / type / name / arguments 需要
  **跨 chunk 拼接**（id 与 name 通常在首片完整出现，arguments 几乎总是分片
  到达，拼接语义与 OpenAI 参考实现一致）；
- 末尾 chunk 携带 usage（请求带 stream_options.include_usage 时），其 choices
  通常为空数组——不能因为 choices 为空就跳过 usage。

关键设计不变量：
- **宽容不中断**：单个坏 chunk（非 JSON / 结构异常）静默跳过，绝不让它报废
  整轮流式生成；流未收到 [DONE] 就耗尽同样按「服务端正常收尾」处理，返回已
  聚合的部分结果。
- **聚合结果与非流式 LLMResponse 同构**：content / reasoning_content / usage /
  model / tool_calls（扁平结构）逐字段可对齐，上层无需区分流式与流式两轨。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

# LLMStreamDelta.kind 取值（增量事件的最小分类）。
DELTA_CONTENT = "content"
DELTA_REASONING = "reasoning"
DELTA_TOOL_CALL = "tool_call"
DELTA_FINISHED = "finished"

# 流结束哨兵：OpenAI 兼容服务端在最后一个事件发 data: [DONE]。
DONE_SENTINEL = "[DONE]"


@dataclass(frozen=True)
class LLMStreamDelta:
    """一条流式增量（解析器对外产出的最小单元）。

    按 kind 取用字段：
    - content / reasoning：`text` 是本片文本增量，其余字段无意义；
    - tool_call：一片工具调用分片，`tool_index` 标识是第几个调用，
      `tool_id` / `tool_name` / `tool_arguments` 是**本片**带来的片段（不含
      历史累积）；调用方如需完整参数请自行按片拼接；
    - finished：`finish_reason` 是本次生成的停止原因，text 为空。
    """

    kind: str
    text: str = ""
    tool_index: int = -1
    tool_id: str = ""
    tool_name: str = ""
    tool_arguments: str = ""
    finish_reason: str = ""


@dataclass(frozen=True)
class LLMStreamResult:
    """流式聚合结果：字段与 llm.base.LLMResponse 同构（外加 finish_reason）。

    本模块刻意不 import llm.base（避免导入环），由调用方把本对象映射为
    LLMResponse。tool_calls 使用与 llm.base._extract_tool_calls 相同的扁平结构
    ``{"id", "type", "name", "arguments"}``，其中 arguments 保持服务端流出的
    **原始拼接字符串**（JSON 文本），由上层解析；没有工具调用时为 None（与
    「用 if response.tool_calls 判断」的既有契约一致）。

    raw_response 是按非流式形状**合成**的日志载荷（多一个 streamed 标记），
    只作排查用，禁止作为业务判据——流式链路不存在「一份原始响应」可保存。
    """

    content: str = ""
    reasoning_content: str | None = None
    usage: dict[str, Any] | None = None
    model: str | None = None
    finish_reason: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    raw_response: dict[str, Any] | None = None


def iter_sse_data_payloads(lines: Iterable[str]) -> Iterator[str]:
    """从已解码的文本行流中提取 SSE data 载荷；遇到 [DONE] 哨兵立即停止。

    按 SSE 规范处理：空行是事件边界（缓冲中的 data 行以换行连接后作为一帧
    产出）；``:`` 开头的行是注释；其余字段（event/id/retry）忽略；行尾的
    回车符剥掉，保证 CRLF 行尾的服务端也能解析。行流耗尽时若有未终结的
    缓冲，作为最后一帧产出（对未发 [DONE] 就断流的服务端保持宽容）。
    """
    buffered: list[str] = []
    for line in lines:
        line = line.rstrip("\r\n")
        if not line:
            if buffered:
                yield "\n".join(buffered)
                buffered.clear()
            continue
        if line.startswith(":"):
            continue
        field_name, _, value = line.partition(":")
        if field_name != "data":
            continue
        # SSE 规范：冒号后紧跟的一个空格属于「字段名: 值」分隔符，不属于值。
        if value.startswith(" "):
            value = value[1:]
        if value.strip() == DONE_SENTINEL:
            return
        buffered.append(value)
    if buffered:
        yield "\n".join(buffered)


def parse_stream_payload(payload: str) -> dict[str, Any] | None:
    """把一帧 SSE data 载荷解析成 JSON 对象；解析失败返回 None（宽容跳过）。

    流式链路上任何单个坏帧都不该让整轮生成报废：非 dict 的合法 JSON
    （数组 / 字符串等）同样按 None 处理，由调用方静默跳过。
    """
    try:
        parsed = json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def consume_llm_sse_stream(
    lines: Iterable[str],
    *,
    on_delta: Callable[[LLMStreamDelta], None] | None = None,
) -> LLMStreamResult:
    """消费 SSE 文本行流：逐增量回调 on_delta，并聚合为最终结果（纯函数，无 IO）。

    `lines` 是**已解码**的文本行（是否带行尾换行皆可）。聚合语义：
    - content / reasoning：字符串拼接；
    - tool_calls：按 index 聚合，id / type 取首个非空值，name / arguments 跨片
      拼接；最终 name 为空的调用整体丢弃（与 llm.base._extract_tool_calls 的
      「无名调用跳过」一致）；
    - usage / model：取最后一个非空值（usage chunk 在流末尾且 choices 为空）；
    - finish_reason：取第一个非空值，并恰好产出一条 finished 增量。

    on_delta 同步内联调用（harness 的 event_sink 同为同步约定）；注入 None 时
    只聚合、不发增量。
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    # tool_index -> 累积缓冲（id/type 取首片，name/arguments 跨片拼接）。
    tool_acc: dict[int, dict[str, str]] = {}
    usage: dict[str, Any] | None = None
    model: str | None = None
    finish_reason: str | None = None
    finished_emitted = False

    def emit(delta: LLMStreamDelta) -> None:
        if on_delta is not None:
            on_delta(delta)

    for payload in iter_sse_data_payloads(lines):
        chunk = parse_stream_payload(payload)
        if chunk is None:
            continue

        chunk_model = chunk.get("model")
        if isinstance(chunk_model, str) and chunk_model:
            model = chunk_model
        chunk_usage = chunk.get("usage")
        if isinstance(chunk_usage, dict):
            usage = chunk_usage

        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue

            delta_obj = choice.get("delta")
            if isinstance(delta_obj, dict):
                text = delta_obj.get("content")
                if isinstance(text, str) and text:
                    content_parts.append(text)
                    emit(LLMStreamDelta(kind=DELTA_CONTENT, text=text))
                reasoning = delta_obj.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_parts.append(reasoning)
                    emit(LLMStreamDelta(kind=DELTA_REASONING, text=reasoning))
                fragments = delta_obj.get("tool_calls")
                if isinstance(fragments, list):
                    for fragment in fragments:
                        if not isinstance(fragment, dict):
                            continue
                        raw_index = fragment.get("index")
                        index = raw_index if isinstance(raw_index, int) else 0
                        acc = tool_acc.setdefault(
                            index,
                            {"id": "", "type": "", "name": "", "arguments": ""},
                        )
                        function = fragment.get("function")
                        function = (
                            function if isinstance(function, dict) else {}
                        )
                        frag_id = fragment.get("id")
                        frag_type = fragment.get("type")
                        name_part = (
                            function.get("name")
                            if isinstance(function.get("name"), str)
                            else ""
                        )
                        args_part = (
                            function.get("arguments")
                            if isinstance(function.get("arguments"), str)
                            else ""
                        )
                        if isinstance(frag_id, str) and frag_id and not acc["id"]:
                            acc["id"] = frag_id
                        if (
                            isinstance(frag_type, str)
                            and frag_type
                            and not acc["type"]
                        ):
                            acc["type"] = frag_type
                        if name_part:
                            acc["name"] += name_part
                        if args_part:
                            acc["arguments"] += args_part
                        if name_part or args_part or frag_id:
                            emit(
                                LLMStreamDelta(
                                    kind=DELTA_TOOL_CALL,
                                    tool_index=index,
                                    tool_id=(
                                        frag_id if isinstance(frag_id, str) else ""
                                    ),
                                    tool_name=name_part,
                                    tool_arguments=args_part,
                                )
                            )

            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason and finish_reason is None:
                finish_reason = reason
                if not finished_emitted:
                    finished_emitted = True
                    emit(
                        LLMStreamDelta(
                            kind=DELTA_FINISHED,
                            finish_reason=reason,
                        )
                    )

    tool_calls: list[dict[str, Any]] | None = None
    if tool_acc:
        normalized: list[dict[str, Any]] = []
        for index in sorted(tool_acc):
            acc = tool_acc[index]
            if not acc["name"]:
                # 与 _extract_tool_calls 一致：无名调用无法执行也无法回灌，跳过。
                continue
            normalized.append(
                {
                    "id": acc["id"],
                    "type": acc["type"] or "function",
                    "name": acc["name"],
                    "arguments": acc["arguments"],
                }
            )
        if normalized:
            tool_calls = normalized

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    # 按非流式形状合成 raw_response（仅日志用，见 LLMStreamResult 说明）。
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    raw_response: dict[str, Any] = {
        "streamed": True,
        "model": model,
        "choices": [
            {
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
    return LLMStreamResult(
        content=content,
        reasoning_content=reasoning or None,
        usage=usage,
        model=model,
        finish_reason=finish_reason,
        tool_calls=tool_calls,
        raw_response=raw_response,
    )
