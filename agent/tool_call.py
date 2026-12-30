"""LLM 输出 → ToolDecision 的解析适配层（协议对象已归 harness.protocol）。

边界（WP2）：ToolCall / ToolDecision / tool_call_signature / stable_request_id
是协议数据，定义在 `harness.protocol`；本模块只保留“把模型文本或 native
tool_calls 解析成协议对象”的适配逻辑，并把协议对象**惰性再导出**，保证旧
import 路径（`from agent.tool_call import ToolCall`）继续可用。

为什么再导出是惰性的：`harness/__init__.py` 会拉起 `harness.decision`，而后者
按设计仍 import 本模块的解析函数（适配层）。若本模块在导入期就 import
`harness.protocol`，就会形成 `agent.tool_call → harness → harness.decision →
agent.tool_call` 的导入环。惰性再导出让本模块保持“只依赖 llm.json_repair”
的叶子地位，导入方向单向、无环。协议对象仍是同一个对象（不是副本），
`isinstance` 不会失效。
"""

from __future__ import annotations

import json
from typing import Any

from llm.json_repair import (
    JSONRepairError,
    MultipleJSONObjectsError,
    NoJSONObjectError,
    json_loads_single_object,
    json_loads_objects,
)

# 从 harness.protocol 惰性再导出的协议对象名（见模块 docstring）。
_PROTOCOL_REEXPORTS = frozenset(
    {
        "ToolCall",
        "ToolDecision",
        "stable_request_id",
        "tool_call_signature",
    }
)


def __getattr__(name: str) -> Any:
    # 只在被访问到的那一刻才 import harness.protocol（见模块 docstring 的导入环说明）；
    # 解析结果写回 globals()，因此同一个名字最多触发一次真实导入。
    if name in _PROTOCOL_REEXPORTS:
        from harness.protocol import (
            ToolCall,
            ToolDecision,
            stable_request_id,
            tool_call_signature,
        )

        exports = {
            "ToolCall": ToolCall,
            "ToolDecision": ToolDecision,
            "stable_request_id": stable_request_id,
            "tool_call_signature": tool_call_signature,
        }
        value = exports[name]
        globals()[name] = value  # 缓存，后续访问不再走 __getattr__。
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    # 目录里必须显式补上惰性名字：否则 `from agent.tool_call import *`、
    # IDE 补全与 help() 都看不到再导出对象（它们不经过 __getattr__）。
    return sorted({*globals(), *_PROTOCOL_REEXPORTS})


# 工具协议的合法 type 取值。JSON 对象只有带上其中之一（或非空 tool_name）
# 才算"在说协议"；否则视为模型直接说话（见 parse_tool_decision 的降级规则）。
_PROTOCOL_DECISION_TYPES = frozenset({"tool_call", "final_response"})

# final_response 载荷里 content 缺失时的常见别名字段（协议记忆不牢的模型
# 会把终答写进这些键；content 落空会让已完成的回答变成"空回复"）。
_FINAL_CONTENT_FALLBACK_KEYS = ("message", "text", "answer", "response", "reply")


def _has_protocol_marker(payload: dict[str, Any]) -> bool:
    """判断一个 JSON 对象是否带有工具协议的意图标记。

    标记只有两个：`type` 是合法协议值，或存在非空 `tool_name`（type 写错但
    tool_name 在，仍是"想调工具"，要走严格路径修复）。两者都没有的 JSON
    （如模型答案里引用的 `{"summary": ...}`、JSON Schema 的
    `{"type": "object", ...}`）不是协议对象——把它判成"协议 type 无效"会让
    模型的正常回答走进修复重试循环直至整轮判死（2026-10 web GUI 实测），
    这里按普通文本回复降级。
    """
    decision_type = str(payload.get("type") or "").strip()
    if decision_type in _PROTOCOL_DECISION_TYPES:
        return True
    return bool(str(payload.get("tool_name") or "").strip())


def _final_content_from_payload(payload: dict[str, Any]) -> tuple[str, str]:
    """从 final_response 载荷取 content；缺失时按常见别名字段兜底。

    返回 (content, salvage_reason)：别名兜底命中时 salvage_reason 非空，由
    调用方并入 repair_reason。只取字符串值，不猜测嵌套结构。
    """
    content = str(payload.get("content") or "").strip()
    if content:
        return content, ""
    for key in _FINAL_CONTENT_FALLBACK_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return (
                value.strip(),
                f"final_response 缺少 content，已改用字段 {key} 的文本。",
            )
    return "", ""


def parse_tool_decision(response: str) -> ToolDecision:
    """把模型返回的**文本**（JSON 工具协议）解析成一条 ToolDecision。

    这是文本协议路径的唯一入口，行为约定：

    - 永远返回 ToolDecision，不抛异常：协议错误降级为
      `type="invalid_tool_decision"` 并带中文 `error`，由上层决定是否重试；
    - 完全没有 JSON 对象时视为模型直接说话，降级为 `final_response`
      （模型偶尔会不按协议输出纯文本答案）；
    - JSON 对象**不含任何协议字段**（type 不是合法协议值且无 tool_name）时
      同样视为模型直接说话——答案里引用的配置/Schema/数据对象不是协议尝试，
      判成"协议 type 无效"只会让一次普通回答触发修复重试直至判死；
    - 出现多个 JSON 对象时交给 `_parse_multiple_tool_decisions`，以支持
      模型把多个 tool_call 分行输出（DeepSeek 等文本协议常见形态）；
    - `repair_reason` 记录解析期的宽容修复，非空即表示"这条决策是勉强读出来的"，
      上层据此计入 trace 而不必自己判断。
    """
    try:
        payload, repair_result = json_loads_single_object(response)
    except MultipleJSONObjectsError as exc:
        # 多对象不是错误，而是"模型输出了多个 tool_call"的合法形态，转交专门分支。
        # 注意：MultipleJSONObjectsError / NoJSONObjectError 都是 JSONRepairError
        # 的子类，所以这两个 except 必须排在 JSONRepairError 之前，否则永远不命中。
        return _parse_multiple_tool_decisions(response)
    except json.JSONDecodeError as exc:
        # JSONDecodeError 也是 ValueError 子类，与 JSONRepairError 无继承关系，
        # 这里单独兜住"括号/引号坏了"的语法错，给出可操作的中文提示。
        return ToolDecision(
            type="invalid_tool_decision",
            content=response.strip(),
            error=_format_json_protocol_error(exc),
        )
    except NoJSONObjectError:
        # 没有任何 JSON：按"模型直接回答"处理，而不是报协议错——否则一次纯文本
        # 回复会触发无谓的协议重试，把用户的问题问第二遍。
        return ToolDecision(type="final_response", content=response.strip())
    except JSONRepairError as exc:
        return ToolDecision(
            type="invalid_tool_decision",
            content=response.strip(),
            error=str(exc),
        )

    decision_type = str(payload.get("type") or "").strip()
    if decision_type == "final_response":
        content, salvage_reason = _final_content_from_payload(payload)
        return ToolDecision(
            type="final_response",
            content=content,
            repair_reason=_append_repair_reason(
                repair_result.repair_reason,
                salvage_reason,
            ),
        )

    if decision_type == "tool_call":
        tool_call, repair_reason = _tool_call_from_payload(
            payload,
            repair_result,
        )
        if not tool_call.tool_name:
            # 与多对象分支对齐：缺工具名无法执行也无法安全跳过（跳过会让
            # 模型对"到底跑了几步"产生错误认知），直接整条判无效要求重出。
            # 此前单对象路径漏了这道检查，空 tool_name 会一路漏到执行层报
            # "找不到工具："——对模型是误导性反馈。
            return ToolDecision(
                type="invalid_tool_decision",
                content=response.strip(),
                error="tool_call 缺少 tool_name。",
            )
        return ToolDecision(
            type="tool_call",
            repair_reason=repair_reason,
            tool_call=tool_call,
        )

    if not _has_protocol_marker(payload):
        # 无任何协议标记的 JSON（模型答案里引用的配置 / JSON Schema / 数据
        # 对象等）：不是协议尝试，按"模型直接说话"降级为 final_response，
        # 原文原样输出。判成"协议 type 无效"会让一次普通回答触发协议修复
        # 重试，耗尽后整轮判死——用户收不到任何回答（2026-10 web GUI 实测）。
        return ToolDecision(
            type="final_response",
            content=response.strip(),
            repair_reason=(
                "响应中的 JSON 不含工具协议字段（type/tool_name），"
                "已按普通文本回复处理。"
            ),
        )

    # 有协议意图（如带 tool_name 但 type 写错）但字段不合法：宁可让上层重问
    # 一次模型，也不要用猜测的 type 去执行工具。
    return ToolDecision(
        type="invalid_tool_decision",
        content=response.strip(),
        error=f"工具协议 type 无效：{decision_type or '<empty>'}。",
    )


def _parse_multiple_tool_decisions(response: str) -> ToolDecision:
    """解析"一条回复里出现多个 JSON 对象"的宽容分支。

    逐对象分类（tool_call / final_response / 非协议对象）后按以下规则收敛
    （顺序即优先级）：

    - 含任意 tool_call → 返回一条 tool_call 决策，`tool_calls` 是全部调用、
      `tool_call` 只是第一个（兼容旧单调用消费方）；混入的 final_response 与
      非协议对象被忽略并记入 repair_reason；
    - 只有 final_response → 取第一个（多个时记 repair_reason），非协议对象
      同样忽略并记录；
    - **全部**对象都无协议标记（type 不是合法协议值且无 tool_name，如答案里
      引用的多个 JSON 片段）→ 整条按"模型直接说话"降级为 final_response，
      原文原样输出，不走协议修复；
    - 出现"type 无效但带 tool_name"的对象、或 tool_call 缺 tool_name → 整条
      判无效，不做部分执行（部分执行会让模型对"到底跑了几步"产生错误认知）。
    """
    try:
        objects = json_loads_objects(response)
    except (JSONRepairError, json.JSONDecodeError) as exc:
        return ToolDecision(
            type="invalid_tool_decision",
            content=response.strip(),
            error=str(exc),
        )

    tool_calls: list[ToolCall] = []
    final_responses: list[dict[str, Any]] = []
    non_protocol_count = 0
    repair_reasons: list[str] = []
    ignored_final_response = False
    for payload, repair_result in objects:
        decision_type = str(payload.get("type") or "").strip()
        if decision_type == "tool_call":
            tool_call, repair_reason = _tool_call_from_payload(payload, repair_result)
            if not tool_call.tool_name:
                # 缺工具名时无法执行、也无法安全跳过（跳过会让 tool_calls 与
                # 模型的预期错位），直接整条判无效要求重出。
                return ToolDecision(
                    type="invalid_tool_decision",
                    content=response.strip(),
                    error="多个 tool_call 中存在缺少 tool_name 的对象。",
                )
            tool_calls.append(tool_call)
            # 逐对象收集修复原因，最后去重合并（同一原因可能重复出现多次）。
            if repair_reason:
                repair_reasons.append(repair_reason)
        elif decision_type == "final_response":
            # 先记录下来，等扫完全部对象再决定取舍：只要存在 tool_call，
            # 这里的 final_response 就会被丢弃并记入 repair_reason。
            ignored_final_response = True
            final_responses.append(payload)
        elif _has_protocol_marker(payload):
            # type 无效但带 tool_name：这是一次"想调工具"的协议尝试，宁可
            # 重问一次模型，也不要猜测执行。
            return ToolDecision(
                type="invalid_tool_decision",
                content=response.strip(),
                error=f"工具协议 type 无效：{decision_type or '<empty>'}。",
            )
        else:
            # 无协议标记的 JSON（答案里引用的配置/数据对象）：不是协议对象，
            # 收进桶里等扫完后统一取舍。
            non_protocol_count += 1

    ignored_note = (
        f"已忽略 {non_protocol_count} 个不含协议字段（type/tool_name）的 JSON 对象。"
        if non_protocol_count
        else ""
    )

    if tool_calls:
        if ignored_final_response:
            repair_reasons.append(
                "已忽略混入的 final_response；一条回复不能同时包含 tool_call 和 final_response。"
            )
        if ignored_note:
            repair_reasons.append(ignored_note)
        return ToolDecision(
            type="tool_call",
            # 单调用字段取第一个：旧消费方只读 tool_call，新消费方读 tool_calls。
            tool_call=tool_calls[0],
            tool_calls=tuple(tool_calls),
            repair_reason="；".join(dict.fromkeys(repair_reasons)),
            ignored_final_response=ignored_final_response,
        )

    if final_responses:
        first_final = final_responses[0]
        content, salvage_reason = _final_content_from_payload(first_final)
        reasons = []
        if len(final_responses) > 1:
            reasons.append("检测到多个 final_response，仅保留第一个。")
        if ignored_note:
            reasons.append(ignored_note)
        if salvage_reason:
            reasons.append(salvage_reason)
        return ToolDecision(
            type="final_response",
            content=content,
            repair_reason="；".join(reasons),
        )

    if non_protocol_count:
        # 所有对象都无协议标记：整条是"模型在说话"（答案里引用了 JSON 片段），
        # 原文原样作为终答，不走协议修复。
        return ToolDecision(
            type="final_response",
            content=response.strip(),
            repair_reason=(
                "响应中的 JSON 不含工具协议字段（type/tool_name），"
                "已按普通文本回复处理。"
            ),
        )

    return ToolDecision(
        type="invalid_tool_decision",
        content=response.strip(),
        error="没有找到可执行的 tool_call 或 final_response。",
    )


def _tool_call_from_payload(
    payload: dict[str, Any],
    repair_result: Any,
) -> tuple[ToolCall, str]:
    """从单个 JSON 对象构造 ToolCall，并归一化 reason 的位置。

    容错点：模型常把 `reason` 写进 `arguments` 而不是顶层。这里把内层 reason
    提升到 ToolCall.reason（顶层已有值时仍以顶层为准），并从参数里删掉它——
    否则这个纯展示字段会被当成工具参数传下去，参数校验会直接失败。
    返回 (ToolCall, repair_reason)；本函数不抛异常，字段类型不对时按缺省值处理。

    注意 `arguments` 先 `dict(...)` 复制再改，绝不动调用方传进来的 payload。
    """
    arguments = payload.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    else:
        arguments = dict(arguments)
    reason = str(payload.get("reason") or "").strip()
    nested_reason = arguments.get("reason")
    if isinstance(nested_reason, str):
        # 只处理字符串形态的嵌套 reason；其它类型保持原样留在 arguments 里，
        # 让工具自己的参数校验去报错，避免这里悄悄吞掉模型传错的参数。
        arguments.pop("reason", None)
        if not reason:
            reason = nested_reason.strip()
        repair_reason = _append_repair_reason(
            repair_result.repair_reason,
            "已将 arguments.reason 归一化为 tool_call 顶层 reason。",
        )
    else:
        repair_reason = repair_result.repair_reason
    # `next_step` 与 `reason` 是同一处境：它是旧嵌入式决策（next_step director）遗留的
    # 协议字段，新循环没有任何消费者，但 prompt 仍可能要求模型带上它。若残留在
    # `arguments` 里，多数工具 schema 的 `additionalProperties: false` 会让参数校验
    # **直接失败**。native 路径（`decision_from_native_tool_calls`）早已这样取出，
    # 文本路径此前漏了 —— 这里补上，两条路径对同一逻辑调用得到一致结果。
    next_step = str(arguments.pop("next_step", "") or "").strip()
    return (
        ToolCall(
            tool_name=str(payload.get("tool_name") or "").strip(),
            arguments=arguments,
            reason=reason,
            intent=str(payload.get("intent") or "").strip(),
            next_step=next_step,
        ),
        repair_reason,
    )


def decision_from_native_tool_calls(
    tool_calls: list[dict],
    reasoning_content: str | None,
) -> ToolDecision:
    """把 native tool calling 的 tool_calls 列表转成 ToolDecision。

    tool_calls 元素使用 ``llm.base._extract_tool_calls`` 归一化后的扁平结构：
    ``{"id", "type", "name", "arguments"}``。模型下发的 ``id`` 保留为
    ToolCall.request_id，供后续观测回灌引用同一请求。

    与文本 JSON 路径的区别：native 路径下 `arguments` 由服务端保证是 JSON 文本，
    但为防供应方返回半截字符串，解析失败时降级为 `{}` 而不是整条判无效——工具
    自己的参数校验会给出更准确的缺参提示。`reasoning_content` 整体作为 reason
    （reasoning 模式下模型不在 arguments 里写 reason）。
    """
    calls: list[ToolCall] = []
    for item in tool_calls:
        name = str(item.get("name") or "").strip()
        if not name:
            # 无名调用无法执行也无法回灌，直接跳过（不判无效，避免一个坏项
            # 连带废掉同一批里其它可用调用）。
            continue
        raw_arguments = item.get("arguments")
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                arguments = {}
        elif isinstance(raw_arguments, dict):
            arguments = dict(raw_arguments)
        else:
            arguments = {}
        # 顶层不是对象的 JSON（如 `[1,2]`、`"x"`）同样归一为 `{}`。
        if not isinstance(arguments, dict):
            arguments = {}
        # next_step 是旧嵌入式决策（next_step director）遗留的协议字段：新循环
        # 没有任何消费者，但模型可能仍把它塞进参数。这里取出来挂到 ToolCall 上，
        # 保证它不会作为工具参数被下发（否则参数校验必失败）。
        next_step = str(arguments.pop("next_step", "") or "").strip()
        calls.append(
            ToolCall(
                tool_name=name,
                arguments=arguments,
                reason=str(reasoning_content or "").strip(),
                # 注：intent 取的是工具名本身（不是模型自述意图），仅作占位展示。
                intent=str(item.get("name") or "").strip(),
                next_step=next_step,
                request_id=str(item.get("id") or "").strip(),
            )
        )
    if not calls:
        # 本路径只在服务端确实返回了非空 tool_calls 时才被调用；全被过滤说明
        # 数据不可用，降级为空 final_response 让上层收尾，而不是报协议错。
        return ToolDecision(type="final_response", content="")
    return ToolDecision(
        type="tool_call",
        tool_call=calls[0],
        tool_calls=tuple(calls),
    )


def _format_json_protocol_error(error: json.JSONDecodeError) -> str:
    """把 JSONDecodeError 转成"模型能照做"的中文修复提示。

    "Extra data" 是最常见的形态（多个对象用逗号拼接、JSON 后面又跟了解释），
    单独给出针对性措辞；其余错误保留原始 msg 便于排查。
    """
    if error.msg == "Extra data":
        return (
            "检测到多个 JSON 对象或 JSON 之后存在额外内容。"
            "请确保每个 tool_call 都是独立且合法的 JSON 对象，并用换行分隔；"
            "不要用逗号拼接，也不要混入 final_response。"
        )
    return f"工具协议 JSON 无效：{error.msg}。"


def _append_repair_reason(existing: str, reason: str) -> str:
    """把新的修复原因追加到已有原因串上（空值视为无原因，不产生前导分隔符）。"""
    existing = str(existing or "").strip()
    if not existing:
        return reason
    return f"{existing}；{reason}"
