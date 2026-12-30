"""harness 协议层：统一消息模型与决策协议（重构阶段 1）。

目标（内部重构记录 阶段 1）：
- 把循环中散落的 list[dict] 消息提升为类型化对象：UserMessage /
  SystemMessage / AssistantMessage / ToolObservation；
- AssistantMessage 携带模型的真实 tool_requests 与完整决策，不再用
  “已调用工具 X” 合成文本替代；
- ToolObservation 绑定 tool_call_id/status/error/data/content，为后续
  独立 observation 角色回灌打基础；
- DecisionSet 显式区分 final_response / tool_requests / invalid / mixed；
- LoopEvent / LoopResult 提供最小编解码。

协议归属（WP2）：核心协议对象 ToolCall / ToolDecision 及它们的稳定标识函数
定义在本模块，`agent.tool_call` 只保留 LLM 输出解析适配（parse_tool_decision
等）并在此再导出，避免 harness → agent 的反向依赖。

本阶段只新增数据模型与转换，不改变旧 runner 的 public 行为；旧解析函数
（agent.tool_call.parse_tool_decision 等）保持可用，由 harness.decision 的
DecisionAdapter 包装复用。
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

# 角色常量：与 OpenAI 兼容协议保持一致。
ROLE_USER = "user"
ROLE_SYSTEM = "system"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool"


@dataclass(frozen=True)
class ToolCall:
    """一次工具调用请求（协议数据，非解析逻辑）。

    字段语义：`reason` / `intent` 是模型自述的“为什么调、想达成什么”，只用于展示
    与 trace，不参与执行；`next_step` 是旧嵌入式决策（next_step director）遗留的
    协议字段——新循环语义下**没有任何消费者**（grep 可验证：仅解析与序列化路径
    出现），保留它只为兼容既有构造与序列化，不要据此实现任何收敛逻辑。
    """

    tool_name: str
    arguments: dict[str, Any]
    reason: str = ""
    intent: str = ""
    next_step: str = ""
    # 稳定的请求标识（阶段 1 先落字段）：
    # - native tool calling 路径保留模型下发的 id；
    # - JSON 文本路径由 decision 层用 stable_request_id(...) 生成；
    # 后续阶段以 request_id 引用观测回灌并替代 tool_call_signature 去重。
    request_id: str = ""


@dataclass(frozen=True)
class ToolDecision:
    """文本 JSON 协议下的一次决策解析结果（LLM 解析层的中间产物）。

    这是 `agent.tool_call.parse_tool_decision` 的返回类型，harness 侧只经
    `DecisionAdapter._from_tool_decision` 读它并映射为 DecisionSet，循环逻辑不应
    直接依赖本类型。`type` 取 final_response / tool_call / invalid_tool_decision；
    `repair_reason` 记录解析器做过的宽容修复（如 JSON 串内未转义控制字符），供上层
    判断这条决策是否“勉强可读”。
    """

    type: str
    content: str = ""
    tool_call: ToolCall | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    error: str = ""
    repair_reason: str = ""
    ignored_final_response: bool = False


def tool_call_signature(tool_call: ToolCall) -> str:
    """工具名 + 排序归一化参数构成的稳定签名（去重键的兜底形式）。

    归一化 = `sort_keys=True` + 紧凑分隔符：参数书写顺序、空格差异不影响签名，
    因此模型两次用不同键序表达同一调用会被判为重复。正常路径以 `request_id` 为
    去重键，本函数只在它缺失时兜底。
    """
    normalized_arguments = json.dumps(
        tool_call.arguments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{tool_call.tool_name}:{normalized_arguments}"


def stable_request_id(tool_call: ToolCall) -> str:
    """为没有模型下发 id 的 ToolCall 生成稳定的请求标识。

    由 ``tool_call_signature``（工具名 + 排序归一化的参数）派生，保证相同
    逻辑调用在 JSON 文本路径与 native tool calling 路径产出同一个 id。
    """
    digest = hashlib.sha256(
        tool_call_signature(tool_call).encode("utf-8")
    ).hexdigest()[:16]
    return f"call_{digest}"


# DecisionSet.kind 取值。
DECISION_FINAL_RESPONSE = "final_response"
DECISION_TOOL_REQUESTS = "tool_requests"
DECISION_INVALID = "invalid"
DECISION_MIXED = "mixed"
DECISION_KINDS = {
    DECISION_FINAL_RESPONSE,
    DECISION_TOOL_REQUESTS,
    DECISION_INVALID,
    DECISION_MIXED,
}

# LoopEvent.kind 常用取值（阶段 1 不强制枚举，供文档与测试引用）。
EVENT_LLM_START = "llm_start"
EVENT_LLM_END = "llm_end"
# LLM 流式增量（P1）：只经 event_sink 实时外发，**不进**事件表 —— 逐 token
# 事件一旦落表会放大 LoopRun 体积并破坏 LoopState 的 event_log_pos 续跑位标。
# payload 约定：kind（content/reasoning/tool_call/finished/reset）/ text /
# tool_index / tool_id / tool_name / tool_arguments / finish_reason /
# repair_attempt / reset，增量来源编码见 llm.streaming.LLMStreamDelta。
EVENT_LLM_DELTA = "llm_delta"
EVENT_TOOL_START = "tool_start"
EVENT_TOOL_END = "tool_end"
EVENT_PERMISSION_REQUEST = "permission_request"
EVENT_DECISION = "decision"
EVENT_VERIFICATION = "verification"

# LoopResult.stop_reason 常用取值，对齐 AgentRunResult.stop_reason。
STOP_FINAL_RESPONSE = "final_response"
STOP_PENDING_CONFIRMATION = "pending_confirmation"
STOP_PENDING_MORE_STEPS = "pending_more_steps"
STOP_INVALID_TOOL_DECISION = "invalid_tool_decision"
STOP_LOOP_EXHAUSTED = "loop_exhausted"
# 用户在轮内取消（GUI 的"停止生成"）。取消在**步与步之间**生效：已经发出的那次
# LLM / 工具调用会跑完，但不会再发起新的调用；上层把该轮按"未完成"处理
# （不写会话记录、不跑收尾钩子）。
STOP_CANCELLED = "cancelled"
# 以下两个是旧 runner 的停止原因，保留常量只为不断掉外部引用；当前 LoopEngine
# 不产出它们（步数上限统一用 loop_exhausted，验证不通过也不终止循环）。
STOP_MAX_TOOL_STEPS = "max_tool_steps"
STOP_VERIFICATION_FAILED = "verification_failed"


def tool_call_to_dict(call: ToolCall) -> dict[str, Any]:
    """`ToolCall` → 可落盘/可入事件的 dict（**唯一**一份序列化实现）。

    字段必须与 `ToolCall` 定义一一对应：新增或改名一个字段就要在这里补一行，
    否则落盘与事件里的请求会**静默丢字段**。`harness/pending.py` 的
    `LoopState` 持久化也用它（此前两处各写一份同构实现，靠注释约定同步）。
    """
    return {
        "tool_name": call.tool_name,
        "arguments": dict(call.arguments or {}),
        "reason": call.reason,
        "intent": call.intent,
        "next_step": call.next_step,
        "request_id": call.request_id,
    }


def tool_call_from_dict(payload: dict[str, Any]) -> ToolCall:
    """`tool_call_to_dict` 的逆操作；缺键取默认值、非 dict 的 `arguments` 退化成 {}。

    `arguments` 那一条是刻意的容错：旧快照里它可能是字符串或 null，直接
    `dict(...)` 会在恢复时炸掉整条记录。
    """
    data = dict(payload or {})
    arguments = data.get("arguments")
    return ToolCall(
        tool_name=str(data.get("tool_name") or ""),
        arguments=dict(arguments) if isinstance(arguments, dict) else {},
        reason=str(data.get("reason") or ""),
        intent=str(data.get("intent") or ""),
        next_step=str(data.get("next_step") or ""),
        request_id=str(data.get("request_id") or ""),
    )


def canonical_message(message: Any) -> dict[str, Any]:
    """把 dict 或 harness 协议消息规整为规范消息 dict（深拷贝、不共享引用）。

    深拷贝是刻意的：上下文对外只暴露快照视图，任何一处共享引用都会让
    "stable_prefix 字节不可变"这条不变量从背后被破坏。

    本函数是**唯一**一份实现：`harness/context.py` 与 `harness/conversation.py`
    都从这里导入（此前两处各写了一份同构实现，漂移会让落盘字节与下发字节不一致
    —— 那正是记录层不变量 I2 要守的东西）。放在 `protocol` 是因为它是**叶子**模块
    （只 import 标准库），context 与 conversation 都已 import 它，下移后两侧都无需
    反向依赖，也不再需要"为避免导入环而复制一份"。
    """
    if isinstance(message, dict):
        return copy.deepcopy(dict(message))
    to_message = getattr(message, "to_message", None)
    if callable(to_message):
        return dict(to_message())
    raise TypeError(f"无法规整为消息 dict：{type(message)!r}")



@dataclass(frozen=True)
class ToolObservation:
    """工具执行观测：绑定到一次 ToolCall 的 request_id。

    status 取值：success / error / denied（阶段 1 定义语义，后续阶段扩展）。
    """

    tool_call_id: str
    tool_name: str = ""
    status: str = "success"
    content: str = ""
    error: str = ""
    data: dict[str, Any] | None = None
    role: ClassVar[str] = ROLE_TOOL

    def to_message(self) -> dict[str, str]:
        # 失败观测也必须带内容：content 为空时回灌 error 文本，既满足服务端
        # “role=tool 消息必须回应前面的 tool_call”的校验，也让模型看得到失败原因。
        return {
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "content": self.content or self.error,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "status": self.status,
            "content": self.content,
            "error": self.error,
            "data": dict(self.data) if self.data is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ToolObservation":
        data = dict(payload or {})
        raw_data = data.get("data")
        return cls(
            tool_call_id=str(data.get("tool_call_id") or ""),
            tool_name=str(data.get("tool_name") or ""),
            status=str(data.get("status") or "success"),
            content=str(data.get("content") or ""),
            error=str(data.get("error") or ""),
            data=dict(raw_data) if isinstance(raw_data, dict) else None,
        )


@dataclass(frozen=True)
class DecisionSet:
    """对一次 LLM 输出的分类结果。

    kind 取值见 DECISION_KINDS：
    - final_response：纯文本终答；
    - tool_requests：本轮请求执行一个或多个工具；
    - invalid：协议无法解析，error 给出原因；
    - mixed：tool_call 与 final_response 混在同一输出中（不再静默丢弃，
      由 ignored_final_response 显式记录“final 已被忽略”）。
    """

    kind: str
    final_response: str = ""
    tool_requests: tuple[ToolCall, ...] = ()
    error: str = ""
    repair_reason: str = ""
    ignored_final_response: bool = False
    raw: str = ""
    # 回灌 wire 时这条助手消息的正文。native tool calling 下模型可以在请求工具的同时
    # 说话（"我先看一下文件"），那部分正文必须留在流里——否则下一轮模型看不到自己
    # 上一步说过什么。文本 JSON 协议下 raw 信封与 tool_calls 内容重复（会把整份参数
    # 计费两次），因此那里刻意留空。
    assistant_content: str = ""
    # 思考文本（reasoning_content）：进记录层的旁路字段与 trace，**不回灌** wire
    # （供应方对 reasoning 回传有各自限制，且它不是对话内容）。
    reasoning: str = ""

    def __post_init__(self) -> None:
        # 快速失败：kind 是循环里所有分支的分派依据，拼错一个字母就会“默默走进”
        # 未预期的分支，比直接抛异常难查得多。
        if self.kind not in DECISION_KINDS:
            raise ValueError(f"未知的 DecisionSet kind：{self.kind!r}")

    @property
    def is_final(self) -> bool:
        return self.kind == DECISION_FINAL_RESPONSE

    @property
    def is_tool_requests(self) -> bool:
        return self.kind == DECISION_TOOL_REQUESTS

    @property
    def is_invalid(self) -> bool:
        return self.kind == DECISION_INVALID

    @property
    def is_mixed(self) -> bool:
        return self.kind == DECISION_MIXED

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "final_response": self.final_response,
            "tool_requests": [
                tool_call_to_dict(call) for call in self.tool_requests
            ],
            "error": self.error,
            "repair_reason": self.repair_reason,
            "ignored_final_response": self.ignored_final_response,
            "raw": self.raw,
            "assistant_content": self.assistant_content,
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DecisionSet":
        data = dict(payload or {})
        raw_requests = data.get("tool_requests") or []
        return cls(
            kind=str(data.get("kind") or ""),
            final_response=str(data.get("final_response") or ""),
            tool_requests=tuple(
                tool_call_from_dict(item)
                for item in raw_requests
                if isinstance(item, dict)
            ),
            error=str(data.get("error") or ""),
            repair_reason=str(data.get("repair_reason") or ""),
            ignored_final_response=bool(data.get("ignored_final_response")),
            raw=str(data.get("raw") or ""),
            assistant_content=str(data.get("assistant_content") or ""),
            reasoning=str(data.get("reasoning") or ""),
        )


@dataclass(frozen=True)
class LoopEvent:
    """harness 循环事件的最小编码。

    kind 覆盖 tool_start / tool_end / permission_request / llm_start /
    llm_end 等；阶段 1 只负责结构与序列化，事件在阶段 3 由 LoopEngine 发出。
    """

    kind: str
    step: int = 0
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "step": self.step,
            "payload": dict(self.payload or {}),
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LoopEvent":
        data = dict(payload or {})
        return cls(
            kind=str(data.get("kind") or ""),
            step=int(data.get("step") or 0),
            payload=dict(data.get("payload") or {}),
            ts=float(data.get("ts") or time.time()),
        )


@dataclass(frozen=True)
class LoopResult:
    """一次 run 的**控制信号**（不是回答的载体）。

    这里刻意**没有** `final_response` 字段：终答是消息流里的一条普通 assistant 消息
    （见 `harness.context.final_assistant_text`），"这一轮有没有回答"只能由流判定。
    曾经把用户可见文本放在这里，代价是每条终止路径都得编一段话塞进同一个字段——
    于是"给模型的指令"（"请基于已有信息给出最终回复"）被当成给用户的回答展示并写进
    会话记录，污染后续所有轮次。

    `trace_id` / `pending_action_id` 两个字段已于 2026-11 删除：全文没有任何写入点
    （9 处构造点都不传它们），恒为 None，只会让人误以为循环里带着这两个标识。
    真正的 trace_id 在调用方（`HarnessRunner`）手上，挂起 id 由
    `harness/session.py` 落盘现场时才产生。
    """

    stop_reason: str = ""
    step: int = 0
    tool_requests: tuple[ToolCall, ...] = ()
