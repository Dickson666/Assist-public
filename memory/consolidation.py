"""记忆整理（memory consolidation）：一次 LLM 调用产出摘要 / 约束 / 记忆候选。

职责：负责"整理"这一步的提问与解析两件事：
- `consolidate_memory()` 拼出整理 prompt、发起 LLM 调用、解析返回；
- `parse_consolidation_response()` 把模型输出解析成 `MemoryConsolidationResult`
  （对话摘要 + 当前约束 + 重要记忆候选）。

关键设计不变量：

1. **摘要是硬要求，约束和候选是软要求**：缺少 `conversation_summary` 直接抛
   `ValueError`（上层把整次整理判为失败、保留原消息）；而约束 / 候选字段缺失只当作
   空——它们"有则更好"，不该因为模型漏一个字段就让压缩失败。
2. **候选一律不可信**：本层只做取值归一化，绝不判断"能不能落库"。能否写库由
   `memory/important_updater.py` 的保守策略决定（默认倾向"问用户"）。
3. **fail-safe 默认值**：`requires_confirmation` 字段缺失时取 True（按"需要确认"
   处理），而不是按"可以自动写"处理。
4. 解析是防御式的：模型可能返回代码块、前后夹带解释、字段类型错乱，因此有
   `_extract_json_object` 的宽容定位与逐字段的类型兜底。

相关文档：README.md 的「记忆」一节。唯一调用方是
`memory/conversation.py::ConversationMemory.compact`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent.llm_json import extract_json_object
from cost import llm_call_scope
from llm import BaseLLM, Message


@dataclass(frozen=True)
class ImportantMemoryCandidate:
    """整理阶段提出的"值得长期记住"的候选（**尚未落库**）。

    字段语义：
    - `action`：候选动作，目前只支持 `add`（`important_updater._decide` 会把其余取值
      直接 skip）；
    - `type` / `sensitivity` / `source`：原样透传模型的声明，**本层不校验**，白名单
      检查留给落库策略——于是"模型编了个非法类型"表现为一条 skip 原因，而不是让整次
      记忆整理失败；
    - `confidence`：0~1 置信度，解析失败时归零（0 必然低于自动写门槛，等价于降级为
      待确认）；
    - `requires_confirmation` / `reason`：模型自己声明的"需要确认"与理由。
    """

    action: str
    type: str
    content: str
    source: str
    sensitivity: str
    confidence: float
    requires_confirmation: bool
    reason: str = ""


@dataclass(frozen=True)
class MemoryConsolidationResult:
    """一次记忆整理的完整产出。

    三个输出刻意由**同一次** LLM 调用给出（而不是拆成三次请求）：它们依赖同一段
    被整理的对话，分开请求会既贵又容易互相矛盾。
    """

    conversation_summary: str
    active_constraints: list[str] = field(default_factory=list)
    important_memory_candidates: list[ImportantMemoryCandidate] = field(
        default_factory=list
    )


def consolidate_memory(
    llm_client: BaseLLM,
    consolidation_prompt: str,
    *,
    existing_summary: str,
    messages_to_consolidate: list[Message],
) -> MemoryConsolidationResult:
    """整理一段对话：产出新的会话摘要、当前约束与重要记忆候选。

    约束与理由：
    - **只发一条 user 消息**：整理 prompt 本身就是指令，直接拼进 user 正文，省掉
      system 角色——整理走的是便宜的 utility 模型，少一段角色切分更稳；
    - 段落标题是固定字面量（"已有对话摘要："等）：带标签的输入对模型更稳定，日后换
      prompt 时也好逐段对照；
    - `existing_summary or "无"`：显式给占位符，避免模型把"空的摘要小节"当成留白去
      自由发挥；
    - `llm_call_scope(..., user_visible=False)` 记账：整理属于后台开销，成本要能单独
      归因，但不应在用户界面上显示成一步进度；
    - 本函数不做异常兜底：`LLMError` / `ValueError` 交给调用方
      （`ConversationMemory.compact`）决定"保持原状态、下一轮重试"。
    """
    prompt_parts = [
        consolidation_prompt,
        "",
        "已有对话摘要：",
        existing_summary or "无",
        "",
        "需要整理的对话：",
        format_messages(messages_to_consolidate),
    ]
    with llm_call_scope(llm_client, "memory_compact", user_visible=False):
        response = llm_client.chat(
            [{"role": "user", "content": "\n".join(prompt_parts)}]
        )
    return parse_consolidation_response(response)


def parse_consolidation_response(response: str) -> MemoryConsolidationResult:
    """把模型返回的内容解析成 `MemoryConsolidationResult`。

    宽容点与严格点是刻意分开的：
    - 宽容：JSON 外面可以裹着解释文字或代码块（`_extract_json_object` 取最外层花
      括号）；约束 / 候选字段类型不对时按空处理。
    - 严格：`conversation_summary` 去空白后不能为空，否则抛 `ValueError`。摘要为空
      意味着"整理没有产出"，此时必须让整次压缩判为失败并保留原文——压缩前沿一旦
      前移，被摘要替代掉的原文就再也取不回来了。
    """
    payload = json.loads(_extract_json_object(response))
    summary = str(payload.get("conversation_summary") or "").strip()
    if not summary:
        raise ValueError("记忆整理结果缺少 conversation_summary。")

    active_constraints = _sanitize_constraints(
        payload.get("active_constraints") or []
    )
    raw_candidates = payload.get("important_memory_candidates") or []
    if not isinstance(raw_candidates, list):
        raw_candidates = []

    # 候选项只要不是 dict 就丢弃：模型偶尔会在数组里混入说明性字符串；None 过滤统一
    # 放在最后一步，让这个推导式只负责"解析"这一件事。
    candidates = [
        _parse_candidate(raw_candidate)
        for raw_candidate in raw_candidates
        if isinstance(raw_candidate, dict)
    ]
    return MemoryConsolidationResult(
        conversation_summary=summary,
        active_constraints=active_constraints,
        important_memory_candidates=[
            candidate for candidate in candidates if candidate is not None
        ],
    )


def _sanitize_constraints(raw_constraints) -> list[str]:
    """归一化约束列表：去空白、去重、限长。

    两个上限（每条 200 字符、最多 12 条）都是 prompt 预算护栏：约束会被逐条注入
    prompt，而模型有时会把整段摘要塞进这个字段——不设限就等于绕过了调用方的预算。
    """
    if not isinstance(raw_constraints, list):
        # 类型不对时返回空列表而不是报错：约束是"有则更好"的软字段。
        return []

    constraints: list[str] = []
    for raw_constraint in raw_constraints:
        constraint = str(raw_constraint).strip()
        if not constraint or constraint in constraints:
            continue
        constraints.append(constraint[:200])
    return constraints[:12]


def format_messages(messages: list[Message]) -> str:
    """把消息列表拍平成 `role: content` 行文本，供整理 prompt 使用。

    这里刻意用直接下标（而非 `.get`）：输入是内部构造的标准消息，缺 role / content
    属于编程错误，应当立刻暴露。`mediator/bridge.py` 的同名助手处理的是外部传入的
    消息，因此那边用 `.get` 容错——两处差异是有意的。
    """
    lines = []
    for message in messages:
        lines.append(f"{message['role']}: {message['content']}")
    return "\n".join(lines)


def _parse_candidate(raw_candidate: dict[str, Any]) -> ImportantMemoryCandidate | None:
    """解析单条候选；内容为空时返回 None（该候选被丢弃）。

    逐字段做类型兜底：模型可能给出 null、数字或嵌套对象，统一 `str()` 归一化后交给
    落库策略去判白名单——本层的目标只是"不因为字段类型奇怪而崩溃"。
    """
    content = str(raw_candidate.get("content") or "").strip()
    if not content:
        return None

    try:
        confidence = float(raw_candidate.get("confidence", 0))
    except (TypeError, ValueError):
        # 置信度解析失败归零：0 必然低于自动写门槛，等价于"降级为待确认"。
        confidence = 0

    return ImportantMemoryCandidate(
        action=str(raw_candidate.get("action") or ""),
        type=str(raw_candidate.get("type") or ""),
        content=content,
        source=str(raw_candidate.get("source") or ""),
        sensitivity=str(raw_candidate.get("sensitivity") or ""),
        confidence=confidence,
        # 缺省 True 是刻意的 fail-safe：字段缺失时按"需要用户确认"处理，而不是按
        # "可以自动写库"处理。
        requires_confirmation=bool(raw_candidate.get("requires_confirmation", True)),
        reason=str(raw_candidate.get("reason") or ""),
    )


def _extract_json_object(response: str) -> str:
    """从可能夹带 Markdown / 解释文字的输出里取出最外层 JSON 对象文本。

    提取本体在 `agent/llm_json.py`（与规划器、交接物的解析共用一份）：那里用的是
    "先试整段就是 JSON，失败再取第一个 `{` 到最后一个 `}`"——用 `rfind` 而不做括号
    配对是有意的（模型输出里嵌套或多余的花括号很常见，取最外层能容忍它们）。

    本函数只做**本模块的契约转换**：取不到候选时抛 `ValueError`（调用方
    `parse_consolidation_response` 的降级语义要求"整理失败就保留原文"，不能静默
    返回空摘要）。
    """
    candidate = extract_json_object(response)
    if candidate is None:
        raise ValueError("记忆整理返回内容不是 JSON 对象。")
    return candidate
