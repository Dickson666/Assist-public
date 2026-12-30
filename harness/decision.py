"""决策适配：把 LLM 的两类输出统一为协议层 DecisionSet（重构阶段 1）。

本模块是 harness 唯一的 **LLM 输出解析适配** 层：它只做“包装复用”，底层仍调用
旧解析函数
- agent.tool_call.parse_tool_decision（JSON 文本协议）；
- agent.tool_call.decision_from_native_tool_calls（native tool calling）；
不删除、不重写旧实现，保证既有 public 行为不变。后续阶段（阶段 3/6）在
LoopEngine 与 ToolCallingBackend 中接入本适配器后，再逐步收敛双轨解析。

边界（WP2）：本模块是 `harness/` 中唯一允许 import `agent.tool_call`
的模块（且只允许 `from agent.tool_call import ...`），因为“解析模型输出”属于
适配层职责而非协议数据；protocol / context / loop / broker / policies 一律
不得 import agent.*。
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from agent.tool_call import (
    ToolCall,
    ToolDecision,
    decision_from_native_tool_calls,
    parse_tool_decision,
    stable_request_id,
)
from harness.protocol import (
    DECISION_FINAL_RESPONSE,
    DECISION_INVALID,
    DECISION_MIXED,
    DECISION_TOOL_REQUESTS,
    DecisionSet,
)
from llm import LLMResponse


class DecisionAdapter:
    """把 LLM 输出统一成 DecisionSet。

    阶段 1 为无状态适配；后续阶段可在构造时注入 id 生成等策略配置。
    """

    def __init__(self) -> None:
        # 无状态：id 生成与解析策略都固定在模块级纯函数里。刻意保留空构造，是为了
        # 让 LoopEngine 能用统一签名注入适配器（默认值即本类）；将来若需要按
        # provider 定制 id 规则，扩展点是这里，而不是改所有调用点。
        pass

    def from_text(
        self,
        response_text: str,
        *,
        reasoning_content: str | None = None,
    ) -> DecisionSet:
        """从 JSON 文本协议输出构造 DecisionSet。

        `assistant_content` 刻意留空：这条路径下模型输出的是 JSON 信封，与
        `tool_calls` 内容重复，回灌会让整份参数被计费两次（见 `harness/loop.py`）。
        `reasoning_content` 保留为旁路（审计），**不回灌** wire。
        """
        decision = parse_tool_decision(response_text)
        return self._from_tool_decision(
            decision,
            raw=response_text,
            reasoning=str(reasoning_content or ""),
        )

    def from_native_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        reasoning_content: str | None = None,
        *,
        content: str = "",
    ) -> DecisionSet:
        """从 native tool calling 输出（_extract_tool_calls 扁平结构）构造。

        `raw` 保留 tool_calls 的原始 JSON：LoopEngine 依赖它把助手消息按 OpenAI 兼容
        格式（含 tool_calls 数组）回灌给模型，丢了它多步循环在真实服务端第 1 步就断。
        `content` 是模型在同一轮里说的正文（与 tool_calls 不重复，必须回灌）。
        """
        decision = decision_from_native_tool_calls(tool_calls, reasoning_content)
        return self._from_tool_decision(
            decision,
            raw=json.dumps(tool_calls, ensure_ascii=False) if tool_calls else "",
            assistant_content=str(content or ""),
            reasoning=str(reasoning_content or ""),
        )

    def from_llm_response(self, response: LLMResponse) -> DecisionSet:
        """按响应内容自动分派两条解析路径（供后续阶段循环直接调用）。

        分派依据是 `response.tool_calls` 是否非空：非空即视为 native tool calling
        （模型已按 schema 结构化输出），否则按 JSON 文本协议解析 content。两条路径
        的产物在 DecisionSet 层完全等价，循环不需要知道本轮走了哪条。
        """
        if response.tool_calls:
            return self.from_native_tool_calls(
                response.tool_calls,
                reasoning_content=response.reasoning_content,
                content=response.content,
            )
        return self.from_text(
            response.content,
            reasoning_content=response.reasoning_content,
        )

    def _from_tool_decision(
        self,
        decision: ToolDecision,
        *,
        raw: str,
        assistant_content: str = "",
        reasoning: str = "",
    ) -> DecisionSet:
        """旧 ToolDecision → DecisionSet 的映射；只做分类，不做解析。

        映射表：final_response → DECISION_FINAL_RESPONSE；tool_call 且有请求 →
        DECISION_TOOL_REQUESTS（若混入了被丢弃的 final 文本，降级为 DECISION_MIXED
        并置 ignored_final_response）；tool_call 却无可执行请求、以及
        invalid_tool_decision → DECISION_INVALID（error 给出原因）。
        """
        if decision.type == "final_response":
            return DecisionSet(
                kind=DECISION_FINAL_RESPONSE,
                final_response=decision.content,
                repair_reason=decision.repair_reason,
                raw=raw,
                reasoning=reasoning,
            )

        if decision.type == "tool_call":
            requests = self._normalize_requests(decision)
            if not requests:
                return DecisionSet(
                    kind=DECISION_INVALID,
                    error="解析到 tool_call 决策，但没有可执行的工具请求。",
                    raw=raw,
                    reasoning=reasoning,
                )
            if decision.ignored_final_response:
                # 混入的 final_response 文本被旧解析器丢弃，无法在此恢复；
                # 阶段 1 通过 kind=mixed + 标志显式记录该事实。
                return DecisionSet(
                    kind=DECISION_MIXED,
                    tool_requests=requests,
                    repair_reason=decision.repair_reason,
                    ignored_final_response=True,
                    raw=raw,
                    assistant_content=assistant_content,
                    reasoning=reasoning,
                )
            return DecisionSet(
                kind=DECISION_TOOL_REQUESTS,
                tool_requests=requests,
                repair_reason=decision.repair_reason,
                raw=raw,
                assistant_content=assistant_content,
                reasoning=reasoning,
            )

        # invalid_tool_decision
        return DecisionSet(
            kind=DECISION_INVALID,
            error=decision.error or decision.content,
            repair_reason=decision.repair_reason,
            raw=raw,
            reasoning=reasoning,
        )

    @staticmethod
    def _normalize_requests(
        decision: ToolDecision,
    ) -> tuple[ToolCall, ...]:
        """给缺少 id 的 ToolCall 补稳定 request_id。

        native 路径保留模型下发 id；JSON 文本路径用 stable_request_id
        派生确定性 id，保证两条路径对同一逻辑调用产出相同标识。
        """
        calls = decision.tool_calls or (
            (decision.tool_call,) if decision.tool_call else ()
        )
        normalized: list[ToolCall] = []
        for call in calls:
            if call.request_id:
                normalized.append(call)
            else:
                normalized.append(
                    replace(call, request_id=stable_request_id(call))
                )
        return tuple(normalized)
