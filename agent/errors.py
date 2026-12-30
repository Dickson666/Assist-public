"""agent 层错误分类与降级事件载体。

职责：给"可预期失败"一个稳定的中文分类（`AgentErrorType`）和一条结构化记录
（`AgentErrorEvent`），供 trace 落盘（agent/trace.py）与面向用户的措辞生成
（agent/error_format.py）分别消费。

设计不变量：
- 分类是**阶段化**的（llm_* / tool_* / memory_* / mediator_* / turn_hook），
  而不是按异常类型分；上层可在不解析异常文本的前提下决定重试、降级或提示。
- `AgentErrorEvent.error_type` 存的是字符串而非枚举成员，便于 JSON 序列化
  与历史日志兼容；构造时传 `AgentErrorType.X.value`。
- `degraded=True` 表示"这次失败已被降级处理、turn 仍正常返回"，它与
  `retryable` 相互独立：可重试的失败也可能已经被兜底。
- 枚举成员只增不改：trace 日志是跨版本可读的，改动 `value` 会让旧日志失配。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class AgentErrorType(str, Enum):
    """可预期的失败分类（按**阶段**划分，不按异常类型划分）。

    继承 `str` 是为了让成员可直接当字符串用（`AgentErrorType.NETWORK == "network"`），
    落盘时仍应显式写 `.value` 以避开 `str(Enum)` 的展示差异。
    """

    LLM_CALL = "llm_call"
    LLM_JSON_PARSE = "llm_json_parse"
    TOOL_ARGUMENT = "tool_argument"
    TOOL_EXECUTION = "tool_execution"
    # 网络层失败（连接/超时/DNS）：与 llm_call 分开，因为处置建议不同。
    NETWORK = "network"
    SKILL_LOADING = "skill_loading"
    MEMORY_COMPACT = "memory_compact"
    PERSONA_UPDATE = "persona_update"
    COST_LOG = "cost_log"
    MEDIATOR_PREPROCESS = "mediator_preprocess"
    MEDIATOR_POSTPROCESS = "mediator_postprocess"
    # 会话门面回调产品钩子（on_turn_completed / on_turn_pending / postprocess）
    # 失败时的降级事件：turn 结果照常返回，不让产品侧异常打断 harness。
    TURN_HOOK = "turn_hook"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AgentErrorEvent:
    """一次降级/失败的记录（写入 trace 的 `error` 事件，见 agent/trace.py）。

    字段语义：`error_type` 是 `AgentErrorType` 的**字符串值**（便于 JSON 落盘与
    旧日志兼容）；`phase` 标出失败发生在哪个阶段（如 "llm" / "tool" /
    "post_turn"），用于区分同一分类下的不同调用点；`message` 是给用户看的中文
    说明，异常对象本身不落盘（trace 只留 `exception_type` 类型名）。
    """

    error_type: str
    phase: str
    message: str
    # 触发错误的用户原话（可能已截断），用于复现问题。
    user_message: str = ""
    # 是否值得原样重试；与 degraded 独立：可重试的失败也可能已被兜底。
    retryable: bool = False
    # 是否已做降级处理（turn 仍正常返回，结果可能不完整）。
    degraded: bool = False
    # 降级策略标识符（如 "raw_user_message"），由 agent/error_format.py 翻成中文。
    fallback: str | None = None
    # 异常类名（不是异常对象）：只留类型名，避免堆栈与路径污染结构化日志。
    exception_type: str = ""

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（`asdict` 会递归展开，字段均为扁平标量）。"""
        return asdict(self)

