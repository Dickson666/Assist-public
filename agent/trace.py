"""Agent 运行 trace：一次 turn 的结构化记录 + JSONL 落盘 + 只读查询。

职责：把"这一轮到底发生了什么"（选了哪些工具、模型每步怎么决策、调了哪些工具、
为什么停下、最终回什么）写成一行 JSON，供事后排查与 `trace_list` / `trace_show`
工具读取。

关键设计不变量：
- **落盘格式是 JSONL，追加写入，不重写历史文件**；读取侧必须容忍坏行，
  `AgentTraceStore.records()` 把解析失败的行转成 `invalid_trace_line` 记录而不是
  抛异常——日志文件被人工编辑或被进程中断截断都不该让 trace 查询工具整体失败。
- **两类记录靠字段区分，不靠顺序**：
  - turn 级记录由 `write()` 写，带 `trace_id`、**没有** `event_type`；`traces()`
    据此筛选；
  - 事件级记录由 `write_event()` 写，带 `event_type`，用 `agent_trace_id` 关联
    所属 turn（`events_for_trace` 按该字段过滤）。
  不要在 turn 记录里混入 `event_type`，否则它会被 `traces()` 漏掉。
- **兼容旧字段**：`tool_plan` / `tool_plan_error` 是旧 ToolPlanner（已删除）留下的
  字段，新语义下**没有任何写入点**，仅为读取历史 trace 而保留；`selected_tools`
  的含义也已变化——新语义记录的是"本会话允许的全部工具名"，不是逐轮选出的子集。
  详见 docs/development-progress.md"Agent 运行与工具调用"与 agent_tools/trace_tools.py 的模块
  说明，不要据此推断规划功能存在。
- `enabled=False` 时 `write*` 全部变成空操作，但**不报错**：关闭 trace 不应改变
  主流程行为（配置项 `logging.trace_enabled` / `logging.trace_path`）。
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.errors import AgentErrorEvent, AgentErrorType


@dataclass
class AgentTrace:
    """单个 turn 的完整记录（`asdict` 后直接落盘，字段增删需考虑旧日志可读性）。"""

    trace_id: str
    # UTC ISO8601 字符串；存字符串而非 datetime，保证 JSONL 可读且时区无歧义。
    timestamp: str
    user_message: str
    # 进入本轮时的上下文消息条数，用于判断"本轮新增了多少上下文"。
    initial_message_count: int
    # 新语义下是"本会话允许使用的全部工具名"，不再是逐轮选择结果（见模块 docstring）。
    selected_tools: list[str]
    # 生效配置快照（脱敏后的 dict），用于复现当时的运行条件。
    config: dict[str, Any]
    # ↓ 旧字段：无写入点，仅为读取历史 trace 而保留。
    # `selected_skills` / `selected_skill_details`（技能选择，2026-09 下线）与
    # `tool_plan*`（旧 ToolPlanner）都不再写入；旧日志里仍有这些键，读取方要按
    # "存在才渲染"处理（见 agent_tools/trace_tools.py）。
    tool_plan: dict[str, Any] | None = None
    tool_plan_error: str | None = None
    llm_decisions: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    final_response: str = ""


class AgentTraceLogger:
    """Writes agent run traces to JSONL for debugging and replay analysis."""

    def __init__(
        self,
        log_path: str = "logs/agent_traces.jsonl",
        *,
        enabled: bool = True,
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled

    def new_trace(
        self,
        *,
        user_message: str,
        initial_message_count: int,
        selected_tools: list[str],
        config: dict[str, Any],
    ) -> AgentTrace:
        """新建一条 trace 草稿（只构造对象，不落盘；落盘由 `write` 负责）。

        trace_id 取 uuid4 的前 12 位十六进制：足够在本机日志里避免碰撞，又短到
        能在 CLI 里手打（`/trace <id>`）。
        """
        return AgentTrace(
            trace_id=uuid.uuid4().hex[:12],
            timestamp=datetime.now(timezone.utc).isoformat(),
            user_message=user_message,
            initial_message_count=initial_message_count,
            selected_tools=selected_tools,
            config=config,
        )

    def write(self, trace: AgentTrace) -> None:
        """追加一条 turn 级记录（无 `event_type`，会被 `AgentTraceStore.traces()` 选中）。"""
        if not self.enabled:
            return
        self._append_json(asdict(trace))

    def write_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """追加一条事件级记录。

        `payload` 里出现同名字段会覆盖前面的键（如 payload 自带 timestamp 时），
        因此调用方传的 `agent_trace_id` 是关联 turn 的唯一手段。
        """
        if not self.enabled:
            return
        event = {
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        self._append_json(event)

    def write_error(self, error: AgentErrorEvent) -> None:
        """把降级/失败事件写成 `error` 事件记录（供 /trace 查询与排查）。"""
        self.write_event("error", error.to_dict())

    def _append_json(self, payload: dict[str, Any]) -> None:
        # 父目录按需创建（首次运行时 logs/ 可能不存在）；ensure_ascii=False 让中文
        # 直接可读，代价是文件非纯 ASCII。
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")


class AgentTraceStore:
    """Read-only JSONL trace query helper."""

    def __init__(self, log_path: str | Path = "logs/agent_traces.jsonl") -> None:
        self.log_path = Path(log_path)

    def records(self) -> list[dict[str, Any]]:
        """读出全部记录（turn + event），坏行转成 `invalid_trace_line` 占位。

        每次调用都重读整个文件：trace 是排查工具，必须看到最新写入，不做缓存。
        文件不存在时返回空列表而不是报错（首次运行尚无日志属正常状态）。
        """
        if not self.log_path.exists():
            return []

        records: list[dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                # 保留原始行（截断后）便于看出是哪种损坏，避免"静默丢日志"。
                records.append(
                    {
                        "event_type": "invalid_trace_line",
                        "raw_line": truncate_for_trace(line, 500),
                    }
                )
                continue
            # 只保留对象：JSONL 里理论上不该出现数组/标量，出现了就当噪声丢弃。
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def traces(self) -> list[dict[str, Any]]:
        """只取 turn 级记录（有 `trace_id` 且没有 `event_type`）。"""
        return [
            record
            for record in self.records()
            if record.get("trace_id") and not record.get("event_type")
        ]

    def list_traces(self, *, limit: int = 10) -> list[dict[str, Any]]:
        """取最近 `limit` 条（时间序尾部）。

        注意 `max(limit, 1)`：limit=0 或负数时仍返回 1 条，而不是空列表——调用方
        期望"看最近几条"时至少给一条。
        """
        return self.traces()[-max(limit, 1):]

    def last_trace(self) -> dict[str, Any] | None:
        """最后一条 turn 记录；无记录时返回 None。"""
        traces = self.traces()
        if not traces:
            return None
        return traces[-1]

    def find_trace(self, trace_id: str) -> dict[str, Any] | None:
        """按 id 查 turn 记录（**倒序**扫描，重复 id 时取最新一条）。"""
        for trace in reversed(self.traces()):
            if trace.get("trace_id") == trace_id:
                return trace
        return None

    def events_for_trace(self, trace_id: str) -> list[dict[str, Any]]:
        """取某个 turn 关联的事件记录。

        事件侧的关联字段是 `agent_trace_id`（不是 `trace_id`），见模块 docstring
        的两类记录说明；这里按文件顺序返回，调用方自行按 timestamp 排序。
        """
        return [
            record
            for record in self.records()
            if record.get("agent_trace_id") == trace_id
        ]


def truncate_for_trace(text: str, max_chars: int = 2000) -> str:
    """截断过长文本并追加 `...[truncated]` 标记（未超长时原样返回）。

    截断而非丢字段：trace 里保留前 2000 字符通常已足够定位问题，而完整的超长
    内容（如整份文件、整段命令输出）写进 JSONL 会迅速撑大日志。
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def trace_agent_error(
    trace_logger: AgentTraceLogger,
    *,
    error_type: "AgentErrorType",
    phase: str,
    message: str,
    user_message: str = "",
    retryable: bool = False,
    degraded: bool = False,
    fallback: str | None = None,
    exception: Exception | None = None,
) -> None:
    """把一次降级失败写成 trace error 事件（产品侧收尾与规划共用）。

    原先定义在 chat.py；因为产品侧收尾策略已下沉到 post_turn.py，这里上移为
    共享工具，避免 post_turn → chat 的反向依赖。
    """
    trace_logger.write_error(
        AgentErrorEvent(
            error_type=error_type.value,
            phase=phase,
            message=message,
            # 用户原话截断后入日志：既方便复现，又不让一条超长输入撑爆日志行。
            user_message=truncate_for_trace(user_message),
            retryable=retryable,
            degraded=degraded,
            fallback=fallback,
            # 只记类型名不记 exception 对象/堆栈：trace 是结构化 JSONL，
            # 堆栈既不便于查询，也可能带上敏感路径。
            exception_type=type(exception).__name__ if exception else "",
        )
    )
