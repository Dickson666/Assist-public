"""Trace 与日志工具：读取 Agent trace、把 JSONL 日志转成人类可读文本。

职责：
- `trace_list` / `trace_show`：读取 `logs/agent_traces.jsonl`（`AgentTraceStore`），
  回答"上一轮为什么停了 / 调用了哪些工具"这类排障问题；
- `log_format`：把工作区内的 JSONL 日志（trace / cost / 完整 LLM 对话 / 通用）
  渲染成可读文本，是模型自查运行记录的主要手段。

关键设计不变量：
1. **全部 READ_ONLY**：这三个工具只读日志，因此在默认策略下可自动执行 ——
   排障不该需要用户确认。
2. **两种读法，边界不同**（容易忽略）：
   - `trace_list` / `trace_show` 经 `AgentTraceStore` 直接打开日志文件路径
     （由 `register_trace_tools` 传入，默认 `logs/agent_traces.jsonl`），**不经过**
     `WorkspacePathGuard`；
   - `log_format` 的 `path` 参数经 `path_guard.resolve(..., access="read")`，
     因此受工作区边界与读保护路径约束（不能用它读 `.env`）。
3. **只读尾部**：`_read_jsonl_tail` 从文件末尾倒着读，只取最近 `limit` 条有效记录，
   然后反转成时间正序 —— trace 日志会无限增长，全量解析既慢又没必要。
4. **兼容旧字段**：`selected_tools` / `selected_skills` / `tool_plan` 是旧
   `AgentRunner` 时代的字段。新语义（`harness/session.py`）里 `selected_tools`
   记录的是"本会话允许的全部工具名"；`selected_skills`（技能选择，2026-09 下线）
   与 `tool_plan` / `tool_plan_error` **都不再写入**；但磁盘上的历史 trace 仍可能带
   这些字段，因此格式化函数都做存在性判断后再渲染。

相关文档：docs/development-progress.md（可观测性与 trace）、docs/config-reference.md
（`logging.trace_path` / `cost_path` / `conversation_path`）。
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.trace import AgentTraceStore, truncate_for_trace
from agent.trace_format import (
    MODEL_STYLE,
    format_list as _format_list,
    one_line as _one_line,
    trace_detail_lines,
)
from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    require_int_range,
)
from agent_tools.file_tools import WorkspacePathGuard
from agent_tools.registry import ToolRegistry


class TraceListTool(BaseTool):
    """列出最近的 trace 摘要（默认 10 条）。"""

    name = "trace_list"
    description = "列出最近的 Agent trace 摘要，用于调试工具调用、停止原因和运行结果。"
    category = "debug"
    keywords = ("trace", "日志", "调试", "运行记录", "agent trace", "last trace")
    parameters_schema = {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "返回最近多少条 trace，默认 10。",
            }
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, store: AgentTraceStore | None = None) -> None:
        # 允许不传 store：独立使用/测试时构造默认 store（默认日志路径）。
        self.store = store or AgentTraceStore()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 快速失败（2026-11）：0 / 负数改为报错（旧实现静默按 1 处理）；不设上限：
        # `AgentTraceStore.list_traces` 自己按尾读实现，传大数只是多读几行。
        limit = require_int_range("limit", int(arguments.get("limit", 10)), minimum=1)
        traces = self.store.list_traces(limit=limit)
        if not traces:
            # 把日志路径写进观测：模型（与人）能据此判断"是没记录还是路径不对"。
            return ToolResult.ok(
                f"暂无 Agent trace：{self.store.log_path}",
                data={"traces": [], "trace_path": str(self.store.log_path)},
            )

        summaries = [_trace_summary(trace) for trace in traces]
        lines = [f"最近 {len(summaries)} 条 Agent trace："]
        for summary in summaries:
            lines.append(
                "  "
                f"{summary['trace_id']}  {summary['timestamp']}  "
                f"stop={summary['stop_reason']}  tools={summary['tool_call_count']}"
            )
            lines.append(f"    user: {summary['user_message']}")
        return ToolResult.ok(
            "\n".join(lines),
            data={"traces": summaries, "trace_path": str(self.store.log_path)},
        )


class TraceShowTool(BaseTool):
    """查看指定 trace 的详情；省略 trace_id 时看最近一次。"""

    name = "trace_show"
    description = "查看指定 Agent trace 详情；不传 trace_id 时查看最近一次 trace。"
    category = "debug"
    keywords = ("trace", "日志", "调试", "运行详情", "trace show", "trace last")
    parameters_schema = {
        "type": "object",
        "properties": {
            "trace_id": {
                "type": "string",
                "description": "要查看的 trace id；省略时返回最近一次 trace。",
            }
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, store: AgentTraceStore | None = None) -> None:
        self.store = store or AgentTraceStore()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 用 `or ""` 把 None 与空串归一：没给 trace_id 才是"看最近一次"，
        # 给了但为空白也一样当作没给。
        trace_id = str(arguments.get("trace_id") or "").strip()
        trace = self.store.find_trace(trace_id) if trace_id else self.store.last_trace()
        if trace is None:
            # 找不到 trace 也返回 ok：这是"查了但没有"，不是工具故障，
            # 模型据此换 id 或先 trace_list。
            message = (
                f"找不到 Agent trace：{trace_id}"
                if trace_id
                else f"暂无 Agent trace：{self.store.log_path}"
            )
            return ToolResult.ok(
                message,
                data={"trace": None, "linked_events": [], "trace_path": str(self.store.log_path)},
            )

        resolved_trace_id = str(trace.get("trace_id", ""))
        # 关联事件：同一 trace_id 的 event 行（harness/events.py 写入的细粒度事件）。
        # 用 trace 里的 id 而不是用户传的 id，避免大小写/空白差异导致查不到。
        linked_events = self.store.events_for_trace(resolved_trace_id)
        detail = _trace_detail(trace, linked_events)
        return ToolResult.ok(
            _format_trace_detail(detail),
            data={
                "trace": detail,
                "linked_events": linked_events,
                "trace_path": str(self.store.log_path),
            },
        )


class LogFormatTool(BaseTool):
    """把工作区内 JSONL 日志渲染成人类可读文本（支持 4 类日志 + 自动识别）。"""

    name = "log_format"
    description = "将工作区内 JSONL 日志转换为人类可读文本，支持 Agent trace、cost 和完整 LLM 对话日志。"
    category = "debug"
    keywords = (
        "jsonl",
        "日志",
        "格式化日志",
        "可读日志",
        "trace",
        "cost",
        "conversation",
        "llm_conversations",
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "JSONL 日志路径，默认 logs/agent_traces.jsonl。",
            },
            "format": {
                "type": "string",
                "description": "日志类型：auto、agent_trace、cost、conversation、generic，默认 auto。",
            },
            "limit": {
                "type": "integer",
                "description": "最多格式化最近多少条记录，默认 10。",
            },
            "max_chars": {
                "type": "integer",
                "description": "单条长文本最大字符数，默认 600。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 参数校验前置（2026-11）：format/limit/max_chars 的合法性在碰文件之前
        # 判定——否则"文件不存在"的早退会掩盖参数错误，模型换对路径后才撞上
        # 第二个错误，平白多一轮往返。
        requested_format = str(arguments.get("format") or "auto").strip() or "auto"
        # 快速失败（2026-11 探针发现）：未知 format 曾被静默当 generic 渲染，
        # 模型不知道自己的参数没生效——与数值参数同一取向，直接报错。
        if requested_format not in _KNOWN_LOG_FORMATS:
            raise ToolError(
                f"未知 format：{requested_format}。"
                f"合法取值：{', '.join(sorted(_KNOWN_LOG_FORMATS))}。"
            )
        # 快速失败（2026-11）：limit / max_chars 越界报错（旧实现静默钳到 1 / 80）。
        limit = require_int_range("limit", int(arguments.get("limit", 10)), minimum=1)
        max_chars = require_int_range(
            "max_chars", int(arguments.get("max_chars", 600)), minimum=1
        )
        raw_path = str(arguments.get("path") or "logs/agent_traces.jsonl").strip()
        # 经守卫解析：日志工具不是"随便读文件"的后门 —— 它同样受工作区边界与读保护
        # 约束（对比 `trace_list` / `trace_show` 直接经 store 打开日志路径）。
        log_path = self.path_guard.resolve(raw_path, access="read")
        # "文件不存在"返回 ok（可能是还没产生日志），"路径不是文件"返回 fail
        # （说明参数用错了）—— 这两种情况对模型的含义不同。
        if not log_path.exists():
            return ToolResult.ok(
                f"日志文件不存在：{raw_path}",
                data={"path": raw_path, "records": [], "record_count": 0},
            )
        if not log_path.is_file():
            return ToolResult.fail(f"路径不是文件：{raw_path}")

        records, invalid_count = _read_jsonl_tail(log_path, limit)
        # 每条记录的格式单独判定（auto 模式下同一文件可能混有 trace 与 event 两类行）。
        # 判定结果物化一次：渲染文本与 data["records"] 用的是同一份结论（此前两处
        # 各判一次，等于同一批记录自动识别两遍）。
        detected_formats = [
            _detect_log_format(record, requested_format) for record in records
        ]
        formatted_records = [
            _format_log_record(
                record,
                log_format=detected_format,
                max_chars=max_chars,
                index=index,
            )
            for index, (record, detected_format) in enumerate(
                zip(records, detected_formats), start=1
            )
        ]
        header = [
            f"JSONL 日志：{self.path_guard.display(log_path)}",
            # 无效行数只在非零时提示：日志被并发写入时最后一行可能是半行，
            # 报出来能解释"为什么记录数比预期少"。
            f"记录数：{len(records)}"
            + (f"；跳过无效行：{invalid_count}" if invalid_count else ""),
        ]
        if not records:
            header.append("暂无可格式化记录。")
        return ToolResult.ok(
            "\n\n".join([*header, *formatted_records]),
            data={
                "path": self.path_guard.display(log_path),
                "record_count": len(records),
                "invalid_count": invalid_count,
                # 结构化摘要（不含长文本）：供 GUI / 上层快速取用。
                "records": [
                    {
                        "format": detected_format,
                        "timestamp": record.get("timestamp", ""),
                        "summary": _log_record_summary(record),
                    }
                    for record, detected_format in zip(records, detected_formats)
                    if isinstance(record, dict)
                ],
            },
            metadata={"format": requested_format, "limit": limit},
        )


def register_trace_tools(
    registry: ToolRegistry,
    *,
    trace_log_path: str | Path | None = None,
    path_guard: WorkspacePathGuard | None = None,
) -> None:
    """注册 trace 三件套。

    `trace_log_path` 缺省 `logs/agent_traces.jsonl`（相对**进程启动目录**，
    与 `config.logging.trace_path` 的默认值一致）。注意它只是"默认值兜底"：
    调用方（`chat.py`）应显式传入配置里的路径，否则测试/多实例场景可能读到
    别的进程写的日志。`path_guard` 只传给 `LogFormatTool`（见不变量 2）。
    """
    store = AgentTraceStore(trace_log_path or "logs/agent_traces.jsonl")
    registry.register(TraceListTool(store))
    registry.register(TraceShowTool(store))
    registry.register(LogFormatTool(path_guard))


def _trace_summary(trace: dict, *, fold_user_message: bool = True) -> dict:
    """把一条 trace 记录压成列表用的摘要（长文本一律折成一行并截断）。

    `fold_user_message=False` 只服务详情路径（`_trace_detail`）：它立刻会用更宽的
    窗口重写 `user_message`，所以列表用的 `_one_line` 折行截断在那儿是白算的。
    键与其位置保持不变（详情字典的键序与列表摘要一致，改序列化输出就会变）。
    """
    return {
        "trace_id": trace.get("trace_id", ""),
        "timestamp": trace.get("timestamp", ""),
        "user_message": (
            _one_line(trace.get("user_message", ""))
            if fold_user_message
            else trace.get("user_message", "")
        ),
        "stop_reason": trace.get("stop_reason", ""),
        # selected_tools / selected_skills 是旧字段（见模块 docstring 的不变量 4）：
        # 新语义下 selected_tools 是"本会话允许的全部工具名"，selected_skills 已无写入点，
        # 两者都用 `or []` 兜住 None 与缺失（历史 trace 才有技能）。
        "selected_tools": list(trace.get("selected_tools") or []),
        "selected_skills": list(trace.get("selected_skills") or []),
        # 调用次数只看列表长度，不需要读每条明细。
        "tool_call_count": len(trace.get("tool_calls") or []),
    }


def _trace_detail(trace: dict, linked_events: list[dict]) -> dict:
    """在摘要基础上补全详情字段（长文本放宽到 1000 字符，仍要截断）。"""
    # 摘要里的 `user_message` 下面会被更宽的窗口重写，因此不做那次折行（见
    # `_trace_summary` 的 `fold_user_message`）；`stop_reason` 已由摘要给出，
    # 不再重复覆盖成同一个表达式。
    summary = _trace_summary(trace, fold_user_message=False)
    # tool_plan 只在"确实是 dict"时保留：旧 trace 可能把它写成字符串或 null，
    # 直接透传会让下游的 `.get()` 崩掉。
    tool_plan = trace.get("tool_plan") if isinstance(trace.get("tool_plan"), dict) else None
    return {
        **summary,
        # 摘要里 user_message 只截 160，详情给更长的窗口（1000）：
        # 排障时需要看清用户到底说了什么。
        "user_message": truncate_for_trace(str(trace.get("user_message", "")), 1000),
        "tool_plan": tool_plan,
        "tool_plan_error": trace.get("tool_plan_error"),
        "tool_calls": list(trace.get("tool_calls") or []),
        "final_response": truncate_for_trace(str(trace.get("final_response", "")), 1000),
        # 关联事件只给"数量 + 类型序列"：事件体量可能很大，需要时再用 log_format
        # （agent_trace 格式）逐条看。
        "linked_event_count": len(linked_events),
        "linked_event_types": [
            str(event.get("event_type", "event")) for event in linked_events
        ],
    }


def _format_trace_detail(detail: dict) -> str:
    """把 trace 详情渲染成缩进文本（面向模型的最终观测）。

    渲染本体在 `agent/trace_format.py`（与 CLI 的 `/trace show` 共用一份实现，
    两处的差异收在 `MODEL_STYLE` 里：长文本折成单行、不打每条调用的 error、
    关联事件压成一行）。本函数只负责"面向模型"这个风格选择。
    """
    return "\n".join(trace_detail_lines(detail, style=MODEL_STYLE))


def _read_jsonl_tail(path: Path, limit: int) -> tuple[list[dict], int]:
    """读取 JSONL 文件的**尾部** `limit` 条有效记录，返回 (记录, 无效行数)。

    实现：整体读入后倒序遍历，边收集边计数，收集满就停；最后反转回时间正序。
    因此返回的记录按时间从旧到新排列（便于阅读），而 `invalid_count` 只统计
    **扫描过的这段窗口**内的坏行 —— 更早的行根本不会被读到，这不是 bug 而是
    "只看最近 N 条"的必然结果。

    无效行的定义：JSON 解析失败，或解析出来不是对象（JSONL 里出现裸数组/标量）。
    日志被并发追加时末尾常有半行，因此坏行是预期情况，不该让整次调用失败。
    """
    records: list[dict] = []
    invalid_count = 0
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if len(records) >= limit:
            break
        line = line.strip()
        # 空行（文件末尾的换行）不算无效行，直接跳过。
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            invalid_count += 1
            continue
        if isinstance(payload, dict):
            records.append(payload)
        else:
            invalid_count += 1
    records.reverse()
    return records, invalid_count


# log_format 的合法取值（与 schema description 同步维护）。
_KNOWN_LOG_FORMATS = {"auto", "agent_trace", "cost", "conversation", "generic"}


def _detect_log_format(record: dict, requested_format: str) -> str:
    """判定记录属于哪类日志（`requested_format != "auto"` 时直接采用指定值）。

    自动判定用的是各日志写入方**独有**的字段组合（而不是猜内容）：
    - 同时有 `messages` 与 `response_content`/`raw_response` → LLM 对话日志；
    - 同时有 `input_tokens` 与 `total_cost` → cost 日志；
    - 有 `trace_id` 或 `event_type` → Agent trace（含 harness 事件行）；
    - 都不匹配 → generic（按 JSON 原样展示）。
    顺序有意义：对话日志也带 usage，所以必须先用更特征化的字段排除。
    """
    if requested_format != "auto":
        return requested_format
    if "messages" in record and (
        "response_content" in record or "raw_response" in record
    ):
        return "conversation"
    if "input_tokens" in record and "total_cost" in record:
        return "cost"
    if record.get("trace_id") or record.get("event_type"):
        return "agent_trace"
    return "generic"


def _format_log_record(
    record: dict,
    *,
    log_format: str,
    max_chars: int,
    index: int,
) -> str:
    """按日志类型分派到对应的格式化函数（`index` 是 1 起的显示序号）。"""
    if log_format == "agent_trace":
        return _format_agent_trace_record(record, max_chars=max_chars, index=index)
    if log_format == "cost":
        return _format_cost_record(record, max_chars=max_chars, index=index)
    if log_format == "conversation":
        return _format_conversation_record(record, max_chars=max_chars, index=index)
    return _format_generic_record(record, max_chars=max_chars, index=index)


def _format_agent_trace_record(record: dict, *, max_chars: int, index: int) -> str:
    """格式化一条 Agent trace 日志（同一个文件里混有 trace 行与 event 行）。"""
    # 有 event_type 的就是 harness 事件行（harness/events.py 写入），
    # 字段与 trace 主记录完全不同，单独走一条渲染分支。
    if record.get("event_type"):
        lines = [
            f"#{index} Trace 事件：{record.get('event_type')}",
            f"时间：{record.get('timestamp', '')}",
        ]
        # agent_trace_id 是事件回到主 trace 的指针：排障时要能顺着它找到全貌。
        if record.get("agent_trace_id"):
            lines.append(f"关联 trace：{record.get('agent_trace_id')}")
        if record.get("message"):
            lines.append(f"消息：{_one_line(record.get('message'), max_chars=max_chars)}")
        if record.get("error_type"):
            lines.append(f"错误类型：{record.get('error_type')}")
        return "\n".join(lines)

    lines = [
        f"#{index} Agent Trace：{record.get('trace_id', '')}",
        f"时间：{record.get('timestamp', '')}",
        f"停止原因：{record.get('stop_reason', '')}",
        f"工具：{_format_list(record.get('selected_tools'))}",
    ]
    # 技能列为已下线字段（2026-09 技能选择删除）：只有历史 trace 才有值。
    if record.get("selected_skills"):
        lines.append(f"技能：{_format_list(record.get('selected_skills'))}")
    lines.append(f"用户：{_one_line(record.get('user_message'), max_chars=max_chars)}")
    tool_calls = list(record.get("tool_calls") or [])
    if tool_calls:
        lines.append("工具调用：")
        for idx, call in enumerate(tool_calls, start=1):
            lines.append(
                f"  {idx}. {call.get('tool_name', '')} "
                f"status={call.get('status', '')} success={call.get('success', '')}"
            )
            # intent / error 都只在存在时渲染：正常调用没有它们，
            # 渲染成 "意图：None" 只会增加噪音。
            if call.get("intent"):
                lines.append(f"     意图：{_one_line(call.get('intent'), max_chars=max_chars)}")
            if call.get("error"):
                lines.append(f"     错误：{_one_line(call.get('error'), max_chars=max_chars)}")
    lines.append(
        f"最终回复：{_one_line(record.get('final_response'), max_chars=max_chars)}"
    )
    return "\n".join(lines)


def _format_cost_record(record: dict, *, max_chars: int, index: int) -> str:
    """格式化一条 cost 日志（token 用量、费用、标签与 reasoning 摘录）。"""
    # labels 里区分模型调用的用途（主模型 / 工具模型 / mediator 等），
    # 非 dict 时按空处理，避免坏数据让格式化失败。
    labels = record.get("labels") if isinstance(record.get("labels"), dict) else {}
    lines = [
        f"#{index} Cost：{record.get('kind', '')}",
        f"时间：{record.get('timestamp', '')}",
        f"模型：{record.get('provider', '')}/{record.get('model', '')}",
        # estimated_total_tokens 是估算值（供应商未回 usage 时用）：与真实值并列显示，
        # 便于判断成本数字的可信度。
        (
            "Token："
            f"input={record.get('input_tokens', 0)} "
            f"output={record.get('output_tokens', 0)} "
            f"total={record.get('total_tokens', 0)} "
            f"estimated={record.get('estimated_total_tokens', 0)}"
        ),
        f"成本：{record.get('total_cost', '')} {record.get('currency', '')}",
    ]
    if labels:
        lines.append(
            "标签："
            + ", ".join(f"{key}={value}" for key, value in labels.items())
        )
    # reasoning 内容很长，只在有值时附一行摘要。
    if record.get("reasoning_content"):
        lines.append(
            "reasoning："
            + _one_line(record.get("reasoning_content"), max_chars=max_chars)
        )
    return "\n".join(lines)


def _format_conversation_record(record: dict, *, max_chars: int, index: int) -> str:
    """格式化一条完整 LLM 对话日志（输入消息 + 回复 + usage）。"""
    messages = list(record.get("messages") or [])
    lines = [
        f"#{index} LLM 对话：{record.get('kind', '')}",
        f"时间：{record.get('timestamp', '')}",
        f"模型：{record.get('provider', '')}/{record.get('model', '')}",
        # user_visible 标记这次调用是否对用户可见（内部工具调用/分类器不可见），
        # 排查"用户看到的回复为什么是这样"时必须知道这一点。
        f"可见：{record.get('user_visible')}",
        f"消息数：{len(messages)}",
    ]
    labels = record.get("labels") if isinstance(record.get("labels"), dict) else {}
    if labels:
        lines.append(
            "标签："
            + ", ".join(f"{key}={value}" for key, value in labels.items())
        )
    if messages:
        lines.append("输入消息：")
        for msg_idx, message in enumerate(messages, start=1):
            # content 可能是多模态列表（图文消息）：_one_line 里的 str() 会把它
            # 变成 Python repr，虽然难看但不会丢信息，也不会崩。
            role = str(message.get("role", ""))
            content = _one_line(message.get("content", ""), max_chars=max_chars)
            lines.append(f"  {msg_idx}. {role}: {content}")
    # response_content 用 `is not None` 判断：空字符串回复也是"有回复"，
    # 渲染出来才能看出模型确实回了空内容。
    if record.get("response_content") is not None:
        lines.append(
            "模型回复："
            + _one_line(record.get("response_content"), max_chars=max_chars)
        )
    if record.get("reasoning_content"):
        lines.append(
            "reasoning："
            + _one_line(record.get("reasoning_content"), max_chars=max_chars)
        )
    if record.get("error"):
        lines.append("错误：" + _one_line(record.get("error"), max_chars=max_chars))
    usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
    if usage:
        # usage 是结构化小对象，整体 JSON 输出比逐字段拼更好读。
        lines.append(f"usage：{json.dumps(usage, ensure_ascii=False)}")
    return "\n".join(lines)


def _format_generic_record(record: dict, *, max_chars: int, index: int) -> str:
    """未知类型的 JSONL 记录：截断长字符串后按缩进 JSON 原样展示。"""
    return "\n".join(
        [
            f"#{index} JSONL 记录",
            json.dumps(
                _truncate_record(record, max_chars=max_chars),
                ensure_ascii=False,
                indent=2,
            ),
        ]
    )


def _truncate_record(value, *, max_chars: int):
    """递归截断任意 JSON 值里的长字符串（保持结构不变）。"""
    if isinstance(value, str):
        return truncate_for_trace(value, max_chars)
    if isinstance(value, list):
        return [_truncate_record(item, max_chars=max_chars) for item in value]
    if isinstance(value, dict):
        return {
            key: _truncate_record(item, max_chars=max_chars)
            for key, item in value.items()
        }
    # 数字 / 布尔 / None 原样返回（截断对它们没有意义）。
    return value


def _log_record_summary(record: dict) -> str:
    """给 `data["records"]` 用的一行摘要（不读长文本，只取标识性字段）。"""
    if record.get("trace_id"):
        return f"trace {record.get('trace_id')} stop={record.get('stop_reason', '')}"
    if record.get("kind") and "messages" in record:
        return f"conversation {record.get('kind')} model={record.get('model', '')}"
    if record.get("kind") and "total_cost" in record:
        return f"cost {record.get('kind')} tokens={record.get('total_tokens', 0)}"
    if record.get("event_type"):
        return f"event {record.get('event_type')}"
    return "generic"
