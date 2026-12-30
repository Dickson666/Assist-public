"""trace 记录的人读渲染（CLI 的 `/trace` 与 `trace_show` / `log_format` 工具共用）。

**为什么存在**：同一份 trace 详情原本在两个地方各渲染了一遍——`chat.py` 的
`show_trace_detail`（给人看）与 `agent_tools/trace_tools.py` 的
`_format_trace_detail`（给模型看）。字段顺序、容错分支、历史字段的处理几乎逐行
相同，只有三处**有意的差异**，而差异只存在于两份代码的比对里：

1. **长文本宽度**：CLI 保留多行（缩进对齐键值列表），模型侧折成单行并收到 240 字符
   ——模型读的不是完整文本，塞进去只会挤掉别的信息；
2. **每条调用的 `error`**：CLI 打（人要看失败原因），模型侧不打（完整信息在 trace 里，
   需要时用 `log_format` 逐条看）；
3. **关联事件**：CLI 逐条列（类型 + 时间），模型侧压成一行类型序列。

三处差异都收在 `TraceDetailStyle` 的两个冻结实例里（`CLI_STYLE` / `MODEL_STYLE`），
其余渲染只有一份实现 —— 以后加字段只改这里一处，两边不会各自漂移。

两个容易踩的坑（改这个文件前先看）：
- `selected_skills` / `tool_plan` / `tool_plan_error` 都是**已下线机制留下的历史字段**
  （技能选择 2026-09 下线、旧 ToolPlanner 已删除）：新写的 trace 不含它们，只有历史
  trace 文件才带，因此一律"有才渲染"——渲染一个恒空的块会让人以为该机制还在；
- `selected_tools` 在新语义下是"本会话允许的全部工具名"，不再是逐轮工具选择的结果，
  字段名沿用旧名，看到时不要理解成"这一轮挑了这些工具"。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from agent.trace import truncate_for_trace


def format_list(value) -> str:
    """把可选列表字段格式化成一行；空值统一显示"无"（而不是 None/空串）。"""
    if not value:
        return "无"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) or "无"
    # 非列表（旧 trace 可能写成字符串）直接字符串化，不做二次解析。
    return str(value)


def one_line(value, *, max_chars: int = 160) -> str:
    """把任意值压成单行短文本：换行换成空格，再按 trace 的截断规则限长。"""
    text = str(value or "").replace("\n", " ").strip()
    return truncate_for_trace(text, max_chars)


def multiline_value(value, *, max_chars: int = 800) -> str:
    """保留多行的长文本字段（先截断再缩进，避免缩进把预算吃掉）。

    缩进 4 空格是为了在 trace 详情的键值列表里视觉对齐；单行内容不缩进，
    因此调用方可以放心地把它接在 `"  key: "` 之后。
    """
    text = truncate_for_trace(str(value or "").strip(), max_chars)
    if "\n" not in text:
        return text
    return "\n    " + text.replace("\n", "\n    ")


@dataclass(frozen=True)
class TraceDetailStyle:
    """两处渲染的差异点（都只有三处，见模块 docstring）。"""

    long_text: Callable[[object], str]
    """长文本字段（user_message / final_response）怎么渲染。"""

    include_call_error: bool
    """每条工具调用是否附 `error` 一行。"""

    inline_events: bool
    """True = 关联事件压成一行类型序列；False = 逐条行（类型 + 时间）。"""


CLI_STYLE = TraceDetailStyle(
    long_text=multiline_value,
    include_call_error=True,
    inline_events=False,
)

MODEL_STYLE = TraceDetailStyle(
    long_text=lambda value: one_line(value, max_chars=240),
    include_call_error=False,
    inline_events=True,
)


def trace_detail_lines(
    trace: Mapping,
    *,
    linked_events: Sequence[Mapping] | None = None,
    style: TraceDetailStyle = MODEL_STYLE,
) -> list[str]:
    """把一条 trace 渲染成缩进文本行（不打印，由调用方决定怎么输出）。

    `trace` 既可以是原始 trace 记录，也可以是已经规整过的详情字典
    （`agent_tools.trace_tools._trace_detail` 的产物）：所有字段都经 `.get()`
    取，缺字段不报错——历史 trace 文件里什么形态都出现过。
    """
    events = list(linked_events or ())
    lines = [
        f"Agent trace: {trace.get('trace_id', 'unknown')}",
        f"  timestamp: {trace.get('timestamp', '')}",
        f"  stop_reason: {trace.get('stop_reason', '')}",
        f"  selected_tools: {format_list(trace.get('selected_tools'))}",
    ]
    # 技能选择已下线（2026-09）：只有历史 trace 才带 selected_skills，非空才渲染，
    # 避免每行都出现一个恒空的 "selected_skills: 无"。
    if trace.get("selected_skills"):
        lines.append(f"  selected_skills: {format_list(trace.get('selected_skills'))}")
    tool_calls = list(trace.get("tool_calls") or [])
    lines.append(f"  tool_calls: {len(tool_calls)}")
    lines.append(f"  user_message: {style.long_text(trace.get('user_message', ''))}")

    tool_plan = trace.get("tool_plan")
    # tool_plan 是有则渲染、无则整块省略（新语义的 trace 没有它）——渲染一个空的
    # tool_plan 块会让人以为规划功能还在。
    if isinstance(tool_plan, dict):
        lines.extend(
            [
                "  tool_plan:",
                f"    needs_tools: {tool_plan.get('needs_tools')}",
                f"    categories: {format_list(tool_plan.get('categories'))}",
                f"    keywords: {format_list(tool_plan.get('keywords'))}",
                f"    reason: {one_line(tool_plan.get('reason', ''))}",
            ]
        )
    if trace.get("tool_plan_error"):
        lines.append(f"  tool_plan_error: {one_line(trace.get('tool_plan_error'))}")

    if tool_calls:
        lines.append("  calls:")
        for index, call in enumerate(tool_calls, start=1):
            # 每条调用只渲染"工具名 + 状态 + 成功与否"这三个最能定位问题的字段，
            # 完整参数在 trace 里（体量大，塞进观测会挤掉别的信息）。
            lines.append(
                f"    {index}. {call.get('tool_name', '')} "
                f"status={call.get('status', '')} "
                f"success={call.get('success', '')}"
            )
            # intent 是旧语义留下的字段：新路径不写，这里保持兼容显示。
            if call.get("intent"):
                lines.append(f"       intent: {one_line(call.get('intent'))}")
            if style.include_call_error and call.get("error"):
                lines.append(f"       error: {one_line(call.get('error'))}")

    if style.inline_events:
        # 详情字典里带现成的 `linked_event_types`（trace_tools 的 `_trace_detail`
        # 算好的）；直接喂原始 trace 时从事件对象里现取，免得"压缩态"静默丢信息。
        types = trace.get("linked_event_types")
        if types is None:
            types = [str(event.get("event_type", "event")) for event in events]
        if types:
            lines.append("  linked_events: " + ", ".join(str(item) for item in types))
    elif events:
        lines.append("  linked_events:")
        for event in events:
            lines.append(
                f"    {event.get('event_type', 'event')}  "
                f"{event.get('timestamp', '')}"
            )

    lines.append(f"  final_response: {style.long_text(trace.get('final_response', ''))}")
    return lines
