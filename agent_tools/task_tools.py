"""任务编排工具（M3 编排层的模型可调入口）。

**统一入口**：只有**一个** `task` 工具，动作由 `action` 参数决定
（`run` / `resume` / `status` / `detail`）。为什么不拆成四个工具：工具 schema 是
会话稳定前缀的一部分（每轮都随 prompt 发送），四个工具的 schema + 描述是四份常驻
开销；四个动作共享同一套参数与同一份返回契约，合并成一个入口只多一个 enum 参数。

关键设计不变量：

1. **递归深度上限在 `run()` 第一行拦截**（`agent.task_depth`）。任务工具只服务
   主对话层：实践层会话（`TaskSession`）内部执行时深度 ≥1，四个动作**一律拒绝**
   并说明原因——不是"工具坏了"，而是"这里不该派发子任务"。上限值来自
   `task.max_depth`（缺省 1 = 主对话层可派发、任务内部不可再派发）。
2. **「工具调用是否成功」≠「编排是否成功」**：编排跑完了但结局是 failed / rejected
   时仍返回 `ToolResult.ok`，结局写在 content 里。依据是 `harness.context.
   tool_observation_message` 的 `content or error` —— 两种写法模型看到的文本一样；
   而 `status="error"` 会进事件流，并会被 `FailurePolicy.fail_fast_on_tool_error`
   当成循环中止条件，那会把一个**可处置的结局**升级成不可处置。`fail` 只留给
   "没跑起来"：深度超限、参数缺失、目标非法 / 编排占用中、无进度可恢复、未知 task_id、
   引用的交接物文件读不到。
3. **返回只给摘要与引用，细节走 `detail` 分段取**。绝不把 `TaskResultRecord.to_dict()`
   原样回灌——它内含完整 `TaskRunReport`（验收命令输出 + 执行者整段总结），一份就能
   到几十 KB，会被 `agent.max_tool_result_chars` **从中间截断**，模型拿到半截 JSON，
   比不返回更糟。紧凑视图在构造期就按 `_CONTENT_MAX_CHARS` 封顶。
4. **结构化结果走 `data`**：`data` 不进 prompt（只给 trace / GUI），所以"给模型看的"
   与"给程序看的"分开写，不靠 content 复用。
5. **权限声明为 `LOCAL_WRITE`**：本工具**能**写工作区（编排会改文件），声明成
   `read_only` 是政策谎言；代价是只读动作（status / detail）也随它一起受该级别管辖。
   要在派发前加人工闸门，把工具名 `task` 加进 `tool_policy.require_confirmation_tools`
   即可（主循环**有**确认通道；任务会话内部没有确认通道）。

相关文档：`AGENTS.md`（编排设计）、
`docs/config-reference.md` 的 `task` 段（`task.max_depth` 等）。
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.task_depth import current_task_depth
from agent.task_handoff import CompletionBrief
from agent.task_orchestrator import TaskResultRecord
from agent.task_plan import TaskContract, artifact_requirement_text
from agent.task_service import (
    TaskOrchestrationService,
    TaskServiceError,
    compact_text,
    format_duration,
)
from agent.task_session import TaskRunReport
from agent.task_state import MODE_RUNNING, OrchestrationState
from agent_tools.base import BaseTool, ToolArguments, ToolPermission, ToolResult
from agent_tools.registry import ToolRegistry

__all__ = ["TaskTool", "register_task_tools"]

# 工具 content 的字符上限（构造期封顶，见模块 docstring 不变量 3）。
# 1200 是"够放三个阶段的状态 + 简报摘要 + 引用路径"的量级；超出部分一律换成
# 指向 detail / status 的提示，而不是让 LoopEngine 从中间截断。
_CONTENT_MAX_CHARS = 1200
# detail 单次返回的字符上限：按"一个 section 的人读明细"给预算，超出提示用
# `section` 换更小的维度或直接读文件。
_DETAIL_MAX_CHARS = 3000
# 单行片段的内联上限。
_GOAL_INLINE_CHARS = 200
_NOTE_INLINE_CHARS = 120
_SUMMARY_INLINE_CHARS = 200
_VERIFY_FAILURE_MAX = 5
_WARNINGS_INLINE = 1

_ACTIONS = ("run", "resume", "status", "detail")
_SECTIONS = ("brief", "handoff", "verify", "final", "scope")

_SECTION_LABELS = {
    "brief": "完成简报",
    "handoff": "交接物全文",
    "verify": "各次确定性验收结果",
    "final": "执行者最终总结",
    "scope": "验收与声明产物（写作用域参考）",
}


# ---------------------------------------------------------------------------
# 文本与数据投影小工具
# ---------------------------------------------------------------------------


def _clip(text: object, limit: int) -> tuple[str, bool]:
    """保留换行的截断（detail 正文用）；返回 (文本, 是否被截断)。"""
    raw = str(text or "")
    if len(raw) <= limit:
        return raw, False
    return raw[:limit], True


def _fit(lines: list[str], limit: int, hint: str) -> tuple[str, bool]:
    """把多行 content 压进 ``limit``；超出时追加"怎么拿全量"的提示。"""
    text = "\n".join(line for line in lines if line != "")
    if len(text) <= limit:
        return text, False
    marker = f"\n…（内容较长已截断；{hint}）"
    return text[: max(0, limit - len(marker))].rstrip() + marker, True


def _record_of(payload: object) -> TaskResultRecord | None:
    """把落盘进度里的 dict 记录还原为类型化记录（坏记录返回 None）。"""
    if isinstance(payload, TaskResultRecord):
        return payload
    if not isinstance(payload, dict):
        return None
    try:
        return TaskResultRecord.from_dict(payload)
    except Exception:  # noqa: BLE001 —— 单条坏记录不该让整个 detail 崩掉
        return None


def _state_records(state: OrchestrationState | None) -> list[TaskResultRecord]:
    """把落盘进度里的全部任务记录还原为类型化列表（坏记录静默跳过）。"""
    if state is None:
        return []
    restored = (_record_of(item) for item in state.task_results)
    return [record for record in restored if record is not None]


def _report_of(record: TaskResultRecord) -> TaskRunReport | None:
    """记录里**最后一次**运行报告（重派过就取最后一次，与编排层口径一致）。"""
    if not record.reports:
        return None
    item = record.reports[-1]
    if isinstance(item, TaskRunReport):
        return item
    if isinstance(item, dict):
        try:
            return TaskRunReport.from_dict(item)
        except Exception:  # noqa: BLE001
            return None
    return None


def _brief_of(record: TaskResultRecord) -> CompletionBrief | None:
    """记录里**最后一次**完成简报（把控评估的输入，字段固定且短）。"""
    if not record.briefs:
        return None
    item = record.briefs[-1]
    if isinstance(item, CompletionBrief):
        return item
    if isinstance(item, dict):
        try:
            return CompletionBrief.from_dict(item)
        except Exception:  # noqa: BLE001
            return None
    return None


def _artifact_refs(record: TaskResultRecord) -> list[str]:
    """该阶段的产物引用（交接物 + 简报），用于让模型知道细节去哪读。"""
    report = _report_of(record)
    if report is None:
        return []
    return [path for path in (report.handoff_path, report.brief_path) if path]


def _records_data(records: list[TaskResultRecord]) -> list[dict]:
    """结构化投影（进 `data`，不进 prompt）：只留判定与引用，不带 report 正文。"""
    payload: list[dict] = []
    for record in records:
        report = _report_of(record)
        payload.append(
            {
                "task_id": record.task_id,
                "status": record.status,
                "redispatch_count": record.redispatch_count,
                "note": record.note,
                "repair_rounds_used": report.repair_rounds_used if report else 0,
                "handoff_path": report.handoff_path if report else "",
                "brief_path": report.brief_path if report else "",
            }
        )
    return payload


def _status_label(status: str) -> str:
    """状态的中文注解（模型看懂"skipped 是上游没过"比看懂单词更重要）。"""
    return {
        "accepted": "已被计划层接受",
        "rework_accepted": "经返工重派后接受",
        "failed": "失败",
        "skipped": "被跳过（上游未通过）",
    }.get(status, status or "未知")


# ---------------------------------------------------------------------------
# content 构造：编排结局
# ---------------------------------------------------------------------------


def format_orchestration_result(result, state_path: str) -> tuple[str, dict]:
    """把 `OrchestrationResult` 压成紧凑 content + 结构化 data（供 action=run/resume）。"""
    records = [record for record in result.task_results]
    lines: list[str] = [f"任务编排结局：{result.mode}"]
    if result.orchestration_id:
        lines.append(f"编排 id：{result.orchestration_id}（细节与恢复都用它寻址）")
    if result.mode == "rejected":
        lines.append(f"准入拒绝原因：{compact_text(result.rejection_reason, 300)}")
        lines.append(
            "下一步：该目标的前置确定性不足（输入 / 产出 / 验收无法在开工前确定），"
            "请改用普通工具直接完成，或把它改写成「每阶段都能确定验收」的目标后重试。"
        )
    else:
        lines.append(f"目标：{compact_text(result.goal, _GOAL_INLINE_CHARS)}")
        if result.errors:
            for error in result.errors[:3]:
                lines.append(f"错误：{compact_text(error, 200)}")

    if records:
        lines.append(f"阶段（{len(records)} 个）：")
        for record in records:
            suffix = f"：{compact_text(record.note, _NOTE_INLINE_CHARS)}" if record.note else ""
            redispatch = (
                f"（返工 {record.redispatch_count} 次）" if record.redispatch_count else ""
            )
            lines.append(
                f"- {record.task_id} — {record.status}"
                f"（{_status_label(record.status)}）{redispatch}{suffix}"
            )

    refs = [
        f"- {record.task_id}：{' / '.join(_artifact_refs(record))}"
        for record in records
        if _artifact_refs(record)
    ]
    if refs:
        lines.append("产物引用（细节按需读，不要把全文倒进对话）：")
        lines.extend(refs)

    briefs = [
        f"- {record.task_id}：{compact_text(brief.summary, _SUMMARY_INLINE_CHARS)}"
        for record in records
        if (brief := _brief_of(record)) is not None
    ]
    if briefs:
        lines.append("简报摘要：")
        lines.extend(briefs)

    if result.warnings:
        lines.append(
            f"警告 {len(result.warnings)} 条：{compact_text(result.warnings[0], 200)}"
            + ("（其余用 action=status 查看）" if len(result.warnings) > _WARNINGS_INLINE else "")
        )

    if any(record.status not in ("accepted", "rework_accepted") for record in records):
        lines.append("提示：失败 / 被跳过的阶段可用 action=detail 看细节，action=status 看整体进度。")
    else:
        lines.append(
            '提示：细节用 task action=detail task_id="<阶段 id>" '
            'section="brief|handoff|verify|final"；'
            "写作用域参考用 section=\"scope\"（验收命令 + 声明产物，不是完整写集）。"
        )

    content, _ = _fit(
        lines, _CONTENT_MAX_CHARS, "完整结局用 action=status，细节用 action=detail"
    )
    data = {
        "action": "run",
        "mode": result.mode,
        "goal": result.goal,
        "orchestration_id": result.orchestration_id,
        "rejection_reason": result.rejection_reason,
        "errors": list(result.errors),
        "warnings": list(result.warnings),
        "warnings_count": len(result.warnings),
        "task_results": _records_data(records),
        "state_path": state_path,
    }
    return content, data


# ---------------------------------------------------------------------------
# content 构造：状态
# ---------------------------------------------------------------------------


def format_orchestration_list(entries, background, state_path: str, warnings) -> tuple[str, dict]:
    """把编排索引压成列表视图（``action=status`` 未指定 id 时）。

    一行一条（新 → 旧），只给"要不要继续处理它"所需的判定：状态、阶段接受进度、
    是否可续跑、更新时间。细节留在 `detail` / 带 id 的 `status`，避免把 N 条编排的
    全部内容倒进一次观测。
    """
    lines: list[str] = []

    if background is not None:
        if background.running:
            lines.append(
                f"后台编排 #{background.job_id}：运行中（已 "
                f"{format_duration(background.elapsed_seconds)}）："
                f"{compact_text(background.goal, _GOAL_INLINE_CHARS)}"
                + (f"｜{background.orchestration_id}" if background.orchestration_id else "")
            )
        elif background.error:
            lines.append(
                f"后台编排 #{background.job_id}：异常结束"
                f"（用时 {format_duration(background.elapsed_seconds)}）："
                f"{compact_text(background.error, 200)}"
            )
        else:
            mode = background.result.mode if background.result is not None else "未知"
            lines.append(
                f"后台编排 #{background.job_id}：已结束"
                f"（mode={mode}，用时 {format_duration(background.elapsed_seconds)}）"
            )

    if entries:
        lines.append(f"任务编排共 {len(entries)} 条（新 → 旧）：")
        for entry in entries:
            flags = [f"{entry.accepted_count}/{entry.planned_count} 阶段已接受"]
            if entry.resumable:
                flags.append("可续跑")
            updated = entry.updated_at or "（未记录）"
            lines.append(
                f"- {entry.orchestration_id} — {entry.mode}"
                f"（{'；'.join(flags)}）更新于 {updated}"
            )
            lines.append(f"    目标：{compact_text(entry.goal, _GOAL_INLINE_CHARS)}")
        lines.append(
            '细节：task action=status orchestration_id="<id>"，'
            '阶段明细：task action=detail task_id="<阶段 id>" section="brief|handoff|verify|final"'
            "（可带同一个 orchestration_id）。"
        )
        if any(entry.resumable for entry in entries):
            lines.append("存在可续跑的编排：task action=resume（缺省取最近一次可续跑的那条）。")
    elif state_path:
        lines.append(f"还没有任何编排记录（{state_path} 里没有索引或索引为空）。")
    else:
        lines.append("未配置 task.state_path：编排不落盘，因此没有可列出的历史。")

    if warnings:
        lines.append(
            f"索引自愈告警 {len(warnings)} 条：{compact_text(warnings[0], 200)}"
        )

    content, _ = _fit(
        lines, _CONTENT_MAX_CHARS, "完整列表见 task.state_path 指向的索引文件"
    )
    data = {
        "action": "status",
        "present": bool(entries),
        "orchestration_id": "",
        "entries": [entry.to_dict() for entry in entries],
        "count": len(entries),
        "warnings_count": len(warnings),
        "state_path": state_path,
        "background": (
            {
                "job_id": background.job_id,
                "running": background.running,
                "elapsed_seconds": round(background.elapsed_seconds, 1),
                "error": background.error,
                "orchestration_id": background.orchestration_id,
                "mode": background.result.mode if background.result is not None else "",
            }
            if background is not None
            else None
        ),
    }
    return content, data


def format_status(
    state: OrchestrationState | None,
    background,
    state_path: str,
) -> tuple[str, dict]:
    """把落盘进度 + 后台编排现场压成紧凑 content（供 action=status 指定 id 时）。"""
    lines: list[str] = []

    if background is not None:
        if background.running:
            lines.append(
                f"后台编排 #{background.job_id}：运行中（已 "
                f"{format_duration(background.elapsed_seconds)}）："
                f"{compact_text(background.goal, _GOAL_INLINE_CHARS)}"
            )
        elif background.error:
            lines.append(
                f"后台编排 #{background.job_id}：异常结束"
                f"（用时 {format_duration(background.elapsed_seconds)}）："
                f"{compact_text(background.error, 200)}"
            )
        else:
            mode = background.result.mode if background.result is not None else "未知"
            lines.append(
                f"后台编排 #{background.job_id}：已结束"
                f"（mode={mode}，用时 {format_duration(background.elapsed_seconds)}）"
            )

    records = _state_records(state)
    if state is None:
        if state_path:
            lines.append(
                f"读不到落盘进度（{state_path} 不存在 / 不可读 / 格式或版本不符）。"
            )
        else:
            lines.append("没有可读的编排进度：未配置 task.state_path（编排不落盘）。")
    else:
        updated = state.updated_at or "（未知）"
        lines.append(
            f"编排 {state.orchestration_id or '（无 id）'}：mode={state.mode}｜"
            f"{state_path or '（未落盘）'}｜更新于 {updated}"
        )
        lines.append(f"目标：{compact_text(state.goal, _GOAL_INLINE_CHARS)}")

        by_id = {record.task_id: record for record in records}
        contract_ids = [contract.id for contract in (state.plan.contracts if state.plan else [])]
        if contract_ids:
            lines.append(f"阶段（{len(contract_ids)} 个）：")
            for task_id in contract_ids:
                record = by_id.get(task_id)
                if record is None:
                    lines.append(f"- {task_id} — 未派发（没有结果记录）")
                    continue
                suffix = (
                    f"：{compact_text(record.note, _NOTE_INLINE_CHARS)}" if record.note else ""
                )
                lines.append(
                    f"- {task_id} — {record.status}（{_status_label(record.status)}）{suffix}"
                )
        elif records:
            lines.append(f"阶段（{len(records)} 个，计划不可读）：")
            for record in records:
                lines.append(f"- {record.task_id} — {record.status}（{_status_label(record.status)}）")

        pending = [task_id for task_id in contract_ids if task_id not in by_id] if contract_ids else []
        resumable = state.mode == MODE_RUNNING or any(
            record.status not in ("accepted", "rework_accepted") for record in records
        )
        if resumable:
            detail = f"，其中 {len(pending)} 个尚未派发" if pending else ""
            lines.append(
                f"可续跑：是{detail} —— 用 task action=resume 从安全点继续"
                "（不重新规划，已被接受的阶段不重做）。"
            )
        else:
            lines.append("可续跑：否（全部阶段都已被计划层接受）。")

        if state.warnings:
            lines.append(
                f"警告 {len(state.warnings)} 条：{compact_text(state.warnings[0], 200)}"
            )
        if contract_ids:
            # 写作用域参考（C 类）：主会话要靠它判断"现在改这个文件会不会踩到那次编排"。
            lines.append(
                '写作用域参考：task action=detail task_id="<阶段 id>" section="scope"'
                "（该阶段的验收命令 + 声明产物；**不是完整写集**，别当白名单用）"
            )
        if records:
            lines.append(
                '细节：task action=detail task_id="<阶段 id>" '
                'section="brief|handoff|verify|final|scope"'
            )

    all_records = records
    content, _ = _fit(lines, _CONTENT_MAX_CHARS, "完整进度见 task.state_path 指向的进度文件")
    data = {
        "action": "status",
        "present": state is not None,
        "mode": state.mode if state is not None else "",
        "goal": state.goal if state is not None else "",
        "orchestration_id": state.orchestration_id if state is not None else "",
        "updated_at": state.updated_at if state is not None else "",
        "warnings_count": len(state.warnings) if state is not None else 0,
        "task_results": _records_data(all_records),
        "state_path": state_path,
        "background": (
            {
                "job_id": background.job_id,
                "running": background.running,
                "elapsed_seconds": round(background.elapsed_seconds, 1),
                "error": background.error,
                "mode": background.result.mode if background.result is not None else "",
            }
            if background is not None
            else None
        ),
    }
    return content, data


# ---------------------------------------------------------------------------
# content 构造：细节
# ---------------------------------------------------------------------------


def _contract_of(state: OrchestrationState | None, task_id: str) -> TaskContract | None:
    """从落盘进度里取某阶段的契约（计划不可读 / 阶段不存在 → None）。"""
    plan = state.plan if state is not None else None
    if plan is None:
        return None
    return next((item for item in plan.contracts if item.id == task_id), None)


def _plan_contract_ids(state: OrchestrationState | None) -> list[str]:
    """计划里的全部阶段 id（含**尚未派发**的；计划不可读 → 空列表）。"""
    plan = state.plan if state is not None else None
    return [contract.id for contract in plan.contracts] if plan is not None else []


def _scope_lines(
    contract: TaskContract | None, status_text: str
) -> tuple[list[str], str, str]:
    """`section="scope"`：某阶段的**验收命令 + 声明产物**（C 类的"提示层"）。

    用途：主会话在后台编排运行期间要判断"我现在改某个文件会不会踩到它"。为什么把
    `scope` 做成独立的 detail 段而不是自动推送给主 agent：`background=true` 返回时
    **计划还不存在**（规划在后台线程里做），主 agent 只能主动来问。

    文案必须自己说清**它不是完整写集**（验收命令是任意 shell，足迹不可枚举；
    执行者也会写声明之外的辅助文件）。否则模型会把它当白名单用——"没列出来就能改"，
    那比不给更危险。
    """
    if contract is None:
        return (
            [
                "读不到这一阶段的契约（计划不可用：编排还没规划完、未落盘、"
                "或该阶段 id 不在计划里）。",
                "用 task action=status 确认阶段 id；计划未落盘时没有可查询的写作用域。",
            ],
            "无",
            "",
        )

    lines = [f"阶段 {contract.id} 的验收与声明产物（写作用域参考）{status_text}"]
    title = compact_text(contract.title, _GOAL_INLINE_CHARS)
    if title:
        lines.append(f"阶段目标：{title}")
    commands = [item for item in (contract.verify.commands or []) if str(item).strip()]
    if commands:
        lines.append(f"验收命令（{len(commands)} 条）：")
        lines.extend(f"- {compact_text(item, 200)}" for item in commands)
    else:
        lines.append("验收命令：无（该阶段只做产物断言）。")
    checks = list(contract.verify.artifacts or [])
    if checks:
        lines.append(f"声明产物（{len(checks)} 项）：")
        for check in checks:
            requirement = artifact_requirement_text(check)
            suffix = f"（{requirement}）" if requirement else ""
            lines.append(f"- {check.path}{suffix}")
    else:
        lines.append("声明产物：无（契约没写产物断言）。")
    if contract.handoff.items:
        lines.append(
            "交接物条目："
            + "、".join(compact_text(item, 60) for item in contract.handoff.items)
        )
    lines.append(
        "这不是完整写集：验收命令是任意 shell，它的足迹（import / 读写的任何文件、"
        "测试自己写的临时文件）都不在上面；执行者也常写声明之外的辅助文件。"
        "请把它当成「已知会变化的路径」，**不要**当成「没列出来就可以随便改」的白名单。"
    )
    lines.append(
        "若你（主会话）在这一阶段运行期间改动了这些路径或它们依赖的文件，"
        "本次验收的结论可能失真——编排侧的检测会把这类改动记为「未归因改动」并在结果里告警。"
    )
    return lines, "进度文件（TaskContract）", ""


def _detail_lines(
    record: TaskResultRecord | None,
    section: str,
    service: TaskOrchestrationService,
    *,
    contract: TaskContract | None = None,
) -> tuple[list[str], str, str]:
    """按 section 组装 detail 行；返回 (行, 数据来源说明, 引用路径)。

    引用路径非空表示"该 section 的内容来自某个文件"（data 里回传，便于排查）。
    ``record`` 为 None 只在 ``section="scope"``（问的是计划，不是执行记录）时出现。
    """
    report = _report_of(record) if record is not None else None
    status_text = f"（状态 {record.status}）" if record is not None else "（尚未派发）"
    header = f"阶段 {record.task_id if record is not None else ''} 的{_SECTION_LABELS[section]}{status_text}"

    if section == "scope":
        return _scope_lines(contract, status_text)

    if record is None:  # pragma: no cover - 上面已保证非 scope 时 record 必存在
        return [header, "该阶段没有执行记录。"], "无", ""

    if section == "brief":
        brief = _brief_of(record)
        if brief is None:
            return [header, "该阶段没有完成简报（未执行到验收通过，或简报不可读）。"], "进度文件", ""
        lines = [
            header,
            f"摘要：{brief.summary}",
            "产出：" + ("、".join(brief.produced) if brief.produced else "（未列出）"),
            f"结论：{brief.conclusions or '（无）'}",
            f"风险：{brief.risks or '（无）'}",
            f"与契约的偏离：{brief.deviations or '（无）'}",
        ]
        return lines, "进度文件（CompletionBrief）", ""

    if section == "handoff":
        if report is None or not report.handoff_path:
            return (
                [header, "该阶段没有交接物文件（未通过验收，或交接物生成失败）。"],
                "无",
                "",
            )
        path = _resolve_path(service.workspace_root, report.handoff_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _DetailUnavailable(
                f"交接物文件读不到（{report.handoff_path}）：{type(error).__name__}: {error}。"
                "该阶段可能是在别的工作区/机器上跑的，或文件已被清理。"
            ) from error
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, dict) or not items:
            return [header, f"交接物文件结构异常或为空：{report.handoff_path}"], "文件", report.handoff_path
        lines = [header]
        for key, value in items.items():
            lines.append(f"- {key}：{value}")
        return lines, f"文件 {report.handoff_path}", report.handoff_path

    if section == "verify":
        if report is None or not report.verify_reports:
            return [header, "该阶段没有验收记录（未执行到验收环节）。"], "进度文件", ""
        lines = [header]
        for index, verify in enumerate(report.verify_reports, start=1):
            verdict = "通过" if verify.ok else "不通过"
            lines.append(
                f"第 {index} 次验收：{verdict}（耗时 {verify.duration_ms} ms，"
                f"命令 {len(verify.command_results)} 条 / 产物断言 {len(verify.artifact_results)} 条）"
            )
            for failure in verify.failures[:_VERIFY_FAILURE_MAX]:
                lines.append(f"  - {failure}")
            if len(verify.failures) > _VERIFY_FAILURE_MAX:
                lines.append(f"  - …（其余 {len(verify.failures) - _VERIFY_FAILURE_MAX} 条已省略）")
        return lines, "进度文件（VerifyReport）", ""

    # section == "final"
    if report is None or not report.final_response:
        return [header, "该阶段没有执行者总结（未自然收尾）。"], "进度文件", ""
    return [header, report.final_response], "进度文件（TaskRunReport.final_response）", ""


class _DetailUnavailable(Exception):
    """detail 引用的文件读不到（工具层转成可行动的失败观测）。"""


def _resolve_path(workspace_root: Path, raw_path: str) -> Path:
    """把产物引用解析成绝对路径（落盘的是 POSIX 相对路径或绝对路径两种形态）。"""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return workspace_root / candidate


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


class TaskTool(BaseTool):
    """任务编排统一入口（`action=run` / `resume` / `status` / `detail`）。"""

    name = "task"
    description = (
        "任务编排（多阶段工程任务的入口）。用 action 选择动作："
        "run=把宏观目标交给编排层拆成 3~5 个阶段分别用独立会话执行、做确定性验收并汇总"
        "（goal 必填）；"
        "resume=上一次编排被中断后从落盘安全点续跑（不重新规划、已被接受的阶段不重做）；"
        "status=列出全部编排（不带 orchestration_id）或查看某一次的进度与结局（只读）；"
        "detail=读取某个阶段的细节（简报 / 交接物 / 验收结果 / 执行者总结）。"
        "系统会把多次编排分别留存（每次一个 id），用 orchestration_id 指定操作哪一次。"
        "run 适用：输入、产出与验收标准在开工前就能确定的多阶段工程任务；"
        "不适用：需要边做边探路的目标（会被准入拒绝，请直接用普通工具做）、一步就能做完的小事。"
        "默认阻塞到编排结束（可能数分钟）；background=true 则不阻塞主会话，"
        "结束时给一条进度提示，之后用 action=status 查看。"
    )
    category = "task"
    keywords = (
        "任务",
        "编排",
        "多阶段",
        "子任务",
        "后台任务",
        "分解",
        "task",
        "orchestrate",
        "orchestration",
        "pipeline",
        "background",
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(_ACTIONS),
                "description": "要执行的动作，语义见工具描述。",
            },
            "goal": {
                "type": "string",
                "description": "action=run 必填：宏观目标（一句话说清做什么，并给出可检查的完成口径）。",
            },
            "prior_context": {
                "type": "string",
                "description": (
                    "action=run 可选：上一次编排的简报与产物引用摘要，作为本次目标的前置输入。"
                ),
            },
            "task_id": {
                "type": "string",
                "description": "action=detail 必填：阶段 id（用 action=status 查看有哪些）。",
            },
            "orchestration_id": {
                "type": "string",
                "description": (
                    "可选：指定要操作哪一次编排（先用 action=status 不带它列出全部）。"
                    "status 不带 = 列出全部编排；detail 不带 = 最近一次；"
                    "resume 不带 = 最近一次可续跑的；run 忽略它（新编排由系统生成 id）。"
                ),
            },
            "section": {
                "type": "string",
                "enum": list(_SECTIONS),
                "description": (
                    "action=detail 必填：brief=完成简报；handoff=交接物全文；"
                    "verify=各次验收结果；final=执行者最终总结；"
                    "scope=该阶段的验收命令与声明产物（写作用域参考，**不是完整写集**）。"
                ),
            },
            "background": {
                "type": "boolean",
                "description": (
                    "action=run/resume 可选（默认 false）：true=后台运行，不阻塞主会话，"
                    "结束时提示，可用 action=status 查看进度。"
                ),
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, service: TaskOrchestrationService) -> None:
        """``service`` 必填：本工具不读全局配置，一切依赖由装配处注入。"""
        self.service = service
        super().__init__()

    # ---- 主入口 ----------------------------------------------------------

    def run(self, arguments: ToolArguments) -> ToolResult:
        """按 action 分发；第一行是递归深度拦截（见模块 docstring 不变量 1）。"""
        refusal = self._depth_refusal()
        if refusal is not None:
            return refusal

        action = str(arguments.get("action") or "").strip()
        if action not in _ACTIONS:
            return ToolResult.fail(
                f"未知的 action：{action!r}；可选：{'、'.join(_ACTIONS)}。"
            )
        try:
            if action == "run":
                return self._action_run(arguments, resume=False)
            if action == "resume":
                return self._action_run(arguments, resume=True)
            if action == "status":
                return self._action_status(arguments)
            return self._action_detail(arguments)
        except TaskServiceError as error:
            # 服务层的可预期失败（目标非法 / 已有编排在跑）→ 失败观测，不是崩溃。
            return ToolResult.fail(str(error), data={"action": action})
        except _DetailUnavailable as error:
            return ToolResult.fail(str(error), data={"action": action})

    # ---- 各 action -------------------------------------------------------

    def _action_run(self, arguments: ToolArguments, *, resume: bool) -> ToolResult:
        """action=run / resume：同步或后台跑一次编排。

        ``orchestration_id`` 只在 resume 上有意义（指定要续跑哪一次）；run 一律新起一次，
        传了也会被忽略——它由系统生成并回传在结果里。
        """
        goal = str(arguments.get("goal") or "")
        if not resume:
            prior_context = str(arguments.get("prior_context") or "").strip()
            if prior_context:
                # 本期只做字符串拼接：跨编排串接的"机制"留待后续，这里只保证不丢上下文。
                goal = f"{goal}\n\n[上一轮编排的上下文]\n{prior_context}"
        orchestration_id = (
            str(arguments.get("orchestration_id") or "").strip() if resume else ""
        )
        background = bool(arguments.get("background", False))

        if background:
            job = self.service.start_background(
                goal, resume=resume, orchestration_id=orchestration_id
            )
            content = (
                f"后台任务编排 #{job.job_id} 已启动（不阻塞主会话）。\n"
                f"目标：{compact_text(goal, _GOAL_INLINE_CHARS) or '（从落盘进度恢复）'}\n"
                "结束时会给一条进度提示；随时可用 task action=status 查看进度，"
                "task action=detail 读阶段细节。\n"
                "注意：同一时刻只允许一次编排；"
                "进程退出会中断后台编排，之后可用 task action=resume 从安全点续跑。\n"
                "工作区写入契约：本编排运行期间，**这个工作区由它写入**。"
                "你（主会话）在此期间不要对同一批文件做写操作——两边同时改，"
                "双方的验收都会失真（它可能把别人的改动当成自己的成果，"
                "也可能把自己的半成品失败归给契约）。"
                "需要改文件时先等它结束（task action=status 看进度），"
                "或者明确告诉用户你打算并行写同一批文件、并说明理由；只读操作（读文件、"
                "查看进度、分析）不受影响。"
            )
            data = {
                "action": "resume" if resume else "run",
                "background": True,
                "job_id": job.job_id,
                "goal": job.goal,
                "resume": resume,
                "orchestration_id": job.orchestration_id,
                "state_path": self.service.state_path,
            }
            return ToolResult.ok(content, data=data)

        result = self.service.run(
            goal, resume=resume, orchestration_id=orchestration_id
        )
        content, data = format_orchestration_result(result, self.service.state_path)
        return ToolResult.ok(content, data=data)

    def _action_status(self, arguments: ToolArguments) -> ToolResult:
        """action=status：带 id 看某一次，不带 id 列出全部（只读，不触发任何执行）。"""
        background = self.service.background_snapshot()
        orchestration_id = str(arguments.get("orchestration_id") or "").strip()
        if not orchestration_id:
            index = self.service.load_index()
            content, data = format_orchestration_list(
                index.entries, background, self.service.state_path, index.warnings
            )
            return ToolResult.ok(content, data=data)

        state = self.service.load_state(orchestration_id)
        if state is None:
            available = [entry.orchestration_id for entry in self.service.list_entries()]
            return ToolResult.fail(
                f"找不到编排 {orchestration_id!r} 的进度"
                + (
                    f"；现有编排：{'、'.join(available)}。"
                    if available
                    else "（当前没有任何编排记录）。"
                )
                + "先不带 orchestration_id 调一次 action=status 可列出全部。",
                data={
                    "action": "status",
                    "orchestration_id": orchestration_id,
                    "available": available,
                },
            )
        content, data = format_status(state, background, self.service.state_path)
        return ToolResult.ok(content, data=data)

    def _action_detail(self, arguments: ToolArguments) -> ToolResult:
        """action=detail：按 section 取某阶段细节（可带 orchestration_id 指定编排）。"""
        task_id = str(arguments.get("task_id") or "").strip()
        section = str(arguments.get("section") or "").strip()
        if not task_id or section not in _SECTIONS:
            return ToolResult.fail(
                "action=detail 需要 task_id 与 section："
                f"section 可选 {'、'.join(_SECTIONS)}；"
                "用 action=status 查看可用的 stage id。",
                data={"action": "detail"},
            )

        orchestration_id = str(arguments.get("orchestration_id") or "").strip()
        state = self.service.load_state(orchestration_id)
        records = _state_records(state)
        record = next((item for item in records if item.task_id == task_id), None)
        contract = _contract_of(state, task_id)
        # `scope` 问的是**计划**（契约），还没派发的阶段同样答得上来——这正是它的用途：
        # 主会话要判断"我现在改这个文件会不会踩到那次编排"，而未来阶段恰恰是最危险的。
        if record is None and not (section == "scope" and contract is not None):
            record_ids = [item.task_id for item in records]
            plan_ids = _plan_contract_ids(state)
            # 可行动文案必须列**真的能查的**阶段：`scope` 问的是计划（含尚未派发的阶段），
            # 其余 section 要执行记录——把计划里的阶段列给它们，等于指引模型去撞一次失败。
            available = plan_ids if section == "scope" else record_ids
            if not available:
                available = record_ids or plan_ids
            return ToolResult.fail(
                f"找不到阶段 {task_id!r} 的执行记录"
                + (f"；可用阶段：{'、'.join(available)}。" if available else "（当前没有任何编排记录）。")
                + "先用 task action=status 确认阶段 id。",
                data={
                    "action": "detail",
                    "task_id": task_id,
                    "orchestration_id": orchestration_id,
                    "available": available,
                },
            )

        lines, source, ref = _detail_lines(record, section, self.service, contract=contract)
        clipped, truncated = _clip("\n".join(lines), _DETAIL_MAX_CHARS)
        if truncated:
            tail = (
                f"\n…（已截断到 {_DETAIL_MAX_CHARS} 字符；完整内容见 {ref}）"
                if ref
                else f"\n…（已截断到 {_DETAIL_MAX_CHARS} 字符；可换更小的 section 分次读取）"
            )
            clipped += tail
        data = {
            "action": "detail",
            "task_id": task_id,
            "section": section,
            "status": record.status if record is not None else "未派发",
            "source": source,
            "artifact_path": ref,
            "truncated": truncated,
            "orchestration_id": state.orchestration_id if state is not None else "",
            "state_path": self.service.state_path,
        }
        return ToolResult.ok(clipped, data=data)

    # ---- 递归护栏 --------------------------------------------------------

    def _depth_refusal(self) -> ToolResult | None:
        """深度超限时返回失败观测（未超限返回 None）。

        判据是 `>=`：`max_depth=1` 时主对话层（0）放行、任务会话内（≥1）拒绝；
        `max_depth=0` 等于全层关闭本工具。文案是**给模型的指令**（怎么绕开这个
        限制继续干活），而不是给用户的报错——否则内层模型只会反复重试同一个调用。
        """
        depth = current_task_depth()
        if depth < self.service.max_depth:
            return None
        return ToolResult.fail(
            f"当前处于任务执行层（嵌套深度 {depth}，上限 {self.service.max_depth}）："
            "task 工具只在主对话层可用，不能在任务内部再派发或查询子任务。"
            "请在本任务内用现有工具（文件 / 命令等）直接完成工作，"
            "把结论写进最终总结与交接物，由上层决定后续动作。",
            data={"depth": depth, "max_depth": self.service.max_depth},
        )


def register_task_tools(
    registry: ToolRegistry,
    service: TaskOrchestrationService,
) -> None:
    """注册 task 工具（统一入口，一个工具四个动作）。

    与 `register_memory_tools` / `register_note_tools` 同一约定：本工具依赖
    装配好的服务对象（llm / 配置 / 权限策略 / 进度出口），所以**不进**
    `build_default_registry()`，由入口在拿到全部依赖后单独装配——且必须在
    `build_mode_runtimes()` 之前调用（模式前缀快照要固化工具 schema）。
    """
    registry.register(TaskTool(service))
