"""编排结果数据层（M3，AGENTS.md §8 / §13）。

从 ``agent/task_orchestrator.py`` 按职责拆出（2026-10，纯移动、行为不变）：
这里只放**编排结果的数据结构与纯函数**——一次把控评估的结论、单个任务的
账目、整次编排的汇总，及其 JSON 序列化 / 重建与几条共享的文本工具。规划、
派发、把控的**行为**在 ``agent/task_orchestrator.py``（流程）与
``agent/task_govern.py``（简报把控）。

- ``ACCEPTED_STATUSES``：任务终态里"被计划层接受"的集合（accepted /
  rework_accepted）——派发、恢复、单任务执行三处共用，语义属记录层；
- ``EvalVerdict``：一次简报把控评估的结论（§8）；
- ``TaskResultRecord``：单个宏观任务的编排结果（§8 处置决策 + §10 有界重试的账目）；
- ``OrchestrationResult``：一次 ``TaskOrchestrator.run`` 的汇总（JSON 往返无损，
  §11 恢复与持久化的数据基础）；
- ``task_outcome_message``：任务结局 → 一行进度文案（CLI / GUI 直接展示）；
- ``brief_summary_text`` / ``report_handoff_path``：兼容 dict / 类型化对象两种
  存储形态的取值工具（本进程新产出 vs 从进度文件恢复）；
- ``truncate_text`` 放在 ``agent/task_plan.py``（最低层数据模块），本模块
  与交接注入、调研读回共用——放这里会与 task_handoff 成环（记录层引用
  CompletionBrief）。

硬边界：仅标准库 + ``agent.task_plan`` / ``agent.task_session`` /
``agent.task_handoff``；无 LLM 调用、无 I/O、无副作用——纯数据与纯函数，
风格对齐 ``agent/task_plan.py``（frozen dataclass + ``to_dict`` / ``from_dict``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.task_handoff import CompletionBrief
from agent.task_plan import TaskPlan, truncate_text
from agent.task_session import TaskRunReport

__all__ = [
    "ACCEPTED_STATUSES",
    "EvalVerdict",
    "TaskResultRecord",
    "OrchestrationResult",
    "build_user_message",
    "task_outcome_message",
    "brief_summary_text",
    "report_handoff_path",
]

# 任务最终状态集合（TaskResultRecord.status 里"被计划层接受"的取值）。
ACCEPTED_STATUSES = frozenset({"accepted", "rework_accepted"})


@dataclass(frozen=True)
class EvalVerdict:
    """一次简报把控评估的结论（§8）。"""

    # "accept"（通过）或 "rework"（返工）。
    verdict: str
    # verdict=rework 时给执行者的更正说明；accept 时为空串。
    correction: str = ""
    # 判断理由（人读，进任务 note / 诊断）。
    reason: str = ""


@dataclass(frozen=True)
class TaskResultRecord:
    """单个宏观任务的编排结果（§8 处置决策 + §10 有界重试的账目）。"""

    # 阶段契约 id（与 TaskContract.id 一致）。
    task_id: str
    # "accepted" / "rework_accepted" / "failed" / "skipped"（下游未就绪被跳过）。
    status: str
    # 实际发生的返工重派次数（续跑修复与接力重派合计，§8 有界）。
    redispatch_count: int
    # 历次 TaskRunReport（首次 + 每次重派），按序以 to_dict 存。
    reports: list = field(default_factory=list)
    # 历次把控评估用到的 CompletionBrief，按序以 to_dict 存。
    briefs: list = field(default_factory=list)
    # 一句话说明（通过理由 / 失败原因 / 跳过原因 / 异常摘要）。
    note: str = ""
    # 工作区检测结果（`agent/workspace_watch.py`，C 类并发的反馈层）：
    # **None = 本次没检测**（非 git 工作区 / 开关关闭 / 取快照失败）；
    # `[]` = 检测过、该任务的执行窗口内没有未归因改动；
    # 非空 = 窗口内出现、且不属于本任务声明产物的改动路径。
    # 非空**不等于**"验收一定失真、也不一定是别人改的"——本任务自己的额外产物同样
    # 会落在这里（git 只能说明这些路径变了）。它是一条**需要人来判断的线索**。
    unattributed_changes: list[str] | None = None

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（report / brief 容错两种形态）。"""

        def _plain(item: object) -> dict:
            return item if isinstance(item, dict) else item.to_dict()  # type: ignore[attr-defined]

        return {
            "task_id": self.task_id,
            "status": self.status,
            "redispatch_count": self.redispatch_count,
            "reports": [_plain(item) for item in self.reports],
            "briefs": [_plain(item) for item in self.briefs],
            "note": self.note,
            # None 与 [] 语义不同（未检测 / 检测过且干净），必须原样往返。
            "unattributed_changes": (
                None
                if self.unattributed_changes is None
                else list(self.unattributed_changes)
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "TaskResultRecord":
        """从 dict 重建（report / brief 嵌套自动还原为类型化对象）。"""
        raw_changes = payload.get("unattributed_changes")
        return cls(
            task_id=payload.get("task_id", ""),
            status=payload.get("status", ""),
            redispatch_count=int(payload.get("redispatch_count", 0)),
            reports=[
                item if isinstance(item, TaskRunReport) else TaskRunReport.from_dict(item)
                for item in (payload.get("reports") or [])
            ],
            briefs=[
                item if isinstance(item, CompletionBrief) else CompletionBrief.from_dict(item)
                for item in (payload.get("briefs") or [])
            ],
            note=payload.get("note", ""),
            unattributed_changes=(
                [str(item) for item in raw_changes]
                if isinstance(raw_changes, list)
                else None
            ),
        )


@dataclass(frozen=True)
class OrchestrationResult:
    """一次 ``TaskOrchestrator.run`` 的汇总结果（JSON 往返无损）。"""

    # "completed"（全部任务被把控接受）/ "rejected"（规划准入拒绝）/
    # "failed"（规划失败、空契约、或任一任务失败）。
    mode: str
    # 用户目标原文。
    goal: str
    # ok 时为规划产出的计划；拒绝 / 规划失败为 None；派发失败为原计划。
    plan: TaskPlan | None
    # 准入拒绝原因（mode="rejected" 时非空，透传给入口层）。
    rejection_reason: str = ""
    # 规划阶段错误（PlannerError / 解析校验错误 / 空契约），逐条人读。
    errors: list[str] = field(default_factory=list)
    # 逐任务结果（按拓扑序 / 跳过顺序）。
    task_results: list[TaskResultRecord] = field(default_factory=list)
    # 非致命告警（把控评估非法默认接受、简报不可读等）。
    warnings: list[str] = field(default_factory=list)
    # 面向用户的一句话汇总（completed / failed 含逐任务一行摘要）。
    user_message: str = ""
    # 本次编排的 id（多编排寻址的句柄）。空串 = 这次没落盘（规划期就失败 / 被拒），
    # 此时没有可寻址的对象，报一个 id 反而是误导。
    orchestration_id: str = ""

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（嵌套 TaskPlan / TaskResultRecord 一并转换）。"""
        return {
            "mode": self.mode,
            "goal": self.goal,
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "rejection_reason": self.rejection_reason,
            "errors": list(self.errors),
            "task_results": [record.to_dict() for record in self.task_results],
            "warnings": list(self.warnings),
            "user_message": self.user_message,
            "orchestration_id": self.orchestration_id,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "OrchestrationResult":
        """从 dict 重建（嵌套自动还原，JSON 往返无损）。"""
        plan_payload = payload.get("plan")
        return cls(
            mode=payload.get("mode", "failed"),
            goal=payload.get("goal", ""),
            plan=TaskPlan.from_dict(plan_payload) if isinstance(plan_payload, dict) else None,
            rejection_reason=payload.get("rejection_reason", ""),
            errors=list(payload.get("errors") or []),
            task_results=[
                item if isinstance(item, TaskResultRecord) else TaskResultRecord.from_dict(item)
                for item in (payload.get("task_results") or [])
            ],
            warnings=list(payload.get("warnings") or []),
            user_message=payload.get("user_message", ""),
            orchestration_id=payload.get("orchestration_id", ""),
        )


# ---------------------------------------------------------------------------
# 共享文本工具
# ---------------------------------------------------------------------------


def brief_summary_text(brief: object) -> str:
    """取简报要点（兼容 dict 存储形态与类型化对象两种形态）。"""
    if isinstance(brief, dict):
        return str(brief.get("summary") or "")
    return str(getattr(brief, "summary", "") or "")


def report_handoff_path(report: object) -> str:
    """取一份 ``TaskRunReport`` 的交接物落盘路径（兼容两种形态）。

    本进程内新产出的报告是 ``to_dict()`` 后的 dict；从进度文件恢复的记录经
    ``TaskResultRecord.from_dict`` 还原成 ``TaskRunReport`` 对象——两种形态都必须
    能取到路径，否则恢复后下游注入会静默拿不到上游交接物。
    """
    if isinstance(report, dict):
        return str(report.get("handoff_path") or "")
    return str(getattr(report, "handoff_path", "") or "")


# 任务结局进度行里附带的 note 长度上限（进度行是给人扫一眼的，不是报告）。
_OUTCOME_NOTE_MAX_CHARS = 200


def build_user_message(
    mode: str,
    task_results: list[TaskResultRecord],
    *,
    rejection_reason: str = "",
    errors: list[str] | None = None,
) -> str:
    """面向用户的编排汇总：结论一行 + 逐任务一行（id / status / 重派次数 / 简报要点）。

    2026-10 从编排器拆入（纯移动）：它只做"记录 → 人读文本"的格式化，
    与模式判定无关的纯函数。
    """
    lines: list[str] = []
    if mode == "completed":
        lines.append(f"编排完成：{len(task_results)} 个任务全部通过计划层把控。")
    elif mode == "rejected":
        lines.append(f"目标未被准入编排：{rejection_reason}")
    else:
        failed = [record.task_id for record in task_results if record.status == "failed"]
        skipped = [record.task_id for record in task_results if record.status == "skipped"]
        header = f"编排失败：{len(failed)} 个任务失败"
        if skipped:
            header += f"，{len(skipped)} 个下游任务被跳过"
        lines.append(header + "。")
        if errors:
            lines.append("规划错误：" + "；".join(errors))
    for index, record in enumerate(task_results, start=1):
        point = ""
        if record.briefs:
            point = brief_summary_text(record.briefs[-1])
        if not point:
            point = record.note or "（无简报要点）"
        lines.append(
            f"{index}. [{record.task_id}] {record.status}"
            f"（重派 {record.redispatch_count} 次）：{truncate_text(point, 200)}"
        )
    return "\n".join(lines)


def task_outcome_message(record: TaskResultRecord) -> str:
    """把一个任务结局转成一行进度文案（四种终态各有说法，供 CLI / GUI 直接展示）。"""
    if record.status == "accepted":
        return f"任务 {record.task_id} 完成（已通过计划层把控）。"
    if record.status == "rework_accepted":
        return (
            f"任务 {record.task_id} 完成（返工 {record.redispatch_count} 次后"
            "通过计划层把控）。"
        )
    if record.status == "failed":
        return (
            f"任务 {record.task_id} 失败："
            f"{truncate_text(record.note, _OUTCOME_NOTE_MAX_CHARS) or '（未给出原因）'}"
        )
    if record.status == "skipped":
        return (
            f"任务 {record.task_id} 被跳过："
            f"{truncate_text(record.note, _OUTCOME_NOTE_MAX_CHARS) or '（上游未通过）'}"
        )
    return f"任务 {record.task_id}：{record.status}"
