"""先调研再规划探针（探索式编排，AGENTS.md「准入与降级」）。

从 ``agent/task_orchestrator.py`` 按职责拆出（2026-10，纯移动、行为不变）：
准入拒绝但 Planner 附带 ``research_goal``（"先做一轮调研就有可能让目标变得
可规划"）且开关 ``task.research_then_replan`` 打开时，编排器构造本探针——
先派一个**有界调研子任务**，读回调研结论后带着结论**重新规划一次**。

``ResearchThenReplanner.run`` 成功返回重新规划的 ``PlannerResult``（编排器用
它的计划继续正常派发流程，目标仍记**用户原始目标**）；任何一步失败返回
``None``，调用方回落为**原拒绝结果**。

刻意的边界（都是设计选择，不是遗漏）：

- 调研任务是**规划期探针**，不是计划内的宏观阶段：不进 ``plan.contracts``
  （validate_plan 只校验计划内的 id，天然绕开）、不产出 ``TaskResultRecord``、
  不落 §11 安全点（规划期不落盘的既有口径；中断丢掉的只有这轮调研，步数
  有界）、不做工作区改动检测与简报把控——探针的质量闸是"重新规划是否
  成功"，弱产出 → 重规划失败 → 回落拒绝，不需要再叠一层把控；
- verify 留空：探索型阶段语义（产出无法预知），确定性验收对空 spec 天然
  通过，完成简报与交接物是唯一产出通道；
- **只调研 + 重规划各一次**：重规划失败即回落，不做"调研↔重规划"循环
  （那是编排层回边，§15 明确不做）；
- 调研结论经**报告落盘路径**读回（``read_findings``：完成简报摘要 + 交接物
  条目，与计划内任务同一套产物机制），不碰会话私有状态——测试替身只要
  返回带路径的报告即可参与。

硬边界：仅标准库 + ``agent.task_plan`` / ``agent.task_planner`` /
``agent.task_handoff`` / ``agent.task_session`` / ``agent.progress``；
``llm`` 只需 ``.chat(messages) -> str``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from agent.progress import ProgressSink, emit_progress
from agent.task_handoff import (
    HANDOFF_ITEM_MAX_CHARS,
    load_brief,
    load_handoff_document,
)
from agent.task_plan import (
    HandoffSpec,
    TaskBudget,
    TaskContract,
    VerifySpec,
    truncate_text,
)
from agent.task_planner import PlannerError, PlannerResult, TaskPlanner
from agent.task_session import TaskRunReport

__all__ = ["ResearchThenReplanner", "read_findings", "RESEARCH_CONTRACT_ID"]

# 调研探针的契约 id：**不进** ``plan.contracts``（validate_plan 只校验计划内的 id，
# 这里天然绕开校验），保留字形态避免与 Planner 产出的阶段 id 冲突。
RESEARCH_CONTRACT_ID = "__research__"

# 调研探针的步数预算：调研是规划期的**有界探针**，不是完整宏观任务——步数刻意
# 给小，超限即失败、回落为拒绝（不让"先调研"变成第二场大任务）。
_RESEARCH_MAX_STEPS = 30

# 调研探针的交接物条目（HandoffGenerator 以这些为键生成调研结论；读回侧
# ``read_findings`` 按"简报摘要 + 交接条目"取结论）。
_RESEARCH_HANDOFF_ITEMS = ("调研结论与事实清单", "对原目标规划的建议")


def read_findings(
    report: TaskRunReport,
    *,
    workspace_root: str | Path,
    artifacts_dir: str,
    namespace: str,
) -> str:
    """读调研探针的产出：完成简报摘要 + 交接物条目（宽松容错，缺失跳过）。

    读的是探针会话**报告里的落盘路径**（与计划内任务同一套产物机制，
    HandoffGenerator 真实生成），不是会话私有状态——测试替身只要返回
    带路径的报告即可参与，不依赖任何私有属性。
    """
    sections: list[str] = []
    brief = load_brief(report, workspace_root)
    if brief is not None and brief.summary:
        sections.append(f"完成简报摘要：{brief.summary}")
    document = load_handoff_document(
        RESEARCH_CONTRACT_ID,
        str(getattr(report, "handoff_path", "") or ""),
        workspace_root=workspace_root,
        artifacts_dir=artifacts_dir,
        namespace=namespace,
    )
    if document is not None and document.items:
        lines = [
            f"- {key}：{truncate_text(str(value), HANDOFF_ITEM_MAX_CHARS)}"
            for key, value in document.items.items()
        ]
        sections.append("交接物条目：\n" + "\n".join(lines))
    return "\n\n".join(sections)


class ResearchThenReplanner:
    """先调研再规划的一次性探针（每次触发构造一个实例）。"""

    def __init__(
        self,
        *,
        llm,
        make_session: Callable[[TaskContract], Any],
        workspace_root: str | Path,
        artifacts_dir: str,
        namespace: str,
        progress_sink: ProgressSink | None = None,
        planner_max_repair_rounds: int = 1,
        planner_env_facts=None,
    ) -> None:
        """协作者全部注入：``make_session`` 即编排器的会话工厂（测试替身同构）。"""
        self._llm = llm
        self._make_session = make_session
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        self._namespace = namespace
        self._progress_sink = progress_sink
        self._planner_max_repair_rounds = planner_max_repair_rounds
        self._planner_env_facts = planner_env_facts

    def run(
        self,
        *,
        user_goal: str,
        research_goal: str,
        warnings: list[str],
    ) -> PlannerResult | None:
        """派调研探针 → 读回结论 → 带结论重新规划一次（细节见模块 docstring）。"""
        contract = TaskContract(
            id=RESEARCH_CONTRACT_ID,
            title=research_goal,
            depends_on=[],
            input=(
                f"调研目标：{research_goal}\n"
                f"用户原始目标：{user_goal}\n"
                "你的结论将作为计划层的规划前置知识——请如实、具体，"
                "只报告调研到的事实与结论，不要臆测，不要试图直接实现原目标。"
            ),
            verify=VerifySpec(),
            handoff=HandoffSpec(items=list(_RESEARCH_HANDOFF_ITEMS)),
            budget=TaskBudget(max_steps=_RESEARCH_MAX_STEPS, max_redispatch=0),
        )
        emit_progress(
            self._progress_sink,
            "task",
            f"准入未通过但可先调研：派发调研任务 {contract.id}（{research_goal}）。",
            {"task_id": RESEARCH_CONTRACT_ID, "research_goal": research_goal},
        )
        try:
            session = self._make_session(contract)
            report = session.run()
        except Exception as error:  # noqa: BLE001 —— 探针失败不外抛，回落为拒绝
            note = (
                f"调研任务 {contract.id} 执行异常"
                f"（{type(error).__name__}: {error}），维持拒绝结论。"
            )
            if note not in warnings:
                warnings.append(note)
            emit_progress(
                self._progress_sink,
                "task",
                f"调研任务 {contract.id} 执行失败，维持拒绝结论。",
                {"task_id": RESEARCH_CONTRACT_ID, "outcome": "error"},
            )
            return None
        if not report.success:
            note = f"调研任务 {contract.id} 未正常完成，维持拒绝结论。"
            if note not in warnings:
                warnings.append(note)
            emit_progress(
                self._progress_sink,
                "task",
                f"调研任务 {contract.id} 未正常完成，维持拒绝结论。",
                {"task_id": RESEARCH_CONTRACT_ID, "outcome": "failed"},
            )
            return None

        prior_context = read_findings(
            report,
            workspace_root=self._workspace_root,
            artifacts_dir=self._artifacts_dir,
            namespace=self._namespace,
        )
        if not prior_context:
            note = "调研任务没有产出可读结论（完成简报与交接物均为空），维持拒绝结论。"
            if note not in warnings:
                warnings.append(note)
            return None

        enriched_goal = (
            f"{user_goal}\n\n"
            "---\n"
            f"[调研前置知识]（原调研目标：{research_goal}）以下是一次调研任务的"
            "结论，供规划参考；若据此已能写出各阶段的契约，请正常输出计划：\n"
            f"{prior_context}"
        )
        emit_progress(
            self._progress_sink,
            "task",
            "调研完成：正在带着调研结论重新规划。",
            {"task_id": RESEARCH_CONTRACT_ID, "outcome": "researched"},
        )
        try:
            replanned = TaskPlanner(
                self._llm,
                max_repair_rounds=self._planner_max_repair_rounds,
                env_facts=self._planner_env_facts,
            ).plan(enriched_goal)
        except PlannerError as error:
            note = f"调研后重新规划失败（{error}），维持拒绝结论。"
            if note not in warnings:
                warnings.append(note)
            return None
        if not replanned.ok:
            note = "调研后重新规划仍未产出合法计划，维持拒绝结论。"
            if note not in warnings:
                warnings.append(note)
            return None
        return replanned
