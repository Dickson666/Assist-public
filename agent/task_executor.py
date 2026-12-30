"""派发与执行（M3，AGENTS.md §3.3 / §8 / §10）。

从 ``agent/task_orchestrator.py`` 按职责拆出（2026-10，纯移动、行为不变）：
编排器保留"流程壳"（规划 → 恢复 → 派发调用 → 汇总与安全点落盘），本模块承接
两条执行侧的循环：

- **``TaskDispatcher``：拓扑序串行派发循环**（§3.3 v1 不并行）。逐个任务：
  复用安全点记录（不建会话）→ 上游未就绪的 ``skipped`` → 委托 ``TaskExecutor``
  执行；``plan_editing_enabled`` 打开时，任务被接受后自动**冻结**该阶段（护栏、
  不占编辑预算），再按模型给出的 ops 编辑剩余计划（``agent.task_plan.apply_edit_ops``，
  单次编排最多 3 条有效 op）、重算拓扑序并把游标退回第一个尚无结果记录的任务；
  每个任务产出一条记录后经 ``persist`` 回调落一个安全点（§11——编排器注入
  ``self._persist``，测试 spy 的拦截语义不变）；
- **``TaskExecutor``：单任务执行壳**——执行 → 简报把控（§8，仅凭简报）→
  有界返工重派（续跑修复 / 接力重派按上下文占用分流）→ 工作区窗口检测
  （``agent.workspace_watch.ExecutionWindowWatch``，只提示不阻断）；
  异常边界：非 ``HandoffGenerationError`` 异常只标记**本任务** failed、不中断
  整体（``HandoffGenerationError`` 按设计由 TaskSession 内部消化，逃逸即契约
  破坏——原样上抛）。

协作者全部**运行期注入**（编排器每次 ``run`` 按当次编排构造实例）：``llm``、
``make_session``、``workspace_root`` / ``artifacts_dir`` / ``namespace``（交接物
读取与命名空间落盘口径）、``watch_enabled`` / ``ignore_prefixes``（检测窗口的
豁免前缀，编排器按自身账目算好）、``progress_sink``、``resume_max_context_chars``
（续跑 / 接力分流阈值）、``persist``（安全点回调，仅 Dispatcher）。

硬边界：仅标准库 + ``agent.task_*`` / ``agent.workspace_watch`` / ``harness``；
``llm`` 只需 ``.chat(messages) -> str``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from agent.progress import ProgressSink, emit_progress
from agent.task_govern import FALLBACK_CORRECTION, evaluate_brief
from agent.task_handoff import (
    CompletionBrief,
    HandoffGenerationError,
    build_first_dispatch_context,
    build_redispatch_context,
    load_brief,
)
from agent.llm_json import extract_json_object
from agent.task_plan import (
    TaskContract,
    TaskPlan,
    apply_edit_ops,
    set_frozen,
    truncate_text,
    validate_plan,
)
from agent.task_records import (
    ACCEPTED_STATUSES,
    TaskResultRecord,
    report_handoff_path,
    task_outcome_message,
)
from agent.task_session import TaskRunReport
from agent.task_state import MODE_RUNNING
from agent.workspace_watch import ExecutionWindowWatch

__all__ = ["TaskDispatcher", "TaskExecutor", "NOTE_MAX_CHARS"]

# 任务结果 note 的长度上限（异常摘要 / 失败原因截断，防报告膨胀）。
NOTE_MAX_CHARS = 500

# 单次编排的计划编辑 op 有效条数上限（模型给的 ops 超出部分不应用）。
_MAX_EDIT_OPS = 3


class TaskExecutor:
    """单任务执行 + 简报把控 + 有界返工重派（§8 / §10）。"""

    def __init__(
        self,
        *,
        llm,
        make_session: Callable[[TaskContract], Any],
        workspace_root: str | Path,
        artifacts_dir: str,
        namespace: str,
        watch_enabled: bool,
        ignore_prefixes: list[str],
        progress_sink: ProgressSink | None,
        resume_max_context_chars: int,
    ) -> None:
        """协作者见模块 docstring；``make_session`` 即编排器的会话工厂。"""
        self._llm = llm
        self._make_session = make_session
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        self._namespace = namespace
        self._watch_enabled = bool(watch_enabled)
        self._ignore_prefixes = [str(item) for item in ignore_prefixes]
        self._progress_sink = progress_sink
        self._resume_max_context_chars = resume_max_context_chars

    # ---- 对外入口 ---------------------------------------------------------

    def execute(
        self,
        contract: TaskContract,
        *,
        first_handoff_context: str = "",
        warnings: list[str],
    ) -> TaskResultRecord:
        """执行单个任务并做简报把控（§8 处置决策，重派有界 §10）。

        ``first_handoff_context`` 为首次派发的下行注入包（§7 上游交接条目摘要，
        由派发侧组装；无直接上游时为空串）。
        """
        reports: list[dict] = []
        briefs: list[dict] = []
        redispatch_count = 0
        max_redispatch = max(0, int(contract.budget.max_redispatch))
        # 工作区检测：任务**执行窗口**（含重派）前后的快照。窗口里出现、且不属于
        # 本任务声明产物的改动 = 未归因改动（可能是本任务的额外产物，也可能是
        # 另一个写者）。构造即取"窗口前"快照；findings() 只算一次。
        watch = ExecutionWindowWatch(
            task_id=contract.id,
            workspace_root=self._workspace_root,
            declared_paths=[check.path for check in contract.verify.artifacts],
            ignore_prefixes=self._ignore_prefixes,
            warnings=warnings,
            progress_sink=self._progress_sink,
            enabled=self._watch_enabled,
        )

        def finish(status: str, note: str) -> TaskResultRecord:
            findings = watch.findings()
            raw_paths = watch.paths
            return TaskResultRecord(
                task_id=contract.id,
                status=status,
                redispatch_count=redispatch_count,
                reports=list(reports),
                briefs=list(briefs),
                note=truncate_text(
                    f"{note}{('　' + findings) if findings else ''}", NOTE_MAX_CHARS
                ),
                unattributed_changes=(
                    None if raw_paths is None else list(raw_paths)
                ),
            )

        # 首次执行（异常边界：非 HandoffGenerationError → 该任务 failed）。
        try:
            session = self._make_session(contract)
            report = session.run(handoff_context=first_handoff_context)
        except HandoffGenerationError:
            raise  # 设计上由 TaskSession 内部消化；逃逸即契约破坏，不上报。
        except Exception as error:  # noqa: BLE001 —— 单任务异常不中断整体
            return finish(
                "failed",
                f"任务执行异常（{type(error).__name__}: {error}）",
            )
        reports.append(report.to_dict())

        while True:
            if not report.success:
                return finish("failed", report.message or "任务运行报告 success=False")

            brief = load_brief(report, self._workspace_root)
            if brief is None:
                # 简报是唯一把控通道；不可读时按"评估失败默认接受"口径放行，
                # 不阻塞流水线（与把控评估非法同口径），告警暴露给入口层。
                warnings.append(
                    f"任务 {contract.id}：完成简报不可读"
                    f"（brief_path={getattr(report, 'brief_path', '') or '（空）'}），"
                    "把控默认接受。"
                )
                return finish(
                    "rework_accepted" if redispatch_count else "accepted",
                    "完成简报不可读，把控默认接受（见 warnings）。",
                )
            briefs.append(brief.to_dict())

            verdict = evaluate_brief(
                llm=self._llm,
                contract=contract,
                brief=brief,
                warnings=warnings,
                progress_sink=self._progress_sink,
            )
            if verdict.verdict != "rework":
                return finish(
                    "rework_accepted" if redispatch_count else "accepted",
                    verdict.reason or "简报把控通过。",
                )

            # 返工：先查重派上界（§8 每任务至多 max_redispatch 次，默认 1）。
            if redispatch_count >= max_redispatch:
                return finish(
                    "failed",
                    f"简报把控判定返工，但重派次数已达上界（{max_redispatch}）："
                    f"{verdict.reason or '（未给出理由）'}",
                )
            correction = (
                verdict.correction or verdict.reason or FALLBACK_CORRECTION
            )
            redispatch_count += 1

            try:
                if self._context_is_short(report):
                    # 续跑修复：同一会话实例，更正说明作为新输入（§8）。
                    report = session.resume(correction=correction)
                else:
                    # 接力重派：全新会话 + 紧凑更正包（原契约不动，§8）。
                    session = self._make_session(contract)
                    report = session.run(
                        handoff_context=build_redispatch_context(
                            contract,
                            correction,
                            brief,
                            report,
                            workspace_root=self._workspace_root,
                            artifacts_dir=self._artifacts_dir,
                            namespace=self._namespace,
                        )
                    )
            except HandoffGenerationError:
                raise
            except Exception as error:  # noqa: BLE001 —— 重派异常同样只标记本任务
                return finish(
                    "failed",
                    f"返工重派执行异常（{type(error).__name__}: {error}）",
                )
            reports.append(report.to_dict())

    # ---- 续跑 / 接力分流 ---------------------------------------------------

    def _context_is_short(self, report: TaskRunReport) -> bool:
        """续跑修复 / 接力重派分流（§8）：context_chars <= 阈值 → 续跑。

        字段缺失（T3 并行任务未落地）时视为上下文占用未知，保守走接力重派。
        """
        context_chars = getattr(report, "context_chars", None)
        try:
            return float(context_chars) <= float(self._resume_max_context_chars)
        except (TypeError, ValueError):
            return False


class TaskDispatcher:
    """拓扑序串行派发循环（§3.3；``seeded_records`` 中的任务直接复用、不建会话）。

    每个任务产出一条记录后经 ``persist`` 回调落盘一次（**安全点**，§11）：中断
    只会丢掉当前那一个任务，已接受的任务在编排器 ``_resume`` 里被复用。

    返回 ``(task_results, plan)``：``plan`` 是**实际执行用**的计划——
    ``allow_plan_editing`` 打开时它可能已被编辑改写过，调用方必须拿它去构造
    ``OrchestrationResult`` 与终态落盘，否则对外呈现的计划会与实际执行的脱节。
    """

    def __init__(
        self,
        *,
        llm,
        make_session: Callable[[TaskContract], Any],
        workspace_root: str | Path,
        artifacts_dir: str,
        namespace: str,
        watch_enabled: bool,
        ignore_prefixes: list[str],
        progress_sink: ProgressSink | None,
        resume_max_context_chars: int,
        allow_plan_editing: bool,
        persist: Callable[..., None],
    ) -> None:
        """协作者见模块 docstring；``persist`` 即编排器的安全点落盘方法。"""
        self._llm = llm
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        self._namespace = namespace
        self._progress_sink = progress_sink
        self._allow_plan_editing = bool(allow_plan_editing)
        self._persist = persist
        self._executor = TaskExecutor(
            llm=llm,
            make_session=make_session,
            workspace_root=workspace_root,
            artifacts_dir=artifacts_dir,
            namespace=namespace,
            watch_enabled=watch_enabled,
            ignore_prefixes=ignore_prefixes,
            progress_sink=progress_sink,
            resume_max_context_chars=resume_max_context_chars,
        )

    # ---- 对外入口 ---------------------------------------------------------

    def dispatch(
        self,
        *,
        goal: str,
        plan: TaskPlan,
        topo_order: list[str],
        contracts_by_id: dict[str, TaskContract],
        seeded_records: dict[str, TaskResultRecord],
        warnings: list[str],
    ) -> tuple[list[TaskResultRecord], TaskPlan]:
        status_by_id: dict[str, str] = {
            task_id: record.status for task_id, record in seeded_records.items()
        }
        # 各任务被接受后最后一次会话报告的交接物落盘路径（供下游首次注入，§7）。
        accepted_handoff_paths: dict[str, str] = {
            task_id: report_handoff_path(record.reports[-1])
            for task_id, record in seeded_records.items()
            if record.status in ACCEPTED_STATUSES and record.reports
        }
        # 初始化编辑计数器和已完成任务集合（用于计划编辑后重置调度游标）
        edit_count = 0
        # 种子记录（恢复场景里被复用的已接受任务）不会再走循环里的 append/add 路径，
        # 必须预置进来：否则编辑重置游标时会指回它们，造成同一条记录被重复追加。
        completed_task_ids: set[str] = set(seeded_records)
        task_results: list[TaskResultRecord] = []
        i = 0
        while i < len(topo_order):
            task_id = topo_order[i]
            seeded = seeded_records.get(task_id)
            if seeded is not None:
                # 复用安全点：已有报告 / 简报 / 交接物，产物不重做（§11）。
                task_results.append(seeded)
                emit_progress(
                    self._progress_sink,
                    "task",
                    f"复用已完成任务 {task_id}（{seeded.status}），不重跑。",
                    {"task_id": task_id, "status": seeded.status, "reused": True},
                )
                i += 1
                continue
            contract = contracts_by_id[task_id]
            emit_progress(
                self._progress_sink,
                "task",
                f"派发任务 {task_id}：{contract.title}",
                {"task_id": task_id, "title": contract.title},
            )
            unmet = [
                dep
                for dep in contract.depends_on
                if status_by_id.get(dep) not in ACCEPTED_STATUSES
            ]
            if unmet:
                record = TaskResultRecord(
                    task_id=task_id,
                    status="skipped",
                    redispatch_count=0,
                    reports=[],
                    briefs=[],
                    note=(
                        "上游任务未通过（" + "、".join(unmet) + "），按拓扑序跳过，"
                        "未创建会话。"
                    ),
                )
            else:
                first_context = build_first_dispatch_context(
                    contract,
                    accepted_handoff_paths,
                    workspace_root=self._workspace_root,
                    artifacts_dir=self._artifacts_dir,
                    namespace=self._namespace,
                    warnings=warnings,
                )
                record = self._executor.execute(
                    contract, first_handoff_context=first_context, warnings=warnings
                )
            task_results.append(record)
            completed_task_ids.add(task_id)
            status_by_id[task_id] = record.status
            if record.status in ACCEPTED_STATUSES and record.reports:
                accepted_handoff_paths[task_id] = report_handoff_path(record.reports[-1])
            emit_progress(
                self._progress_sink,
                "task",
                task_outcome_message(record),
                {"task_id": task_id, "status": record.status},
            )
            # 计划编辑逻辑（在任务被接受后，根据简报生成的编辑操作修改剩余计划）
            cursor_reset = False  # 是否已重置调度游标
            break_loop = False    # 是否应跳出循环（无剩余任务）
            if self._allow_plan_editing and record.status in ACCEPTED_STATUSES:
                # 先冻结刚被接受的阶段：frozen = 已验收的工作不可再被编辑改动。冻结是
                # 护栏、不占编辑预算（预算耗尽后接受的阶段同样要受保护）；set_frozen
                # 对已冻结目标是同值幂等，这里可以无条件调用。
                frozen_plan = set_frozen(plan, task_id, True)
                if frozen_plan is not plan:
                    plan = frozen_plan
                    contracts_by_id = {c.id: c for c in plan.contracts}
            if (
                self._allow_plan_editing
                and record.status in ACCEPTED_STATUSES
                and edit_count < _MAX_EDIT_OPS
            ):
                edited_plan, applied = self._edit_remaining_plan(
                    plan=plan,
                    record=record,
                    task_id=task_id,
                    budget=_MAX_EDIT_OPS - edit_count,
                )
                edit_count += applied
                # 应用所有操作后，验证新计划。只有"真的发生了改动"才重置游标：
                # 原语对非法输入抛 ValueError（apply_edit_ops 已逐条跳过）、对幂等
                # 输入返回原对象，所以同一性判断就够——模型返回 {"ops": []} 不应
                # 触发任何重置。
                validation = validate_plan(edited_plan)
                if validation.ok and edited_plan is not plan:
                    # 编辑成功：更新当前工作计划和相关数据结构
                    plan = edited_plan
                    topo_order = list(validation.topo_order)
                    contracts_by_id = {c.id: c for c in plan.contracts}
                    # 重置调度游标到第一个尚无结果记录的任务
                    new_i = None
                    for idx, tid in enumerate(topo_order):
                        if tid not in completed_task_ids:
                            new_i = idx
                            break
                    if new_i is None:
                        # 没有剩余任务需要处理，跳出循环
                        break_loop = True
                    else:
                        # 游标退回第一个尚无结果记录的任务；本轮落盘照常进行（见下），
                        # 只是不走 i += 1。
                        i = new_i
                        cursor_reset = True
                # 如果编辑验证失败，则放弃编辑，保持原计划不变
            if break_loop:
                # 没有剩余任务，直接跳出循环
                break
            # §11「每任务一个安全点」不因编辑而破例：编辑发生的这一轮同样要落盘
            # （此时 plan 已是编辑后的计划）。否则编辑态下一次中断会把已接受的任务
            # 丢出安全点，恢复时被重跑。
            self._persist(
                goal=goal,
                plan=plan,
                records=task_results,
                warnings=warnings,
                mode=MODE_RUNNING,
            )
            if not cursor_reset:
                i += 1
            # cursor_reset 为 True 时 i 已被设为第一个未完成任务，直接继续循环
        return task_results, plan

    # ---- 计划编辑（剩余计划的模型改写） -------------------------------------

    def _edit_remaining_plan(
        self,
        *,
        plan: TaskPlan,
        record: TaskResultRecord,
        task_id: str,
        budget: int,
    ) -> tuple[TaskPlan, int]:
        """任务被接受后：取简报摘要问模型要 ops，应用到剩余计划。

        返回 ``(edited_plan, applied)``：``edited_plan`` 可能是原对象（无有效
        改动，调用方用同一性判断决定是否重置游标）；``applied`` 是本次消耗的
        预算条数（上限由 ``budget`` = 剩余额度限定）。合法性护栏（成环 / 冻结）
        在 ``agent.task_plan``（五种原语 + ``apply_edit_ops``）。
        """
        # 构建学习上下文：取该任务最后一次运行报告对应的简报摘要，截断到 200 字符
        brief_summary = ""
        if record.briefs:
            # 假设 CompletionBrief 有 summary 属性
            brief_summary = CompletionBrief.from_dict(record.briefs[-1]).summary
        learning_context = truncate_text(brief_summary, 200)

        # 准备给 LLM 的提示词
        system_prompt = (
            "你是计划层的编辑助手。根据给定的任务完成简报摘要，你需要生成一系列计划编辑操作，"
            "以改进后续任务的依赖关系或结构。你只能输出JSON对象，格式：{\"ops\": [{\"op\": \"add_dependency|remove_dependency|add_contract|remove_contract|set_frozen\", ...}]}."
            "支持的操作类型：add_dependency（需要src_id和dst_id）、remove_dependency（需要src_id和dst_id）、"
            "add_contract（需要完整的TaskContract对象作为契约）、remove_contract（需要contract_id）、set_frozen（需要contract_id和frozen布尔值）。"
            "如果不需要编辑，请返回{\"ops\": []}。"
        )
        user_prompt = f"学习上下文（任务{task_id}的简报摘要）：{learning_context}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            raw_response = self._llm.chat(messages)
        except Exception:
            raw_response = ""

        # 提取 JSON 对象（与把控评估同口径：非 dict 一律当没有 ops——首版实现
        # 此处缺 isinstance 防护，模型返回裸数组会 AttributeError 崩掉派发循环，
        # 随拆分按 evaluate_brief 的既有模式补上）。
        ops_list: list = []
        candidate = extract_json_object(raw_response)
        if candidate is not None:
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict) and isinstance(
                payload.get("ops", []), list
            ):
                ops_list = payload.get("ops")

        return apply_edit_ops(plan, ops_list, max_edits=budget)
