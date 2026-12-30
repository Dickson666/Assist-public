"""编排调度器 TaskOrchestrator（M3 T5，AGENTS.md §3 / §8 / §10 / §11 / §13）。

职责边界（§3.1 计划层执行期）：**编排流程壳**——规划 → 准入 / 先调研再规划 →
拓扑序串行派发 → 汇总与安全点落盘。2026-10 按职责把数据与子流程拆到各模块
（本模块随之从 ~1800 行收缩为流程壳，行为不变）：

- ``agent/task_records.py``：结果数据层（``EvalVerdict`` / ``TaskResultRecord`` /
  ``OrchestrationResult`` 与序列化、人读文案）；
- ``agent/task_executor.py``：派发循环（``TaskDispatcher``，含计划编辑游标逻辑）
  与单任务执行壳（``TaskExecutor``，含简报把控接线与有界返工重派）；
- ``agent/task_govern.py``：简报把控（§8 语义把关，仅凭简报、连续非法默认接受）；
- ``agent/task_research.py``：先调研再规划的探针（探索式编排）；
- ``agent/task_handoff.py``：交接物 / 简报的生成、读取与 §7 下游注入组装；
- ``agent/task_plan.py`` / ``agent/task_planner.py``：计划数据层（含编辑原语与
  ops 应用器）与宏观规划器。

本模块保有的流程事实：

- **规划**：组合 ``TaskPlanner``（干净会话生成宏观 DAG，含准入判断 §3.4）；
  ``PlannerError`` / ``errors`` 非空 → ``mode="failed"``（errors 透传）；
  ``rejection_reason`` 非空 → ``mode="rejected"``（v1 拒绝 / 降级的对外呈现由
  入口层处理，这里只透传原因）；空契约拦截；防御性重校验后按 topo_order 派发；
- **先调研再规划**：开关打开且拒绝附带 ``research_goal`` → 委托
  ``ResearchThenReplanner``；任何一步失败回落为**原拒绝结果**（细节与刻意的
  边界见该模块 docstring）；
- **派发**：``TaskDispatcher``（§3.3 拓扑序串行；上游失败 → 下游 skipped；
  ``plan_editing_enabled`` 打开时任务被接受后允许编辑剩余计划——自动冻结已
  接受阶段、单次编排最多 3 条有效 op）；``_dispatch`` 以 ``_persist`` 回调
  注入安全点落盘（读实例属性，测试 spy 的拦截语义不变）；
- **进度落盘与恢复（§11）**：给了 ``state_path`` 时按**安全点**落盘（计划
  定案后一次 + 每个任务产出一条记录后一次）；``run(goal, resume=True)`` 不
  重新规划，已接受任务直接复用；落盘失败降级为一条 warning 不打断编排；
  多编排按 id 分片寻址（产物按 ``artifacts/<编排 id>/`` 命名空间落盘），终态
  按 ``max_orchestrations`` 淘汰最旧（保护本次 id）；
- **进度观测（``progress_sink``）**：粗粒度编排阶段由本模块直接
  ``emit_progress``；细粒度工具循环经 ``ProgressBackfill`` 作为 ``event_sink``
  注入每个任务会话；未注入 sink 时两层整体空转（观测缺失是合法状态）。

不做的范围：不做回边 / 图状控制流（§15）、不强制成本预算（``max_cost_usd``
注记由 TaskSession 报告携带，成本强制留集成层）。计划改写
（``plan_editing_enabled``）与先调研再规划（``research_then_replan_enabled``）
都是**开关默认关**的显式 opt-in，关闭时行为与未引入时完全一致。

硬边界：仅标准库 + ``agent.task_*`` / ``agent.workspace_watch`` + ``harness``
（流程壳要组装会话与权限门禁适配器）；``llm`` 只需 ``.chat(messages) -> str``；
无机器绝对路径入库。
"""

from __future__ import annotations

from pathlib import Path

from agent.progress import ProgressSink, emit_progress
from agent.task_executor import TaskDispatcher
from agent.task_handoff import artifacts_base
from agent.task_plan import TaskContract, TaskPlan, validate_plan
from agent.task_planner import PlannerError, TaskPlanner
from agent.task_records import (  # noqa: F401 —— EvalVerdict 等为兼容重导出
    ACCEPTED_STATUSES,
    EvalVerdict,
    OrchestrationResult,
    TaskResultRecord,
    build_user_message,
)
from agent.task_research import ResearchThenReplanner
from agent.task_session import TaskSession
from agent.task_state import (
    MODE_RUNNING,
    OrchestrationState,
    OrchestrationStateStore,
    new_orchestration_id,
)
from agent.workspace_watch import to_workspace_relative
from harness.adapters import PolicyPermissionGate
from harness.events import ProgressBackfill

# 兼容重导出：既有调用方（chat.py / task_service / task_tools / 测试）一直从
# 本模块 import 这些名字，拆分后它们定义在 task_records——路径不变、行为不变。
__all__ = ["EvalVerdict", "TaskResultRecord", "OrchestrationResult", "TaskOrchestrator"]


class TaskOrchestrator:
    """编排流程壳：规划 / 恢复入口 + 安全点落盘 + 汇总（§3.3 / §8 / §10 / §11）。"""

    def __init__(
        self,
        *,
        llm,
        tool_registry=None,
        session_factory=None,
        permission_gate=None,
        permission_policy=None,
        planner_env_facts=None,
        workspace_root: str | Path = ".",
        artifacts_dir: str = "artifacts",
        planner_max_repair_rounds: int = 1,
        max_repair_rounds: int = 2,
        resume_max_context_chars: int = 30000,
        command_timeout_seconds: float = 120.0,
        max_tool_result_chars: int = 4000,
        state_path: str | Path | None = None,
        progress_sink: ProgressSink | None = None,
        orchestration_id: str = "",
        max_orchestrations: int = 20,
        workspace_watch: bool = True,
        plan_editing_enabled: bool = False,
        research_then_replan_enabled: bool = False,
    ) -> None:
        """``llm`` 只需 ``.chat(messages: list[dict]) -> str``（规划与把控共用）。

        ``session_factory``：``Callable[[TaskContract], TaskSession]``，测试注入
        假会话；``None`` 时用真实 ``TaskSession``（此时 ``tool_registry`` 必填，
        缺则 ``ValueError``）。``planner_max_repair_rounds`` / ``max_repair_rounds``
        分别是 Planner 修复轮与任务内修复轮（透传 TaskSession）上限；
        ``resume_max_context_chars`` 为续跑修复 / 接力重派的分流阈值（§8）；
        ``command_timeout_seconds`` 为命令类工具超时（默认会话工厂透传
        TaskSession → 验收器）。

        ``state_path``（§11 恢复）：编排进度的落盘路径，缺省 **None = 不落盘**
        （库 / 测试口径；生产入口由 ``chat.py`` 从 ``task.state_path`` 传入）。
        给了路径后按安全点写进度，``run(goal, resume=True)`` 可从中断点续跑。

        ``progress_sink``（进度观测）：缺省 **None = 不发任何进度**（观测缺失是合法
        状态）。给了 sink 后编排阶段事件由本模块直接发出，工具循环事件经
        ``ProgressBackfill`` 作为 ``event_sink`` 注入每个任务会话。

        ``permission_gate`` / ``permission_policy``（P0 接线修复）：任务执行
        agent 的工具授权门禁。``permission_gate`` 优先（已是 Port 对象）；
        只给 ``permission_policy`` 时在构造期包装成 ``PolicyPermissionGate``
        （与 ``HarnessRunner`` 同构，包一次、全体会话共用）。**两者都不给时
        门禁退回 ``TaskSession`` 的保守缺省（只放行 read_only）**——生产
        入口必须显式传入策略，否则执行 agent 写不了文件、跑不了命令。

        ``planner_env_facts``（P1）：透传给 ``TaskPlanner`` 的本机环境事实行
        （见 ``agent.task_planner.describe_planning_environment``），让规划器
        产出的验收命令符合本机解释器与测试运行器；缺省不注入。

        ``workspace_watch``（C 类并发的反馈层，见 ``agent.workspace_watch``）：
        为 True 时，每个任务的执行窗口前后各取一次 git 快照，把窗口内出现、且**不属于该
        任务声明产物**的改动记进 `TaskResultRecord.unattributed_changes` 并告警——
        这是"另一个写者（主会话 / 另一进程）同时改同一工作区"这类静默失效的唯一信号。
        它**只提示不阻断**（git 无法归因是谁改的），非 git 工作区自动退化为不检测。

        ``plan_editing_enabled``：为 True 时，在任务被把控接受（accepted 或 rework_accepted）
        时允许模型对剩余计划进行增删改（依据任务简报生成的编辑操作），并据此继续调度。
        默认 False，保持与未启用时的行为一致。

        ``research_then_replan_enabled``（先调研再规划）：为 True 时，准入拒绝但
        Planner 附带 ``research_goal`` 的目标不再直接拒绝——先派一个有界调研探针
        （``__research__`` 契约，verify 留空），读回调研结论后带着结论重新规划一次；
        任何一步失败回落为**原拒绝结果**。默认 False：拒绝行为与未引入时完全一致。
        """
        self._llm = llm
        self._tool_registry = tool_registry
        self._session_factory = session_factory
        if permission_gate is None and permission_policy is not None:
            # 与 harness.runner.HarnessRunner 同一构造口径：注册表与策略都
            # 在这里齐备，故包装只做一次、供全部任务会话复用。
            permission_gate = PolicyPermissionGate(
                permission_policy,
                tool_registry,
                user_message="",
            )
        self._permission_gate = permission_gate
        self._planner_env_facts = (
            list(planner_env_facts) if planner_env_facts else None
        )
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        self._planner_max_repair_rounds = max(0, int(planner_max_repair_rounds))
        self._max_repair_rounds = max(0, int(max_repair_rounds))
        self._resume_max_context_chars = resume_max_context_chars
        self._command_timeout_seconds = float(command_timeout_seconds)
        self._max_tool_result_chars = max(0, int(max_tool_result_chars))
        # 进度落盘（§11）：空路径 / None 都视为不落盘，保持库与测试口径无副作用。
        self._state_store = OrchestrationStateStore(state_path) if state_path else None
        # 多编排寻址（2026-10）：`orchestration_id` 注入时固定（恢复指定编排 / 测试），
        # 否则在新起编排时现生成一个；`_active_id` 是**本次真正在跑**的那个 id ——
        # 它同时充当产物目录的命名空间（artifacts/<orch_id>/…，见 _make_session），
        # 这样两次编排里同名的阶段不会互相覆盖交接物。
        self._orchestration_id = str(orchestration_id or "")
        self._active_id = ""
        # 工作区外部改动检测（C 类）：默认开，非 git 工作区在取快照时自动退化为不检测。
        self._workspace_watch = bool(workspace_watch)
        self._allow_plan_editing = bool(plan_editing_enabled)
        self._research_then_replan_enabled = bool(research_then_replan_enabled)
        # 保留上限（0 = 不限）：编排结束时按创建时间淘汰最旧的历史编排。
        self._max_orchestrations = max(0, int(max_orchestrations))
        # 进度观测：sink 缺省为 None → event_sink 也为 None（整体空转）。
        # 这里刻意**只用 ProgressBackfill**、不用 HarnessEventRouter：任务路径不写
        # AgentTrace，带上 TraceBackfill 只会白攒一份没人读的明细；而且 router 的
        # TraceBackfill 是实例态的，跨任务共享会把多个任务的明细混在一起。
        # ProgressBackfill 自身无状态，一个实例供全部任务会话复用是安全的。
        self._progress_sink = progress_sink
        self._event_sink = (
            ProgressBackfill(progress_sink) if progress_sink is not None else None
        )
        if session_factory is None and tool_registry is None:
            raise ValueError(
                "session_factory 未提供时必须提供 tool_registry"
                "（真实 TaskSession 需要工具注册表）。"
            )

    # ---- 对外入口 ---------------------------------------------------------

    def run(self, user_goal: str, *, resume: bool = False) -> OrchestrationResult:
        """编排入口：``resume=False`` 新起一次，``resume=True`` 从落盘安全点续跑。

        - 新起（默认）：规划 → 拓扑序串行派发 → 简报把控 → 汇总；结构性失败
          （规划失败 / 准入拒绝 / 空契约 / 计划非法）不外抛，按 ``mode`` 呈现；
        - 恢复：**不重新规划**，读 ``state_path`` 落盘的进度继续跑——此前已被把控
          接受的任务直接复用（不建会话、产物不重做），其余任务照常派发（§11）。
          ``user_goal`` 非空时必须与落盘进度里的目标一致，否则拒绝恢复（防串目标）。

        ``resume=True`` 且未配置 ``state_path`` / 无可用进度时返回
        ``mode="failed"`` 并说明原因，不静默改成"新起一次"。
        """
        if resume:
            return self._resume(user_goal)
        return self._start(user_goal)

    def _start(self, user_goal: str) -> OrchestrationResult:
        """新起一次编排：规划 →（可先调研再规划）→ 派发 → 汇总（含安全点落盘）。"""
        warnings: list[str] = []
        # 编排 id 提前定下来：它是产物目录的命名空间（artifacts/<orch_id>/…），
        # 先调研再规划的探针落交接物时就要用；被拒 / 规划失败不落盘，提前赋值
        # 无副作用（注入的 id 优先）。
        self._active_id = self._orchestration_id or new_orchestration_id()
        # 1) 规划（§3.4 准入 + §5 契约生成）。
        # 进度：规划是一次独立 LLM 调用（不是工具循环），没有事件流，只能在这里发。
        emit_progress(
            self._progress_sink, "task", "正在规划：把目标拆解为宏观阶段计划。"
        )
        try:
            planner_result = TaskPlanner(
                self._llm,
                max_repair_rounds=self._planner_max_repair_rounds,
                env_facts=self._planner_env_facts,
            ).plan(user_goal)
        except PlannerError as error:
            text = f"规划失败：{error}"
            return OrchestrationResult(
                mode="failed",
                goal=user_goal,
                plan=None,
                errors=[text],
                user_message=text,
            )
        except Exception as error:  # noqa: BLE001 —— 规划阶段异常不上抛（与第 6 条同口径）
            text = f"规划阶段异常（{type(error).__name__}: {error}）"
            return OrchestrationResult(
                mode="failed",
                goal=user_goal,
                plan=None,
                errors=[text],
                user_message=text,
            )

        replanned_after_research = False
        if not planner_result.ok:
            if planner_result.rejection_reason:
                # 先调研再规划（探索式编排）：准入拒绝但 Planner 给出了调研目标且
                # 开关打开 → 先派有界调研探针、读回结论后重新规划一次；任何一步
                # 失败都回落为**原拒绝结果**（v1 拒绝契约不变：拒绝就是拒绝，
                # 不降级成 failed，也不做"调研↔重规划"循环）。
                if (
                    self._research_then_replan_enabled
                    and planner_result.research_goal
                ):
                    replanned = ResearchThenReplanner(
                        llm=self._llm,
                        make_session=self._make_session,
                        workspace_root=self._workspace_root,
                        artifacts_dir=self._artifacts_dir,
                        namespace=self._active_id,
                        progress_sink=self._progress_sink,
                        planner_max_repair_rounds=self._planner_max_repair_rounds,
                        planner_env_facts=self._planner_env_facts,
                    ).run(
                        user_goal=user_goal,
                        research_goal=planner_result.research_goal,
                        warnings=warnings,
                    )
                    if replanned is not None and replanned.ok:
                        planner_result = replanned
                        replanned_after_research = True
                if not planner_result.ok:
                    # 准入拒绝（§3.4）：未尝试调研（开关关 / 未给调研目标），或调研 /
                    # 重规划失败 → 维持原拒绝结论；调研阶段的告警一并带回。
                    # 对外呈现由入口层处理，这里只透传原因。
                    return OrchestrationResult(
                        mode="rejected",
                        goal=user_goal,
                        plan=None,
                        rejection_reason=planner_result.rejection_reason,
                        warnings=list(warnings),
                        user_message=f"目标未被准入编排：{planner_result.rejection_reason}",
                    )
                # 调研成功：planner_result 已换成重规划结果，跳出本块继续正常流程。
            else:
                # 解析 / 校验失败（rejection_reason 为空）：与准入拒绝分开呈现。
                errors = list(planner_result.errors)
                text = "规划失败：" + ("；".join(errors) if errors else "未知原因")
                return OrchestrationResult(
                    mode="failed",
                    goal=user_goal,
                    plan=None,
                    errors=errors,
                    user_message=text,
                )

        plan = planner_result.plan
        if not plan.contracts:
            # 空契约拦截（T4 风险项在此堵死）。
            return OrchestrationResult(
                mode="failed",
                goal=user_goal,
                plan=plan,
                errors=["计划包含 0 个任务契约"],
                user_message="规划产出的计划包含 0 个任务契约，无法派发。",
            )

        # 防御性重校验：派发完全依赖 topo_order，这里失败即拒绝派发。
        validation = validate_plan(plan)
        if not validation.ok:
            return OrchestrationResult(
                mode="failed",
                goal=user_goal,
                plan=plan,
                errors=list(validation.errors),
                user_message="计划校验失败：" + "；".join(validation.errors),
            )

        # 2) 拓扑序串行派发（§3.3 v1 不并行；上游失败 → 下游 skipped）。
        contracts_by_id = {contract.id: contract for contract in plan.contracts}
        planning_label = "重新规划完成" if replanned_after_research else "规划完成"
        emit_progress(
            self._progress_sink,
            "task",
            f"{planning_label}：{len(plan.contracts)} 个阶段"
            f"（{' → '.join(validation.topo_order)}）。",
            {"contract_count": len(plan.contracts)},
        )
        # 安全点 0（§11）：计划已定案、还没有任何任务完成。此刻中断也能恢复。
        self._persist(
            goal=user_goal,
            plan=plan,
            records=[],
            warnings=warnings,
            mode=MODE_RUNNING,
        )
        task_results, plan = self._dispatch(
            goal=user_goal,
            plan=plan,
            topo_order=list(validation.topo_order),
            contracts_by_id=contracts_by_id,
            seeded_records={},
            warnings=warnings,
        )
        return self._finalize(
            goal=user_goal,
            plan=plan,
            task_results=task_results,
            warnings=warnings,
        )

    def _resume(self, user_goal: str) -> OrchestrationResult:
        """从落盘安全点续跑（§11 恢复）：复用已接受的任务，只派发未完成的部分。

        判定规则（**逐任务记录**，不看整体 mode）：

        - 记录为 ``accepted`` / ``rework_accepted`` 的任务 = 安全点，直接复用其报告
          与交接物（下游注入仍按 ``<task>.handoff.json`` 读回）；
        - 其余任务（无记录 / 上次 ``failed`` / 上次 ``skipped``）重新派发——``skipped``
          是"上游当时没过"的派生结果，上游这次若被接受，它就具备了执行条件；
        - 全部任务都已在安全点内 → 不创建任何会话，直接返回 completed（幂等恢复）。

        复用不计新的重派额度：被复用任务的报告原样带回，其 ``redispatch_count`` 是
        上次运行的账目。

        **寻址（2026-10 多编排）**：给了 ``orchestration_id`` 就恢复那一次；否则取
        **最近一次可续跑的**——"最近一次"若已全部被接受，敲 --resume 只会得到一句
        幂等完成，那不是用户想要的。
        """
        store = self._state_store
        if store is None:
            text = (
                "编排进度落盘未启用（未配置 task.state_path），没有可恢复的进度；"
                "请直接重新提交目标。"
            )
            return self._simple_failure(goal=user_goal, text=text)

        index = store.load_index()
        target = self._orchestration_id or store.latest_id(resumable_only=True)
        if not target:
            # 两种"没得恢复"要分开说：索引里一条都没有（没跑过 / 文件不在），
            # 与"有若干条但都已全部被接受"——后者说成"没有进度"是误导。
            if index.entries:
                text = (
                    f"没有可续跑的编排进度：{store.path.as_posix()} 里共有 "
                    f"{len(index.entries)} 条编排，它们都已全部被接受；"
                    "用 task action=status 可列出全部编排，"
                    "并按 orchestration_id 指定要恢复的那一次。"
                )
            else:
                text = (
                    f"没有可恢复的编排进度（{store.path.as_posix()} "
                    "不存在、不可读或格式不符）；请直接重新提交目标。"
                )
            return self._simple_failure(goal=user_goal, text=text)

        state = store.load(target)
        if state is None:
            text = (
                f"找不到编排 {target!r} 的进度分片"
                f"（{store.shard_path(target).as_posix()} 不存在、不可读或格式不符）；"
                "用 task action=status 查看现有编排。"
            )
            return self._simple_failure(goal=user_goal, text=text)
        # 本次真正在跑的 id：产物目录命名空间也用它，必须与分片一致。
        self._active_id = target
        goal = state.goal
        if user_goal and user_goal != goal:
            text = (
                "落盘进度属于另一个目标，已拒绝恢复："
                f"落盘目标={goal!r}，本次目标={user_goal!r}；"
                "若要开始新目标，请不带 --resume 重新提交。"
            )
            return self._simple_failure(goal=user_goal, text=text)

        plan = state.plan
        if plan is None or not plan.contracts:
            text = "落盘进度里没有可用的计划（plan 为空），无法恢复；请重新提交目标。"
            return self._simple_failure(goal=goal, text=text)
        validation = validate_plan(plan)
        if not validation.ok:
            text = "落盘的计划未通过校验，无法恢复：" + "；".join(validation.errors)
            return self._simple_failure(goal=goal, text=text)

        warnings = list(state.warnings)
        contracts_by_id = {contract.id: contract for contract in plan.contracts}
        seeded: dict[str, TaskResultRecord] = {}
        previous_status: dict[str, str] = {}
        for payload in state.task_results:
            try:
                record = TaskResultRecord.from_dict(payload)
            except Exception:  # noqa: BLE001 —— 坏记录按"未完成"处理，绝不因此崩恢复
                warnings.append(
                    "落盘进度中有一条任务记录不可读"
                    f"（task_id={payload.get('task_id')!r}），已按未完成处理。"
                )
                continue
            if record.task_id not in contracts_by_id:
                warnings.append(
                    f"落盘进度中的任务 {record.task_id!r} 不在计划内，已忽略。"
                )
                continue
            previous_status[record.task_id] = record.status
            if record.status in ACCEPTED_STATUSES:
                seeded[record.task_id] = record

        pending = [tid for tid in validation.topo_order if tid not in seeded]
        if not pending:
            warnings.append(
                "落盘进度显示全部任务都已被把控接受，无需恢复（未创建任何会话）。"
            )
            emit_progress(
                self._progress_sink,
                "task",
                "无需恢复：落盘进度显示全部任务都已被把控接受。",
            )
            result = self._finalize(
                goal=goal,
                plan=plan,
                task_results=[seeded[tid] for tid in validation.topo_order],
                warnings=warnings,
            )
            return result

        warnings.append(
            f"恢复编排（目标 {goal!r}）：复用 {len(seeded)} 个已完成任务"
            f"（安全点{'：' + '、'.join(sorted(seeded)) if seeded else '（无）'}），"
            f"继续派发 {len(pending)} 个未完成任务（{'、'.join(pending)}）。"
        )
        emit_progress(
            self._progress_sink,
            "task",
            f"恢复编排：复用 {len(seeded)} 个已完成任务，"
            f"继续派发 {len(pending)} 个未完成任务（{'、'.join(pending)}）。",
            {"reused": sorted(seeded), "pending": list(pending)},
        )
        retried = [tid for tid in pending if tid in previous_status]
        if retried:
            detail = "、".join(f"{tid}（上次 {previous_status[tid]}）" for tid in retried)
            warnings.append(f"以下任务上次未通过，本次重新派发：{detail}。")

        task_results, plan = self._dispatch(
            goal=goal,
            plan=plan,
            topo_order=list(validation.topo_order),
            contracts_by_id=contracts_by_id,
            seeded_records=seeded,
            warnings=warnings,
        )
        return self._finalize(
            goal=goal,
            plan=plan,
            task_results=task_results,
            warnings=warnings,
        )

    def _simple_failure(self, *, goal: str, text: str) -> OrchestrationResult:
        """单条原因的结构性失败结果（恢复路径专用：不落盘，不动既有进度）。"""
        return OrchestrationResult(
            mode="failed",
            goal=goal,
            plan=None,
            errors=[text],
            user_message=text,
        )

    def _dispatch(
        self,
        *,
        goal: str,
        plan: TaskPlan,
        topo_order: list[str],
        contracts_by_id: dict[str, TaskContract],
        seeded_records: dict[str, TaskResultRecord],
        warnings: list[str],
    ) -> tuple[list[TaskResultRecord], TaskPlan]:
        """按拓扑序串行派发（循环本体在 ``agent/task_executor.py::TaskDispatcher``）。

        返回值契约与安全点落盘语义见 ``TaskDispatcher.dispatch``；``_persist``
        以**回调**注入（读实例属性——测试用 spy patch ``orchestrator._persist``
        的拦截语义不变）。
        """
        return TaskDispatcher(
            llm=self._llm,
            make_session=self._make_session,
            workspace_root=self._workspace_root,
            artifacts_dir=self._artifacts_dir,
            namespace=self._active_id,
            watch_enabled=self._workspace_watch,
            ignore_prefixes=self._ignored_change_prefixes(),
            progress_sink=self._progress_sink,
            resume_max_context_chars=self._resume_max_context_chars,
            allow_plan_editing=self._allow_plan_editing,
            persist=self._persist,
        ).dispatch(
            goal=goal,
            plan=plan,
            topo_order=topo_order,
            contracts_by_id=contracts_by_id,
            seeded_records=seeded_records,
            warnings=warnings,
        )

    def _finalize(
        self,
        *,
        goal: str,
        plan: TaskPlan,
        task_results: list[TaskResultRecord],
        warnings: list[str],
    ) -> OrchestrationResult:
        """汇总编排结局 + 落盘终态（``_start`` / ``_resume`` 共用）。"""
        all_accepted = all(
            record.status in ACCEPTED_STATUSES for record in task_results
        )
        mode = "completed" if all_accepted else "failed"
        result = OrchestrationResult(
            mode=mode,
            goal=goal,
            plan=plan,
            rejection_reason="",
            errors=[],
            task_results=list(task_results),
            warnings=warnings,
            user_message=build_user_message(
                mode,
                task_results,
                rejection_reason="",
                errors=[],
            ),
            orchestration_id=self._active_id,
        )
        self._persist(
            goal=goal,
            plan=plan,
            records=task_results,
            warnings=warnings,
            mode=mode,
            user_message=result.user_message,
        )
        # 终态是唯一合适的淘汰时机：此刻这次编排已写完最后一条记录，按上限收掉最旧的
        # 历史（保护本次的 id —— 它是刚写完的那个分片）。
        self._prune_old(warnings)
        return result

    def _prune_old(self, warnings: list[str]) -> None:
        """按 ``max_orchestrations`` 淘汰最旧编排（失败只降级为告警，不打断编排）。"""
        store = self._state_store
        if store is None or self._max_orchestrations <= 0:
            return
        try:
            removed = store.prune(
                self._max_orchestrations,
                protect=[self._active_id] if self._active_id else [],
            )
        except OSError as error:
            note = (
                f"编排历史淘汰失败（保留上限 {self._max_orchestrations}）："
                f"{type(error).__name__}: {error}——本次运行继续。"
            )
            if note not in warnings:
                warnings.append(note)
            return
        if removed:
            emit_progress(
                self._progress_sink,
                "task",
                f"已按上限 {self._max_orchestrations} 淘汰 {len(removed)} 条历史编排"
                f"（{'、'.join(removed)}）。",
                {"removed": list(removed), "max_orchestrations": self._max_orchestrations},
            )

    # ---- 进度落盘（§11 恢复） ----------------------------------------------

    def _persist(
        self,
        *,
        goal: str,
        plan: TaskPlan,
        records: list[TaskResultRecord],
        warnings: list[str],
        mode: str,
        user_message: str = "",
    ) -> None:
        """把当前进度写进 ``state_path``（安全点）；未配置落盘时是空操作。

        写失败**不打断编排**：降级为一条 warning（同一条只记一次）。磁盘满 / 只读
        目录不该让已经跑起来的任务白跑——代价只是这次中断后无法恢复。
        """
        if self._state_store is None:
            return
        state = OrchestrationState(
            goal=goal,
            plan=plan,
            mode=mode,
            task_results=[record.to_dict() for record in records],
            warnings=list(warnings),
            user_message=user_message,
            orchestration_id=self._active_id,
        )
        try:
            self._state_store.save(state)
        except OSError as error:
            note = (
                f"编排进度落盘失败（{self._state_store.path.as_posix()}）："
                f"{type(error).__name__}: {error}——本次运行继续，但中断后无法恢复。"
            )
            if note not in warnings:
                warnings.append(note)

    # ---- 会话构造与工作区检测前缀 -------------------------------------------

    def _make_session(self, contract: TaskContract):
        """构造任务会话：优先注入的 session_factory，否则真实 TaskSession。

        ``permission_gate`` 原样透传（P0）：None 时由 TaskSession 退回保守
        缺省门禁（只放行 read_only）——出问题的是"没接线"，不是缺省值本身。

        ``event_sink`` 原样透传（进度观测）：编排器构造期建好的那个
        ``ProgressBackfill``（未注入 sink 时为 None，与 TaskSession 的缺省一致）。
        注入的 session_factory 是测试替身，不经过这里，自然也不接进度。
        """
        if self._session_factory is not None:
            return self._session_factory(contract)
        return TaskSession(
            contract,
            llm=self._llm,
            tool_registry=self._tool_registry,
            permission_gate=self._permission_gate,
            workspace_root=self._workspace_root,
            artifacts_dir=self._artifacts_dir,
            # 产物命名空间 = 本次编排 id：两次编排里同名阶段（如都叫 backend）各写
            # 各自的 artifacts/<orch_id>/<task_id>.handoff.json，不再互相覆盖。
            artifacts_namespace=self._active_id,
            max_repair_rounds=self._max_repair_rounds,
            command_timeout_seconds=self._command_timeout_seconds,
            max_tool_result_chars=self._max_tool_result_chars,
            event_sink=self._event_sink,
        )

    def _ignored_change_prefixes(self) -> list[str]:
        """不算"外部改动"的路径前缀：全是**本次编排自己**的账目与产物。

        漏掉任何一条都会造成系统性误报（每次任务都告警 → 告警被无视）：
        产物命名空间（交接物 / 简报）、进度索引与分片目录、它们的锁文件、
        以及工作区租约文件。
        """
        prefixes: list[str] = []
        if self._active_id:
            prefixes.append(
                str(artifacts_base(self._workspace_root, self._artifacts_dir, self._active_id))
            )
        if self._state_store is not None:
            index = self._state_store.path
            prefixes.append(str(index))
            prefixes.append(str(index.with_name(f"{index.name}.lock")))
            prefixes.append(str(self._state_store.shard_dir))
        # 工作区租约（TaskOrchestrationService 放在 <workspace>/data/ 下）。
        prefixes.append(str(self._workspace_root / "data" / "task_workspace.lock"))
        resolved = [
            to_workspace_relative(item, self._workspace_root) for item in prefixes
        ]
        return [item for item in resolved if item]
