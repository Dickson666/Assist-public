"""`task` 工具（统一入口 + 后台运行 + 递归深度护栏）与编排服务层测试。

覆盖五组关注点：

1. **递归深度护栏**（`agent/task_depth.py` + 工具第一行拦截）：作用域语义（含异常
   复位）、深度 ≥ 上限时四个 action 一律拒绝且文案可行动、`max_depth=0` 全层关闭，
   以及**接线**——`TaskSession.run/resume` 确实处在深度 ≥1 的作用域内（用探针子类
   记录，不起真实循环）；
2. **统一入口契约**：单工具 `task`、action 枚举、权限声明、参数缺失时的可行动失败；
3. **返回契约**：content 是紧凑视图（不含 report 正文、构造期封顶）、`data` 是结构化
   投影、编排 failed / rejected 仍返回 `ok`（依据 `content or error` 回灌语义）；
4. **status / detail**：落盘进度读回、后台现场合并、五个 section 的分段取（`brief` /
   `handoff` / `verify` / `final` / **`scope`**＝写作用域参考）、
   未知 task_id 与坏引用的可行动失败；
5. **后台运行**：不阻塞主会话、结束时提示、运行中可查、单编排不变量（并发拒绝）、
   异常收敛进 job.error；以及 foreground 确实**阻塞**到结束。
6. **跨进程 / 多实例槽位**（`OrchestrationSlotLockTest`）：槽位与"本次编排"两把文件锁的
   路径派生、另一实例占着时的拒绝文案、以及**异常 / 结束一定放锁**；
7. **工作区租约**（`WorkspaceLeaseTest`）：账本不同、工作区相同时的串行（B 类判据）、
   租约路径对同一棵树的多种写法收敛、开关关闭时退回只按 `state_path` 串行、
   以及**冲突文案的准确性**（逐条对应一个可能被模型做错的决策）。

全部用注入的假编排器 / 假会话，不触真实 LLM、不写仓库内文件（临时文件在
`data/_ttask_tools_scratch/`，tearDown 整体清理）。
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import unittest
from pathlib import Path

from agent.task_depth import current_task_depth, task_depth_scope
from agent.task_handoff import CompletionBrief
from agent.task_orchestrator import OrchestrationResult, TaskResultRecord
from agent.task_plan import TaskContract, TaskPlan, VerifySpec
from agent.task_service import TaskBusyError, TaskOrchestrationService
from agent.task_session import TaskRunReport, TaskSession
from agent.task_state import (
    MODE_RUNNING,
    OrchestrationState,
    OrchestrationStateStore,
    ProcessFileLock,
)
from agent.task_verify import VerifyReport
from agent_tools.base import ToolPermission
from agent_tools.registry import ToolRegistry
from agent_tools.task_tools import (
    _CONTENT_MAX_CHARS,
    TaskTool,
    register_task_tools,
)
from config import TaskConfig
from tests.helpers import SequenceLLM

SCRATCH = Path("data") / "_ttask_tools_scratch"


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------


class RecordingSink:
    """记录进度事件（后台运行的"结束时提示"就落在这里）。"""

    def __init__(self) -> None:
        self.events: list = []

    def emit(self, event) -> None:
        self.events.append(event)

    def messages(self) -> list[str]:
        return [event.message for event in self.events]


class FakeOrchestrator:
    """脚本化假编排器：记录调用参数，返回预置结局。"""

    def __init__(self, result: OrchestrationResult) -> None:
        self.result = result
        self.goals: list[str] = []
        self.resume_flags: list[bool] = []

    def run(self, goal: str, *, resume: bool = False) -> OrchestrationResult:
        self.goals.append(goal)
        self.resume_flags.append(resume)
        return self.result


class BlockingOrchestrator:
    """阻塞式假编排器：`release` 置位前一直停在 run 里（验证阻塞/非阻塞语义）。"""

    def __init__(self, result: OrchestrationResult) -> None:
        self.result = result
        self.entered = threading.Event()
        self.release = threading.Event()
        self.done = threading.Event()
        self.goals: list[str] = []

    def run(self, goal: str, *, resume: bool = False) -> OrchestrationResult:
        self.goals.append(goal)
        self.entered.set()
        try:
            if not self.release.wait(5.0):
                raise AssertionError("测试未释放阻塞式编排器（会掩盖真实失败）")
            return self.result
        finally:
            self.done.set()


class ExplodingOrchestrator:
    """run 直接抛异常的假编排器（验证后台异常收敛进 job.error）。"""

    def run(self, goal: str, *, resume: bool = False) -> OrchestrationResult:
        raise RuntimeError("编排器炸了")


def make_result(
    *,
    mode: str = "completed",
    goal: str = "交付示例服务",
    records: list[TaskResultRecord] | None = None,
    warnings: list[str] | None = None,
    errors: list[str] | None = None,
    rejection_reason: str = "",
    user_message: str = "编排完成：2 个阶段全部通过。",
    plan: TaskPlan | None = None,
) -> OrchestrationResult:
    """构造 OrchestrationResult（默认两阶段全通过的 completed 结局）。"""
    return OrchestrationResult(
        mode=mode,
        goal=goal,
        plan=plan,
        rejection_reason=rejection_reason,
        errors=list(errors or []),
        task_results=list(records if records is not None else []),
        warnings=list(warnings or []),
        user_message=user_message,
    )


def make_record(
    task_id: str = "a",
    *,
    status: str = "accepted",
    note: str = "简报把控通过。",
    redispatch_count: int = 0,
    final_response: str = "我完成了数据层。",
    failures: list[str] | None = None,
    handoff_path: str = "",
    brief_path: str = "",
    brief: CompletionBrief | None = None,
    verify_times: int = 1,
) -> TaskResultRecord:
    """构造任务结果记录（内含 TaskRunReport 与可选 CompletionBrief）。"""
    failure_list = list(failures or [])
    reports = [
        TaskRunReport(
            contract_id=task_id,
            success=True,
            verified=not failure_list,
            stop_reason="final_response",
            repair_rounds_used=0,
            verify_reports=[
                VerifyReport(ok=not failure_list, failures=list(failure_list), duration_ms=12)
                for _ in range(max(1, verify_times))
            ],
            final_response=final_response,
            handoff_path=handoff_path,
            brief_path=brief_path,
            message="任务完成：验收通过，交接物与完成简报已落盘。",
            context_chars=1234,
        )
    ]
    return TaskResultRecord(
        task_id=task_id,
        status=status,
        redispatch_count=redispatch_count,
        reports=reports,
        briefs=[brief] if brief is not None else [],
        note=note,
    )


def make_brief(task_id: str = "a", summary: str = "实现数据层并通过自测。") -> CompletionBrief:
    """构造完成简报（字段固定且短）。"""
    return CompletionBrief(
        task_id=task_id,
        summary=summary,
        produced=["app/db.py"],
        conclusions="自测通过。",
        risks="无。",
        deviations="无。",
    )


def make_plan() -> TaskPlan:
    """两阶段计划（a → b）。"""
    return TaskPlan(
        goal="交付示例服务",
        contracts=[
            TaskContract(id="a", title="实现数据层", verify=VerifySpec(commands=["ls"])),
            TaskContract(id="b", title="实现接口层", depends_on=["a"]),
        ],
    )


def wait_until(predicate, timeout: float = 5.0) -> bool:
    """有界轮询等待（避免固定 sleep 拖慢套件，也避免无限等）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class TaskToolTestCase(unittest.TestCase):
    """公共脚手架：临时工作区 + 可注入的编排器。"""

    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.workdir = SCRATCH / self._testMethodName
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.workdir / "task_state.json"
        self.sink = RecordingSink()

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def make_service(
        self,
        *,
        orchestrator=None,
        max_depth: int = 1,
        state_path: str | None = None,
        workspace_root: str | None = None,
        workspace_lock: bool = True,
    ) -> TaskOrchestrationService:
        """构造服务；`orchestrator` 为假编排器（None 时给一个完成结局的替身）。"""
        fake = orchestrator if orchestrator is not None else FakeOrchestrator(make_result())
        config = TaskConfig(
            state_path=str(self.state_path) if state_path is None else state_path,
            artifacts_dir="artifacts",
            max_depth=max_depth,
            workspace_lock=workspace_lock,
        )
        return TaskOrchestrationService(
            llm=object(),
            task_config=config,
            workspace_root=str(self.workdir) if workspace_root is None else workspace_root,
            progress_sink=self.sink,
            orchestrator_factory=lambda: fake,
        )

    def make_tool(self, service: TaskOrchestrationService) -> TaskTool:
        return TaskTool(service)

    def write_state(self, state: OrchestrationState) -> OrchestrationState:
        """把进度写进临时 state_path（走真实 store，覆盖索引 + 分片 + 原子写）。

        返回**盖好 id / 时间戳**的状态——多编排寻址要靠它拿 id。
        """
        return OrchestrationStateStore(self.state_path).save(state)


# ---------------------------------------------------------------------------
# 1. 递归深度护栏
# ---------------------------------------------------------------------------


class TaskDepthScopeTest(unittest.TestCase):
    """`agent/task_depth.py` 的作用域语义。"""

    def test_default_is_zero(self):
        self.assertEqual(current_task_depth(), 0)

    def test_scope_increments_and_resets(self):
        with task_depth_scope():
            self.assertEqual(current_task_depth(), 1)
            with task_depth_scope():
                self.assertEqual(current_task_depth(), 2)
            self.assertEqual(current_task_depth(), 1)
        self.assertEqual(current_task_depth(), 0)

    def test_scope_resets_on_exception(self):
        with self.assertRaises(RuntimeError):
            with task_depth_scope():
                self.assertEqual(current_task_depth(), 1)
                raise RuntimeError("boom")
        # 异常路径必须复位：否则该会话之后的所有 task 工具调用都会被误拒。
        self.assertEqual(current_task_depth(), 0)


class DepthProbeSession(TaskSession):
    """探针会话：把 `_execute_cycle` 换掉，只记录它在什么深度被执行。"""

    def __init__(self, *args, **kwargs) -> None:
        self.observed_depths: list[int] = []
        self.raise_next = False
        super().__init__(*args, **kwargs)

    def _execute_cycle(self) -> TaskRunReport:  # type: ignore[override]
        self.observed_depths.append(current_task_depth())
        if self.raise_next:
            raise RuntimeError("会话内部炸了")
        return TaskRunReport(
            contract_id=self._contract.id,
            success=True,
            verified=True,
            stop_reason="final_response",
            repair_rounds_used=0,
        )


class TaskSessionDepthWiringTest(unittest.TestCase):
    """接线验证：深度递增点在 `TaskSession.run/resume`（所有入口共用的会话边界）。"""

    def make_session(self) -> DepthProbeSession:
        # 空注册表足够：构造期只做组件拼装，探针不跑真实循环、不发 LLM 请求。
        return DepthProbeSession(
            TaskContract(id="a", title="实现数据层"),
            llm=SequenceLLM([]),
            tool_registry=ToolRegistry(),
        )

    def test_run_enters_depth_scope(self):
        session = self.make_session()
        session.run(handoff_context="")
        self.assertEqual(session.observed_depths, [1])
        self.assertEqual(current_task_depth(), 0)

    def test_resume_enters_depth_scope(self):
        session = self.make_session()
        session.run(handoff_context="")
        session.resume(correction="请修正")
        self.assertEqual(session.observed_depths, [1, 1])
        self.assertEqual(current_task_depth(), 0)

    def test_depth_resets_when_cycle_raises(self):
        session = self.make_session()
        session.raise_next = True
        with self.assertRaises(RuntimeError):
            session.run(handoff_context="")
        self.assertEqual(session.observed_depths, [1])
        self.assertEqual(current_task_depth(), 0)


class TaskToolDepthRefusalTest(TaskToolTestCase):
    """工具第一行拦截：深度 ≥ 上限时四个 action 一律拒绝。"""

    def test_refuses_at_depth_one(self):
        tool = self.make_tool(self.make_service())
        with task_depth_scope():
            for action in ("run", "resume", "status", "detail"):
                arguments: dict = {"action": action}
                if action == "run":
                    arguments["goal"] = "做点事"
                if action == "detail":
                    arguments.update({"task_id": "a", "section": "brief"})
                with self.subTest(action=action):
                    result = tool.run(arguments)
                    self.assertFalse(result.success)
                    self.assertIn("任务执行层", result.error or "")
                    self.assertIn("再派发", result.error or "")
                    # 文案必须是给模型的**指令**（怎么把活干完），而不是干巴巴的报错。
                    self.assertIn("用现有工具", result.error or "")

    def test_allows_at_depth_below_limit(self):
        service = self.make_service()
        tool = self.make_tool(service)
        result = tool.run({"action": "status"})
        self.assertTrue(result.success)

    def test_max_depth_zero_closes_tool_everywhere(self):
        tool = self.make_tool(self.make_service(max_depth=0))
        result = tool.run({"action": "status"})
        self.assertFalse(result.success)
        self.assertIn("上限 0", result.error or "")

    def test_max_depth_two_allows_one_nesting_level(self):
        tool = self.make_tool(self.make_service(max_depth=2))
        with task_depth_scope():
            self.assertTrue(tool.run({"action": "status"}).success)
            with task_depth_scope():
                self.assertFalse(tool.run({"action": "status"}).success)


# ---------------------------------------------------------------------------
# 2. 统一入口契约
# ---------------------------------------------------------------------------


class TaskToolSchemaTest(TaskToolTestCase):
    """单工具 + action 枚举 + 权限声明 + 参数缺失的可行动失败。"""

    def test_single_tool_registered_with_expected_shape(self):
        registry = ToolRegistry()
        register_task_tools(registry, self.make_service())
        names = [tool.name for tool in registry.list()]
        self.assertEqual(names, ["task"])

        spec = registry.list()[0].tool_spec()
        self.assertEqual(spec["name"], "task")
        self.assertEqual(spec["permission"], ToolPermission.LOCAL_WRITE.value)
        self.assertEqual(spec["parameters"]["required"], ["action"])
        self.assertFalse(spec["parameters"]["additionalProperties"])
        self.assertEqual(
            spec["parameters"]["properties"]["action"]["enum"],
            ["run", "resume", "status", "detail"],
        )
        # 统一入口的意义：动作在参数里，不在工具名里——不再有 task_run 之类。
        self.assertNotIn("task_run", names)

    def test_unknown_action_is_actionable(self):
        result = self.make_tool(self.make_service()).run({"action": "explode"})
        self.assertFalse(result.success)
        self.assertIn("run", result.error or "")
        self.assertIn("status", result.error or "")

    def test_missing_action_rejected_by_schema(self):
        # action 是 required 且 enum：基类的声明式校验会先拦住它（ToolError）。
        from agent_tools.base import ToolParameterError

        with self.assertRaises(ToolParameterError):
            self.make_tool(self.make_service()).invoke({})

    def test_run_without_goal_fails_actionably(self):
        result = self.make_tool(self.make_service()).run({"action": "run"})
        self.assertFalse(result.success)
        self.assertIn("goal", result.error or "")
        self.assertIn("resume", result.error or "")

    def test_detail_without_target_fails_actionably(self):
        tool = self.make_tool(self.make_service())
        for arguments in (
            {"action": "detail"},
            {"action": "detail", "task_id": "a"},
            {"action": "detail", "section": "brief"},
        ):
            with self.subTest(arguments=arguments):
                result = tool.run(arguments)
                self.assertFalse(result.success)
                self.assertIn("task_id", result.error or "")

    def test_goal_too_long_rejected(self):
        from agent.task_service import TASK_GOAL_MAX_CHARS

        tool = self.make_tool(self.make_service())
        result = tool.run({"action": "run", "goal": "x" * (TASK_GOAL_MAX_CHARS + 1)})
        self.assertFalse(result.success)
        self.assertIn("目标过长", result.error or "")

    def test_prior_context_is_prepended_to_goal(self):
        fake = FakeOrchestrator(make_result())
        tool = self.make_tool(self.make_service(orchestrator=fake))
        tool.run(
            {"action": "run", "goal": "实现接口层", "prior_context": "上游交付了 app/db.py"}
        )
        self.assertEqual(len(fake.goals), 1)
        self.assertIn("实现接口层", fake.goals[0])
        self.assertIn("上游交付了 app/db.py", fake.goals[0])
        self.assertFalse(fake.resume_flags[0])

    def test_resume_calls_orchestrator_with_resume_flag(self):
        fake = FakeOrchestrator(make_result())
        tool = self.make_tool(self.make_service(orchestrator=fake))
        result = tool.run({"action": "resume"})
        self.assertTrue(result.success)
        self.assertEqual(fake.resume_flags, [True])
        # 恢复不接受新目标：goal 透传空串，续跑的目标取落盘进度里的原文。
        self.assertEqual(fake.goals, [""])

    def test_resume_forwards_orchestration_id_to_service(self):
        """`orchestration_id` 真的传到服务层（按 id 恢复指定那一次编排）。"""
        service = self.make_service()
        seen: dict = {}

        def fake_run(goal, *, resume=False, orchestration_id=""):
            seen.update(goal=goal, resume=resume, orchestration_id=orchestration_id)
            return make_result()

        service.run = fake_run  # 实例属性覆盖：只验工具的分发与参数透传
        result = self.make_tool(service).run(
            {"action": "resume", "orchestration_id": "orch-x-0001"}
        )

        self.assertTrue(result.success)
        self.assertEqual(seen["orchestration_id"], "orch-x-0001")
        self.assertTrue(seen["resume"])
        self.assertEqual(seen["goal"], "")

    def test_run_ignores_orchestration_id(self):
        """run 一律新起一次：传了 id 也不当恢复用（新编排的 id 由系统生成）。"""
        fake = FakeOrchestrator(make_result())
        service = self.make_service(orchestrator=fake)
        tool = self.make_tool(service)
        tool.run({"action": "run", "goal": "做点事", "orchestration_id": "orch-x-0001"})

        self.assertEqual(fake.resume_flags, [False])
        self.assertEqual(fake.goals, ["做点事"])


# ---------------------------------------------------------------------------
# 3. 返回契约
# ---------------------------------------------------------------------------


class TaskToolResultContractTest(TaskToolTestCase):
    """紧凑 content + 结构化 data + 结局分类（failed/rejected 也算 ok）。"""

    def test_completed_result_is_compact_and_structured(self):
        plan = make_plan()
        records = [
            make_record(
                "a",
                note="简报把控通过。",
                handoff_path="artifacts/a.handoff.json",
                brief_path="artifacts/a.brief.json",
                brief=make_brief("a"),
            ),
            make_record("b", status="skipped", note="上游任务未通过（a）。", brief=None),
        ]
        service = self.make_service(
            orchestrator=FakeOrchestrator(make_result(records=records, plan=plan))
        )
        self.write_state(
            OrchestrationState(goal="交付示例服务", plan=plan, task_results=[r.to_dict() for r in records])
        )
        result = self.make_tool(service).run({"action": "run", "goal": "交付示例服务"})

        self.assertTrue(result.success)
        self.assertIn("completed", result.content)
        self.assertIn("- a — accepted", result.content)
        self.assertIn("- b — skipped", result.content)
        self.assertIn("artifacts/a.handoff.json", result.content)
        self.assertIn("实现数据层并通过自测。", result.content)
        # 结构化投影：判定与引用齐全，且不含 report 正文。
        first = result.data["task_results"][0]
        self.assertEqual(first["status"], "accepted")
        self.assertEqual(first["handoff_path"], "artifacts/a.handoff.json")
        self.assertNotIn("final_response", first)

    def test_content_never_dumps_report_body(self):
        """大 report 也不能把 content 撑爆（半截 JSON 比不返回更糟）。"""
        huge_final = "执行者总结" * 2000
        long_failures = ["验收失败项 " + "x" * 300 for _ in range(30)]
        # 记录数要足够多才会真的触发截断（单条记录的行是定长的紧凑视图）。
        records = [
            make_record(
                f"t{index}",
                failures=long_failures,
                final_response=huge_final,
                handoff_path=f"artifacts/t{index}.handoff.json",
                brief_path=f"artifacts/t{index}.brief.json",
            )
            for index in range(12)
        ]
        service = self.make_service(orchestrator=FakeOrchestrator(make_result(records=records)))
        result = self.make_tool(service).run({"action": "run", "goal": "交付示例服务"})

        self.assertTrue(result.success)
        self.assertLessEqual(len(result.content), _CONTENT_MAX_CHARS + 200)
        # 执行者总结 / 验收明细都不该进这个视图（它们走 detail 分段取）。
        self.assertNotIn("执行者总结执行者总结", result.content)
        self.assertNotIn("验收失败项", result.content)
        self.assertNotIn("final_response", result.content)
        self.assertIn("已截断", result.content)
        # 结构化投影仍是完整的 12 条（不进 prompt，所以不封顶）。
        self.assertEqual(len(result.data["task_results"]), 12)

    def test_failed_outcome_is_still_ok(self):
        records = [make_record("a", status="failed", note="预算耗尽。")]
        service = self.make_service(
            orchestrator=FakeOrchestrator(
                make_result(mode="failed", records=records, user_message="编排失败：a 未通过。")
            )
        )
        result = self.make_tool(service).run({"action": "run", "goal": "交付示例服务"})

        # 依据 content-or-error 回灌语义：跑完了就是 ok，结局写进 content。
        self.assertTrue(result.success)
        self.assertIn("failed", result.content)
        self.assertEqual(result.data["mode"], "failed")

    def test_rejected_outcome_gives_next_step(self):
        service = self.make_service(
            orchestrator=FakeOrchestrator(
                make_result(
                    mode="rejected",
                    rejection_reason="目标是探索型，无法在规划期确定验收。",
                )
            )
        )
        result = self.make_tool(service).run({"action": "run", "goal": "研究一下怎么做"})

        self.assertTrue(result.success)
        self.assertIn("rejected", result.content)
        self.assertIn("探索型", result.content)
        self.assertIn("改用普通工具", result.content)

    def test_warnings_are_counted_and_pointed_at_status(self):
        records = [make_record("a")]
        service = self.make_service(
            orchestrator=FakeOrchestrator(
                make_result(records=records, warnings=["简报不可读，把控默认接受。", "第二条", "第三条"])
            )
        )
        result = self.make_tool(service).run({"action": "run", "goal": "交付示例服务"})

        self.assertIn("警告 3 条", result.content)
        self.assertIn("action=status", result.content)
        self.assertEqual(result.data["warnings_count"], 3)
        self.assertEqual(result.data["warnings"], ["简报不可读，把控默认接受。", "第二条", "第三条"])


# ---------------------------------------------------------------------------
# 4. status / detail
# ---------------------------------------------------------------------------


class TaskToolStatusTest(TaskToolTestCase):
    """`action=status`：落盘进度 + 后台现场。"""

    def test_without_any_progress(self):
        result = self.make_tool(self.make_service()).run({"action": "status"})
        self.assertTrue(result.success)
        # 不带 id = 列表视图：一条都没有时也要说清"是没记录"而不是"读不到"。
        self.assertIn("还没有任何编排记录", result.content)
        self.assertFalse(result.data["present"])
        self.assertEqual(result.data["count"], 0)

    def test_without_state_path_configured(self):
        service = self.make_service(state_path="")
        result = self.make_tool(service).run({"action": "status"})
        self.assertTrue(result.success)
        self.assertIn("未配置 task.state_path", result.content)
        self.assertFalse(result.data["present"])

    def test_list_view_then_single_view(self):
        """不带 id → 列出全部（含可续跑标记）；带 id → 那一次的阶段明细。"""
        plan = make_plan()
        records = [make_record("a", handoff_path="artifacts/a.handoff.json")]
        saved = self.write_state(
            OrchestrationState(
                goal="交付示例服务",
                plan=plan,
                mode=MODE_RUNNING,
                task_results=[r.to_dict() for r in records],
                warnings=["上游交接物缺失，已跳过注入。"],
            )
        )
        tool = self.make_tool(self.make_service())

        listed = tool.run({"action": "status"})
        self.assertTrue(listed.success)
        self.assertIn("任务编排共 1 条", listed.content)
        self.assertIn(saved.orchestration_id, listed.content)
        self.assertIn("1/2 阶段已接受", listed.content)
        self.assertIn("可续跑", listed.content)
        self.assertIn("交付示例服务", listed.content)
        self.assertEqual(listed.data["count"], 1)
        self.assertEqual(listed.data["entries"][0]["orchestration_id"], saved.orchestration_id)

        single = tool.run(
            {"action": "status", "orchestration_id": saved.orchestration_id}
        )
        self.assertTrue(single.success)
        self.assertIn("mode=running", single.content)
        self.assertIn("- a — accepted", single.content)
        self.assertIn("- b — 未派发", single.content)
        self.assertIn("可续跑：是", single.content)
        self.assertIn("警告 1 条", single.content)
        self.assertTrue(single.data["present"])
        self.assertEqual(single.data["orchestration_id"], saved.orchestration_id)
        self.assertEqual(single.data["task_results"][0]["task_id"], "a")

    def test_status_points_at_scope_section(self):
        """发现性：状态视图要告诉模型"写作用域参考去哪查"，否则第 2 层等于没接线。"""
        saved = self.write_state(
            OrchestrationState(
                goal="交付示例服务",
                plan=make_plan(),
                mode=MODE_RUNNING,
                task_results=[make_record("a").to_dict()],
            )
        )
        tool = self.make_tool(self.make_service())

        single = tool.run(
            {"action": "status", "orchestration_id": saved.orchestration_id}
        )

        self.assertIn("写作用域参考", single.content)
        self.assertIn("scope", single.content)
        self.assertIn("不是完整写集", single.content)

    def test_all_accepted_is_not_resumable(self):
        plan = make_plan()
        records = [make_record("a"), make_record("b")]
        saved = self.write_state(
            OrchestrationState(
                goal="交付示例服务",
                plan=plan,
                mode="completed",
                task_results=[r.to_dict() for r in records],
            )
        )
        tool = self.make_tool(self.make_service())

        listed = tool.run({"action": "status"})
        self.assertIn("2/2 阶段已接受", listed.content)
        self.assertNotIn("可续跑", listed.content)

        single = tool.run(
            {"action": "status", "orchestration_id": saved.orchestration_id}
        )
        self.assertIn("可续跑：否", single.content)

    def test_unknown_orchestration_id_is_actionable(self):
        saved = self.write_state(
            OrchestrationState(goal="交付示例服务", plan=make_plan(), mode=MODE_RUNNING)
        )
        result = self.make_tool(self.make_service()).run(
            {"action": "status", "orchestration_id": "orch-nope-0000"}
        )
        self.assertFalse(result.success)
        self.assertIn("orch-nope-0000", result.error or "")
        self.assertIn(saved.orchestration_id, result.error or "")
        self.assertIn("action=status", result.error or "")


class TaskToolDetailTest(TaskToolTestCase):
    """`action=detail`：五个 section 的分段取与可行动失败。"""

    def setUp(self) -> None:
        super().setUp()
        self.artifacts = self.workdir / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def write_handoff(self, task_id: str, items: dict) -> str:
        relative = f"artifacts/{task_id}.handoff.json"
        (self.workdir / relative).write_text(
            json.dumps({"task_id": task_id, "items": items}, ensure_ascii=False),
            encoding="utf-8",
        )
        return relative

    def seed(self, record: TaskResultRecord) -> TaskTool:
        plan = make_plan()
        self.write_state(
            OrchestrationState(
                goal="交付示例服务",
                plan=plan,
                mode="completed",
                task_results=[record.to_dict()],
            )
        )
        return self.make_tool(self.make_service())

    def test_brief_section(self):
        tool = self.seed(make_record("a", brief=make_brief("a", summary="数据层已完成。")))
        result = tool.run({"action": "detail", "task_id": "a", "section": "brief"})
        self.assertTrue(result.success)
        self.assertIn("完成简报", result.content)
        self.assertIn("数据层已完成。", result.content)
        self.assertIn("app/db.py", result.content)
        self.assertEqual(result.data["section"], "brief")

    def test_brief_absent_is_explained_not_crashed(self):
        tool = self.seed(make_record("a", status="failed", note="循环未自然结束。"))
        result = tool.run({"action": "detail", "task_id": "a", "section": "brief"})
        self.assertTrue(result.success)
        self.assertIn("没有完成简报", result.content)

    def test_handoff_section_reads_artifact_file(self):
        relative = self.write_handoff("a", {"变更文件清单": "app/db.py", "测试结论": "自测通过"})
        tool = self.seed(make_record("a", handoff_path=relative))
        result = tool.run({"action": "detail", "task_id": "a", "section": "handoff"})
        self.assertTrue(result.success)
        self.assertIn("变更文件清单：app/db.py", result.content)
        self.assertIn("测试结论：自测通过", result.content)
        self.assertEqual(result.data["artifact_path"], relative)

    def test_handoff_missing_file_fails_actionably(self):
        tool = self.seed(make_record("a", handoff_path="artifacts/gone.handoff.json"))
        result = tool.run({"action": "detail", "task_id": "a", "section": "handoff"})
        self.assertFalse(result.success)
        self.assertIn("artifacts/gone.handoff.json", result.error or "")
        self.assertIn("读不到", result.error or "")

    def test_verify_section_lists_each_round(self):
        tool = self.seed(
            make_record(
                "a",
                failures=["命令 1/1 退出码 1：python -m unittest", "产物不存在：app/db.py"],
                verify_times=2,
            )
        )
        result = tool.run({"action": "detail", "task_id": "a", "section": "verify"})
        self.assertTrue(result.success)
        self.assertIn("第 1 次验收", result.content)
        self.assertIn("第 2 次验收", result.content)
        self.assertIn("产物不存在：app/db.py", result.content)

    def test_final_section_returns_full_summary(self):
        tool = self.seed(make_record("a", final_response="我实现了数据层，并跑了自测。"))
        result = tool.run({"action": "detail", "task_id": "a", "section": "final"})
        self.assertTrue(result.success)
        self.assertIn("我实现了数据层，并跑了自测。", result.content)

    def test_final_section_truncates_with_pointer(self):
        tool = self.seed(make_record("a", final_response="长总结" * 3000))
        result = tool.run({"action": "detail", "task_id": "a", "section": "final"})
        self.assertTrue(result.success)
        self.assertTrue(result.data["truncated"])
        self.assertIn("已截断", result.content)

    def test_unknown_task_id_lists_available(self):
        tool = self.seed(make_record("a"))
        result = tool.run({"action": "detail", "task_id": "zzz", "section": "brief"})
        self.assertFalse(result.success)
        self.assertIn("zzz", result.error or "")
        self.assertIn("a", result.error or "")
        self.assertEqual(result.data["available"], ["a"])

    def test_detail_without_state_fails_actionably(self):
        result = self.make_tool(self.make_service()).run(
            {"action": "detail", "task_id": "a", "section": "brief"}
        )
        self.assertFalse(result.success)
        self.assertIn("没有任何编排记录", result.error or "")

    # ---- scope（写作用域参考，C 类第 2 层） ------------------------------

    def test_scope_section_lists_commands_artifacts_and_caveats(self):
        """给出的必须是**静态且真实**的信息，并且自己说清它不是完整写集。"""
        tool = self.seed(make_record("a"))

        result = tool.run({"action": "detail", "task_id": "a", "section": "scope"})

        self.assertTrue(result.success)
        self.assertIn("验收命令", result.content)
        self.assertIn("ls", result.content)  # make_plan() 里 a 的 VerifySpec(commands=["ls"])
        self.assertIn("声明产物", result.content)
        self.assertIn("不是完整写集", result.content)
        # 关键：必须劝退"当白名单用"，否则"没列出来就能改"比不给更危险。
        self.assertIn("白名单", result.content)
        self.assertIn("验收", result.content)

    def test_scope_answers_for_not_yet_dispatched_stage(self):
        """**这正是它的用途**：还没派发的阶段最危险——主会话正准备改它要用的文件。"""
        tool = self.seed(make_record("a"))  # 只有 a 有执行记录

        result = tool.run({"action": "detail", "task_id": "b", "section": "scope"})

        self.assertTrue(result.success)
        self.assertEqual(result.data["status"], "未派发")
        self.assertIn("尚未派发", result.content)

    def test_scope_without_readable_plan_says_so(self):
        """计划不可读（旧进度 / 计划段损坏）→ 说清"没有可查的写作用域"，而不是崩。"""
        self.write_state(
            OrchestrationState(
                goal="交付示例服务",
                plan=None,
                mode="completed",
                task_results=[make_record("a").to_dict()],
            )
        )
        tool = self.make_tool(self.make_service())

        result = tool.run({"action": "detail", "task_id": "a", "section": "scope"})

        self.assertTrue(result.success)
        self.assertIn("读不到这一阶段的契约", result.content)

    def test_scope_for_unknown_stage_lists_available(self):
        tool = self.seed(make_record("a"))

        result = tool.run({"action": "detail", "task_id": "zzz", "section": "scope"})

        self.assertFalse(result.success)
        self.assertIn("zzz", result.error or "")
        self.assertEqual(result.data["available"], ["a", "b"])

    def test_unknown_section_lists_scope_as_an_option(self):
        """发现性：模型只会在失败文案里学到"还有哪些 section 可用"。"""
        tool = self.seed(make_record("a"))

        result = tool.run({"action": "detail", "task_id": "a", "section": "nope"})

        self.assertFalse(result.success)
        self.assertIn("scope", result.error or "")


# ---------------------------------------------------------------------------
# 5. 后台运行
# ---------------------------------------------------------------------------


class TaskToolBackgroundTest(TaskToolTestCase):
    """后台运行：不阻塞、结束时提示、可查询、单编排不变量。"""

    def test_background_returns_immediately_and_reports_running(self):
        fake = BlockingOrchestrator(make_result())
        tool = self.make_tool(self.make_service(orchestrator=fake))

        result = tool.run({"action": "run", "goal": "后台做点事", "background": True})

        self.assertTrue(result.success)
        self.assertTrue(result.data["background"])
        self.assertEqual(result.data["job_id"], 1)
        self.assertIn("已启动", result.content)
        self.assertIn("action=status", result.content)
        # 编排仍在跑（假编排器还被 release 卡着）——证明主会话没有被阻塞。
        self.assertTrue(fake.entered.wait(2.0))
        self.assertFalse(fake.done.is_set())

        status = tool.run({"action": "status"})
        self.assertIn("后台编排 #1：运行中", status.content)
        self.assertTrue(status.data["background"]["running"])

        fake.release.set()
        self.assertTrue(fake.done.wait(2.0))

    def test_background_emits_completion_notice(self):
        fake = BlockingOrchestrator(make_result(user_message="编排完成：2 个阶段全部通过。"))
        tool = self.make_tool(self.make_service(orchestrator=fake))
        tool.run({"action": "run", "goal": "后台做点事", "background": True})
        self.assertTrue(fake.entered.wait(2.0))
        # 启动提示先于结束提示（顺序稳定）。
        self.assertIn("已启动", self.sink.messages()[0])

        fake.release.set()
        self.assertTrue(fake.done.wait(2.0))
        self.assertTrue(
            wait_until(lambda: any("已完成" in m for m in self.sink.messages())),
            f"未收到结束提示：{self.sink.messages()}",
        )
        completion = [m for m in self.sink.messages() if "已完成" in m][0]
        self.assertIn("后台任务编排 #1", completion)
        self.assertIn("2 个阶段全部通过", completion)

        # 结束后 status 报"已结束"，结果保留供查询（"只在结束时提示"的落点）。
        status = tool.run({"action": "status"})
        self.assertIn("已结束", status.content)
        self.assertFalse(status.data["background"]["running"])

    def test_second_orchestration_refused_while_background_running(self):
        fake = BlockingOrchestrator(make_result())
        tool = self.make_tool(self.make_service(orchestrator=fake))
        tool.run({"action": "run", "goal": "后台做点事", "background": True})
        self.assertTrue(fake.entered.wait(2.0))

        for arguments in (
            {"action": "run", "goal": "再来一个"},
            {"action": "run", "goal": "再来一个", "background": True},
            {"action": "resume"},
        ):
            with self.subTest(arguments=arguments):
                result = tool.run(arguments)
                self.assertFalse(result.success)
                self.assertIn("已有编排正在运行", result.error or "")
                self.assertIn("task action=status", result.error or "")

        fake.release.set()
        self.assertTrue(fake.done.wait(2.0))
        # 结束后槽位释放：轮询一次真实 run（它有界，不会挂住测试）。
        self.assertTrue(
            wait_until(lambda: tool.run({"action": "run", "goal": "再来一个"}).success),
            "编排结束后单编排槽位未释放",
        )

    def test_background_resume_flag_is_forwarded(self):
        fake = FakeOrchestrator(make_result())
        service = self.make_service(orchestrator=fake)
        # resume 走后台：orchestrator 应收到 resume=True（goal 透传空串）。
        service.start_background("", resume=True)
        self.assertTrue(wait_until(lambda: fake.resume_flags == [True]))
        self.assertEqual(fake.goals, [""])

    def test_background_start_states_the_workspace_write_contract(self):
        """C 类第 1 层：后台启动文案必须带上"工作区写入契约"。

        为什么放在这里而不是"计划产生后推送"：`background=true` 返回时计划**还不存在**
        （规划在后台线程里做），工具结果才是唯一"就在决策点上"的注入通道。
        """
        tool = self.make_tool(self.make_service(orchestrator=FakeOrchestrator(make_result())))

        result = tool.run({"action": "run", "goal": "后台做点事", "background": True})

        self.assertTrue(result.success)
        self.assertIn("工作区写入契约", result.content)
        self.assertIn("不要对同一批文件做写操作", result.content)
        # 必须说清"受影响的是什么、不受影响的是什么、替代做法是什么"。
        self.assertIn("验收", result.content)
        self.assertIn("只读操作", result.content)
        self.assertIn("task action=status", result.content)

    def test_background_exception_is_surfaced(self):
        tool = self.make_tool(self.make_service(orchestrator=ExplodingOrchestrator()))
        result = tool.run({"action": "run", "goal": "后台做点事", "background": True})
        self.assertTrue(result.success)  # 启动成功（失败在后台发生）

        self.assertTrue(
            wait_until(lambda: any("异常结束" in m for m in self.sink.messages())),
            f"未收到异常结束提示：{self.sink.messages()}",
        )
        snapshot = tool.service.background_snapshot()
        self.assertIn("RuntimeError", snapshot.error)
        status = tool.run({"action": "status"})
        self.assertIn("异常结束", status.content)
        self.assertIn("RuntimeError", status.content)

    def test_foreground_run_blocks_until_finished(self):
        """background=false（默认）必须阻塞主会话到编排结束。"""
        fake = BlockingOrchestrator(make_result())
        tool = self.make_tool(self.make_service(orchestrator=fake))
        outcome: dict = {}

        def call() -> None:
            outcome["result"] = tool.run({"action": "run", "goal": "同步做点事"})

        worker = threading.Thread(target=call, daemon=True)
        worker.start()
        self.assertTrue(fake.entered.wait(2.0))
        worker.join(0.2)
        self.assertTrue(worker.is_alive(), "foreground 未阻塞：编排未结束就返回了")

        fake.release.set()
        self.assertTrue(fake.done.wait(2.0))
        worker.join(5.0)
        self.assertFalse(worker.is_alive())
        self.assertTrue(outcome["result"].success)
        self.assertIn("completed", outcome["result"].content)


class TaskOrchestrationServiceTest(TaskToolTestCase):
    """服务层装配与早失败。"""

    def test_requires_registry_or_factory(self):
        with self.assertRaises(ValueError):
            TaskOrchestrationService(
                llm=object(), task_config=TaskConfig(state_path=""), tool_registry=None
            )

    def test_builds_orchestrator_with_configured_paths(self):
        """服务层 → 编排器这一跳：路径、产物目录、权限策略、环境事实、保留上限都到位。

        与 `tests/test_task_commands.py::TaskGoalWiringTest`（入口 → 服务层）配对：
        两跳各测一次，中间任何一跳丢参数都会红。
        """
        service = TaskOrchestrationService(
            llm=object(),
            task_config=TaskConfig(
                state_path=str(self.state_path),
                artifacts_dir="arts",
                max_orchestrations=5,
            ),
            tool_registry=ToolRegistry(),
            workspace_root=str(self.workdir),
            permission_policy=object(),
            python_command="py -3",
        )
        orchestrator = service.build_orchestrator()

        # 口径与 chat.py 的 /task 构造一致：路径与产物目录来自 task 配置段。
        self.assertEqual(orchestrator._state_store.path, self.state_path)
        self.assertEqual(orchestrator._artifacts_dir, "arts")
        self.assertEqual(orchestrator._max_orchestrations, 5)
        # 权限策略被包成门禁（非 None = 没退回"只读"保守缺省）。
        self.assertIsNotNone(orchestrator._permission_gate)
        # 解释器命令 → 本机环境事实行（规划器的验收命令按它书写）。
        self.assertTrue(orchestrator._planner_env_facts)
        self.assertIn("py -3", "\n".join(orchestrator._planner_env_facts))

    def test_build_orchestrator_pins_injected_id(self):
        """注入的 orchestration_id 真的固定到编排器（恢复指定编排 / 后台预先定 id）。"""
        service = TaskOrchestrationService(
            llm=object(),
            task_config=TaskConfig(state_path=str(self.state_path)),
            tool_registry=ToolRegistry(),
            workspace_root=str(self.workdir),
        )
        self.assertEqual(service.build_orchestrator()._orchestration_id, "")
        self.assertEqual(
            service.build_orchestrator(orchestration_id="orch-x-0001")._orchestration_id,
            "orch-x-0001",
        )

    def test_state_store_is_none_without_path(self):
        service = self.make_service(state_path="")
        self.assertIsNone(service.state_store())
        self.assertIsNone(service.load_state())

    def test_default_max_depth_is_one(self):
        service = TaskOrchestrationService(
            llm=object(),
            task_config=TaskConfig(state_path=str(self.state_path)),
            tool_registry=ToolRegistry(),
        )
        self.assertEqual(service.max_depth, 1)


class OrchestrationSlotLockTest(TaskToolTestCase):
    """跨进程 / 多实例槽位（2026-10 三补）。

    背景：`/task` 入口与 `task` 工具**各自 new 一个** `TaskOrchestrationService`（见
    `chat.py`），所以进程内那把 `_busy_reason` 拦不住"模型起了后台编排、用户又敲 /task"，
    两个 CLI 会话（两个进程）同理。这里断言这些路径现在都被文件锁挡住，且**异常/结束时
    一定放锁**（漏锁会把后续所有编排挡在自己手里）。
    """

    def test_lock_paths_are_derived_from_state_path(self):
        service = self.make_service()
        self.assertEqual(
            service.slot_lock_path, self.state_path.with_name("task_state.json.lock")
        )
        self.assertEqual(
            service.orchestration_lock_path("orch-a"),
            self.state_path.with_name("task_state.d") / "orch-a.lock",
        )

    def test_no_lock_paths_without_state_path(self):
        """未配置 `state_path`（库 / 测试口径）→ 不加锁，且编排照常能跑。"""
        service = self.make_service(state_path="")
        self.assertIsNone(service.slot_lock_path)
        self.assertIsNone(service.orchestration_lock_path("orch-a"))
        self.assertEqual(service.run("做点事").mode, "completed")

    def test_other_instance_holding_slot_is_refused(self):
        """另一个服务实例（另一个入口 / 另一个会话）占着槽位 → 本实例拒绝，不并跑。"""
        holder = ProcessFileLock(self.make_service().slot_lock_path)
        holder.acquire()
        try:
            service = self.make_service()
            for call in (
                lambda: service.run("做点事"),
                lambda: service.start_background("做点事"),
            ):
                with self.subTest(call=call):
                    with self.assertRaises(TaskBusyError) as ctx:
                        call()
                    message = str(ctx.exception)
                    self.assertIn("已有编排正在运行", message)
                    self.assertIn("task action=status", message)
                    self.assertIn(str(os.getpid()), message)  # 报出占用者，便于判断
        finally:
            holder.release()

        # 释放后同一个实例可用（冲突路径没把槽位漏在自己手里）。
        self.assertEqual(service.run("做点事").mode, "completed")

    def test_same_orchestration_id_is_refused(self):
        """同一次编排不能被两处同时操作（典型：两个会话都去 resume 同一个 id）。"""
        holder = ProcessFileLock(
            self.make_service().orchestration_lock_path("orch-shared")
        )
        holder.acquire()
        try:
            service = self.make_service()
            with self.assertRaises(TaskBusyError) as ctx:
                service.run("", resume=True, orchestration_id="orch-shared")
            self.assertIn("orch-shared", str(ctx.exception))
        finally:
            holder.release()

    def test_slot_is_released_when_orchestrator_raises(self):
        """异常路径也必须放锁（否则一次失败会把编排能力永久锁死）。"""
        service = self.make_service(orchestrator=ExplodingOrchestrator())
        with self.assertRaises(RuntimeError):
            service.run("做点事")
        self.assert_locks_released(service)

    def test_slot_is_released_when_background_ends(self):
        """后台路径的锁由工作线程释放（它没有前台那样的调用栈 `finally`）。"""
        service = self.make_service(orchestrator=FakeOrchestrator(make_result()))
        job = service.start_background("后台做点事")
        self.assertTrue(wait_until(lambda: not job.running), "后台编排未结束")
        self.assert_locks_released(service)

    def test_slot_is_released_when_background_raises(self):
        service = self.make_service(orchestrator=ExplodingOrchestrator())
        job = service.start_background("后台做点事")
        self.assertTrue(wait_until(lambda: not job.running), "后台编排未结束")
        self.assertTrue(job.error)
        self.assert_locks_released(service)

    def assert_locks_released(self, service: TaskOrchestrationService) -> None:
        """槽位与工作区租约都必须已释放（拿着不放会把后续编排全挡掉）。"""
        for path in (service.slot_lock_path, service.workspace_lease_path):
            if path is None:
                continue
            lock = ProcessFileLock(path)
            lock.acquire()
            lock.release()


class WorkspaceLeaseTest(TaskToolTestCase):
    """工作区租约（B 类，2026-10 三补）：账本不同、工作区相同时也必须串行。

    起因：前两把锁的 key 都是 `state_path`，而 `state_path` 与 `workspace.root` 是两个
    独立配置键——两个会话完全可能"账本不同、工作区相同"，此时按账本串行等于没串行，
    而真正会被写坏的（源码树、以及双方的验收）恰恰是工作区。
    """

    def test_lease_path_is_derived_from_workspace_root(self):
        service = self.make_service(workspace_root=str(self.workdir))
        self.assertEqual(
            service.workspace_lease_path,
            (self.workdir / "data" / "task_workspace.lock").resolve(),
        )

    def test_lease_path_follows_other_spellings_of_the_same_tree(self):
        """`..` / 尾斜杠 / 相对写法都必须收敛到同一个租约——否则同一棵树会有两把锁。"""
        absolute = self.make_service(workspace_root=str(self.workdir))
        detoured = self.make_service(
            workspace_root=str(self.workdir / "no_such_subdir" / "..")
        )
        self.assertEqual(absolute.workspace_lease_path, detoured.workspace_lease_path)

    @unittest.skipUnless(os.name == "nt", "仅 Windows：路径大小写不敏感")
    def test_lease_path_is_case_insensitive_on_windows(self):
        lower = self.make_service(workspace_root=str(self.workdir).lower())
        mixed = self.make_service(workspace_root=str(self.workdir).upper())
        self.assertEqual(lower.workspace_lease_path, mixed.workspace_lease_path)

    def test_disabled_by_config(self):
        """`task.workspace_lock=false` → 退回只按 state_path 串行（不产生租约）。"""
        service = self.make_service(workspace_lock=False)
        self.assertIsNone(service.workspace_lease_path)
        self.assertEqual(service.run("做点事").mode, "completed")

    def test_same_workspace_different_state_paths_are_refused(self):
        """**B 类的判据**：两份 `state_path`、同一个 `workspace_root` → 第二个必须被拒。"""
        workspace = str(self.workdir / "shared_ws")
        other = self.make_service(
            state_path=str(self.workdir / "other_state.json"),
            workspace_root=workspace,
        )
        holder = ProcessFileLock(self.make_service(workspace_root=workspace).workspace_lease_path)
        holder.acquire()
        try:
            for call in (
                lambda: other.run("做点事"),
                lambda: other.start_background("做点事"),
            ):
                with self.subTest(call=call):
                    with self.assertRaises(TaskBusyError) as ctx:
                        call()
                    self.assert_workspace_conflict_message(
                        str(ctx.exception), other.workspace_lease_path.parent.parent
                    )
        finally:
            holder.release()
        self.assertEqual(other.run("做点事").mode, "completed")

    def test_different_workspaces_do_not_block_each_other(self):
        """别过度串行化：不同工作区 + 不同账本应当照常并行（这里验证不互斥）。"""
        first = self.make_service(
            state_path=str(self.workdir / "a.json"),
            workspace_root=str(self.workdir / "ws_a"),
        )
        second = self.make_service(
            state_path=str(self.workdir / "b.json"),
            workspace_root=str(self.workdir / "ws_b"),
        )
        holder = ProcessFileLock(first.workspace_lease_path)
        holder.acquire()
        try:
            self.assertEqual(second.run("做点事").mode, "completed")
        finally:
            holder.release()

    def test_conflict_message_reports_the_holder_orchestration(self):
        """占用者可能在另一个会话里、本会话查不到——租约里留下的"是谁"必须传达到文案。"""
        service = self.make_service()
        holder = ProcessFileLock(service.workspace_lease_path)
        holder.acquire(note="编排 orch-held-0001 目标：交付示例服务")
        try:
            with self.assertRaises(TaskBusyError) as ctx:
                service.run("做点事")
            message = str(ctx.exception)
            self.assertIn("orch-held-0001", message)
            self.assertIn("交付示例服务", message)
        finally:
            holder.release()

    def assert_workspace_conflict_message(self, message: str, workspace) -> None:
        """文案准确性断言（这轮的重点：说错会让模型走错方向）。

        逐条对应一个**可能做错的决策**：把启动失败当成编排失败 / 当成目标不可行 /
        去 status 里找占用者（看不到）/ 干脆在主会话里直接改同一批文件。
        """
        self.assertIn("已有编排正在运行", message)
        self.assertIn("工作区", message)
        self.assertIn(str(workspace), message)
        self.assertIn(str(os.getpid()), message)  # 报出占用者
        # ① 没跑起来 ≠ 编排失败：说清"没有启动、没改动"，并点明重试同样会被拒。
        self.assertIn("并未启动任何编排", message)
        self.assertIn("同样会被拒", message)
        # ② 占用者不在本会话进度里 → 明确劝退"用 status 观察它"。
        self.assertIn("看不到它", message)
        # ③ 明确劝退"改在主会话里直接编辑"（那正是会互相踩的事）。
        self.assertIn("主会话", message)
        # ④ 代价要落在"双方验收失真"上，而不是"文件锁被占了"。
        self.assertIn("验收", message)


if __name__ == "__main__":
    unittest.main()
