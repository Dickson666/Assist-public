"""TaskOrchestrator 定向测试（M3 T5，agent/task_orchestrator.py）。

覆盖：
1. 快乐路径全 accept：派发顺序 = topo 序、mode=completed、逐任务摘要进 user_message；
2. rework → context_chars 低于阈值 → 走 resume（同实例、correction 透传、
   最终 rework_accepted）；
3. rework → 高于阈值 → 新建会话接力（run 收到含更正说明 / 上轮简报摘要 /
   交接物条目摘要的 handoff_context）；
4. 重派上界耗尽 → 任务 failed + 下游 skipped + mode=failed；
5. planner 准入拒绝 → mode=rejected 且零会话创建；
6. 空契约计划 → mode=failed（errors 固定文案）；
7. 把控评估连续非法 → warning + 默认 accept；
8. OrchestrationResult JSON 往返（嵌套自动还原）；
9. P0 权限门禁接线：permission_policy 包装成 PolicyPermissionGate 后透传会话、
   显式 permission_gate 优先且原样透传、两者都不给时透传 None（会话侧退回
   保守缺省）；
10. P1 环境事实：planner_env_facts 追加到规划 system 末尾，缺省时 system 与
   提示词文件字节一致。

11. 进度落盘与恢复（§11，2026-10 补全）：计划定案安全点 + 每任务一个安全点、
    中断后已完成任务不重跑（run(goal, resume=True)）、目标不一致拒绝恢复、
    无进度 / 未配置落盘 / 全部已完成三种恢复结局、落盘失败降级为告警。

补充边界：session 异常只标记该任务 failed 不中断整体；规划阶段 LLM 异常 →
failed；session_factory=None 且无 tool_registry → ValueError。

约定：统一可脚本化 FakeLLM（按调用次序出队）+ 脚本化假会话（run/resume 返回
预置 TaskRunReport 并落盘简报 / 交接物）；临时文件只写 data/_t5_scratch/，
teardown 用 shutil.rmtree(..., ignore_errors=True) 清理；不跑全量套件。
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import subprocess
import unittest
from unittest.mock import patch

from agent.permissions import ToolPermissionPolicy
from agent.progress import ProgressEvent, ProgressSink
from agent.task_handoff import CompletionBrief
from agent.task_orchestrator import (
    EvalVerdict,
    OrchestrationResult,
    TaskOrchestrator,
    TaskResultRecord,
)
from agent.task_plan import TaskPlan, validate_plan
from agent.task_session import TaskRunReport
from agent.task_state import OrchestrationStateStore
from agent.task_verify import VerifyReport
from agent_tools.builtin import build_default_registry
from config import ToolPolicyConfig
from harness.adapters import PolicyPermissionGate
from harness.policies import AllowAllPermissionGate, PermissionDecision
from tests.helpers import force_rmtree
from harness.protocol import (
    EVENT_TOOL_START,
    STOP_FINAL_RESPONSE,
    LoopEvent,
    ToolCall,
)

SCRATCH = pathlib.Path("data") / "_t5_scratch"

# TaskRunReport 是否已带 context_chars 字段（T3 并行任务落地中）；未落地时用
# frozen 子类补上该字段，保证测试能驱动续跑修复 / 接力重派两条分流。
_REPORT_FIELD_NAMES = {item.name for item in dataclasses.fields(TaskRunReport)}
if "context_chars" in _REPORT_FIELD_NAMES:
    _ReportWithChars = TaskRunReport
else:

    @dataclasses.dataclass(frozen=True)
    class _ReportWithChars(TaskRunReport):
        context_chars: int = 0


def make_report(
    contract_id: str,
    *,
    success: bool,
    context_chars: int = 0,
    message: str = "",
    summary: str = "",
    handoff_items: dict | None = None,
    handoff_raw: str | None = None,
    artifacts_dir: pathlib.Path | None = None,
) -> TaskRunReport:
    """构造一份预置 TaskRunReport；success 时顺带落盘简报 / 交接物（模拟 T3 收尾）。

    ``handoff_raw`` 非空时按原文写入交接物文件（构造"非法 JSON"容错场景），
    优先于 ``handoff_items``。
    """
    brief_path = ""
    handoff_path = ""
    if success and artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        brief_payload = {
            "task_id": contract_id,
            "summary": summary,
            "produced": [f"notes/{contract_id}.md"],
            "conclusions": "定向验收通过",
            "risks": "无",
            "deviations": "无",
        }
        brief_file = artifacts_dir / f"{contract_id}.brief.json"
        brief_file.write_text(
            json.dumps(brief_payload, ensure_ascii=False), encoding="utf-8"
        )
        brief_path = brief_file.as_posix()
        if handoff_raw is not None or handoff_items is not None:
            handoff_file = artifacts_dir / f"{contract_id}.handoff.json"
            if handoff_raw is not None:
                handoff_file.write_text(handoff_raw, encoding="utf-8")
            else:
                handoff_file.write_text(
                    json.dumps(
                        {"task_id": contract_id, "items": handoff_items},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            handoff_path = handoff_file.as_posix()
    return _ReportWithChars(
        contract_id=contract_id,
        success=success,
        verified=success,
        stop_reason=STOP_FINAL_RESPONSE,
        repair_rounds_used=0,
        verify_reports=[VerifyReport(ok=True)] if success else [],
        final_response=summary,
        handoff_path=handoff_path,
        brief_path=brief_path,
        handoff_error="",
        message=message or (f"任务 {contract_id} 完成。" if success else f"任务 {contract_id} 失败。"),
        context_chars=context_chars,
    )


class ScriptedSession:
    """脚本化假会话：run/resume 弹出预置步骤，并记录调用（handoff_context / correction）。"""

    def __init__(self, contract, script: list[dict], artifacts_dir: pathlib.Path) -> None:
        self.contract = contract
        self._script = list(script)
        self._artifacts = artifacts_dir
        self.run_calls: list[str] = []
        self.resume_calls: list[str] = []

    def run(self, *, handoff_context: str = "") -> TaskRunReport:
        self.run_calls.append(handoff_context)
        return self._play("run")

    def resume(self, *, correction: str = "") -> TaskRunReport:
        self.resume_calls.append(correction)
        return self._play("resume")

    def _play(self, method: str) -> TaskRunReport:
        if not self._script:
            raise AssertionError(f"任务 {self.contract.id} 的假会话脚本已耗尽（{method}）。")
        step = self._script.pop(0)
        success = bool(step.get("success", True))
        return make_report(
            self.contract.id,
            success=success,
            context_chars=int(step.get("context_chars", 0)),
            message=step.get("message", ""),
            summary=step.get("summary", ""),
            handoff_items=step.get("handoff_items"),
            handoff_raw=step.get("handoff_raw"),
            artifacts_dir=self._artifacts if success else None,
        )


class WritingSession:
    """假会话：run 期间往工作区写文件（模拟"本任务的额外产物 / 另一个写者"的改动）。

    工作区检测（`agent/workspace_watch.py`）**无法归因是谁改的**，所以它测的就是
    "窗口内出现了声明产物之外的改动"这件事本身——本替身正是为此而存在。
    """

    def __init__(self, contract, writes: dict[str, str], artifacts_dir) -> None:
        self.contract = contract
        self._writes = dict(writes)
        self._artifacts = artifacts_dir

    def run(self, *, handoff_context: str = "") -> TaskRunReport:
        for relative, text in self._writes.items():
            path = pathlib.Path(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return make_report(
            self.contract.id,
            success=True,
            summary=f"完成 {self.contract.id}",
            artifacts_dir=self._artifacts,
        )

    def resume(self, *, correction: str = "") -> TaskRunReport:  # pragma: no cover - 本替身不返工
        return self.run()


class BoomSession:
    """run 即抛非 HandoffGenerationError 异常的假会话（异常边界用）。"""

    def __init__(self, contract) -> None:
        self.contract = contract

    def run(self, *, handoff_context: str = "") -> TaskRunReport:
        raise RuntimeError("工具循环崩溃")


class InterruptingSession:
    """run 即抛 ``KeyboardInterrupt`` 的假会话（模拟进程在任务执行中被中断）。

    刻意抛 **BaseException** 而非 Exception：编排器只捕 Exception（单任务异常标记
    failed、不中断整体），所以这等价于"用户 Ctrl-C / 进程被杀"——只有真的从
    ``run()`` 里逃出去，才能验证"中断点之前的任务已落盘"。
    """

    def __init__(self, contract) -> None:
        self.contract = contract

    def run(self, *, handoff_context: str = "") -> TaskRunReport:
        raise KeyboardInterrupt()


class FakeLLM:
    """统一假 LLM：.chat 按调用次序出队响应（规划 JSON → 把控评估 JSON …）。"""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            raise AssertionError("FakeLLM 收到超出预期的调用次数。")
        return self.responses.pop(0)


class BoomLLM:
    """每次调用都抛异常的假 LLM（规划阶段异常用）。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict]) -> str:
        self.calls += 1
        raise RuntimeError("网络中断")


class RecordingProgress(ProgressSink):
    """把进度事件收进列表的假 ProgressSink（进度观测断言用）。"""

    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event)

    def messages(self) -> list[str]:
        """全部进度文案（按发出顺序），供 `assertIn` 直接比对。"""
        return [event.message for event in self.events]


class RecordingPolicy:
    """记录被判定工具名、一律拒绝的假权限策略（验证门禁确实委托给它）。"""
    def __init__(self) -> None:
        self.calls: list[str] = []

    def allow(self, tool_call, *, registry, user_message):
        self.calls.append(tool_call.tool_name)
        return PermissionDecision(allowed=False, reason="禁止该工具")


def contract_payload(
    task_id: str,
    depends_on: list[str] | None = None,
    max_redispatch: int = 1,
    artifacts: list[str] | None = None,
) -> dict:
    return {
        "id": task_id,
        "title": f"阶段 {task_id}",
        "depends_on": list(depends_on or []),
        "input": ("上游交接：" + "、".join(depends_on)) if depends_on else "无上游交接物",
        "verify": {
            "commands": [],
            "artifacts": [
                {"path": path, "must_exist": True, "contains": []}
                for path in (artifacts or [])
            ],
        },
        "handoff": {"items": ["变更文件清单", "测试结论"]},
        "budget": {"max_steps": 10, "max_cost_usd": None, "max_redispatch": max_redispatch},
    }


def plan_payload(contracts: list[dict]) -> str:
    return json.dumps(
        {"admissible": True, "goal": "示例目标", "contracts": contracts},
        ensure_ascii=False,
    )


def accept_text(reason: str = "按契约完成，无偏离") -> str:
    return json.dumps({"verdict": "accept", "reason": reason, "correction": ""}, ensure_ascii=False)


def rework_text(correction: str, reason: str = "与契约存在偏离") -> str:
    return json.dumps(
        {"verdict": "rework", "reason": reason, "correction": correction},
        ensure_ascii=False,
    )


class OrchestratorTestCase(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.artifacts = SCRATCH / "artifacts"
        self.creation_log: list[str] = []
        self.sessions: dict[str, list] = {}

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def make_factory(self, scripts_by_task: dict[str, list[list[dict]]]):
        """会话工厂：记录创建顺序；每任务一个"脚本队列的队列"（每个新会话弹一份）。"""
        queues = {task_id: list(scripts) for task_id, scripts in scripts_by_task.items()}
        creation_log = self.creation_log
        sessions = self.sessions
        artifacts = self.artifacts

        def factory(contract):
            creation_log.append(contract.id)
            queue = queues.get(contract.id)
            script = queue.pop(0) if queue else []
            session = ScriptedSession(contract, script, artifacts)
            sessions.setdefault(contract.id, []).append(session)
            return session

        return factory

    def make_orchestrator(
        self,
        llm,
        factory,
        *,
        plan_editing_enabled: bool = False,
        research_then_replan_enabled: bool = False,
    ) -> TaskOrchestrator:
        return TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(SCRATCH),
            artifacts_dir="artifacts",
            plan_editing_enabled=plan_editing_enabled,
            research_then_replan_enabled=research_then_replan_enabled,
        )

    # ---------- 1. 快乐路径 ----------

    def test_happy_path_all_accept_in_topo_order(self):
        llm = FakeLLM(
            [
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                        contract_payload("c", ["b"]),
                    ]
                ),
                accept_text("阶段 a 通过"),
                accept_text("阶段 b 通过"),
                accept_text("阶段 c 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 100, "summary": "完成阶段 a",
                        "handoff_items": {"变更文件清单": "notes/a.md"}}]],
                "b": [[{"success": True, "context_chars": 100, "summary": "完成阶段 b",
                        "handoff_items": {"变更文件清单": "notes/b.md"}}]],
                "c": [[{"success": True, "context_chars": 100, "summary": "完成阶段 c"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(self.creation_log, ["a", "b", "c"])  # 派发顺序 = topo 序
        self.assertEqual(result.rejection_reason, "")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        self.assertEqual(len(result.task_results), 3)
        for record in result.task_results:
            self.assertEqual(record.status, "accepted")
            self.assertEqual(record.redispatch_count, 0)
            self.assertEqual(len(record.reports), 1)
            self.assertEqual(len(record.briefs), 1)
        self.assertEqual(llm.responses, [])  # 响应恰好耗尽：1 规划 + 3 把控
        # 首次调用是规划（system = 规划提示词），其余为把控评估（system = 把控文案）。
        self.assertEqual(llm.calls[0][0]["role"], "system")
        self.assertEqual(len(llm.calls[0]), 2)
        eval_call = llm.calls[1]
        self.assertIn("计划层简报把控者", eval_call[0]["content"])
        # 把控 user = 契约概要 + 简报全文：含任务 id 与该任务简报摘要。
        joined = eval_call[0]["content"] + "\n" + eval_call[1]["content"]
        self.assertIn("id：a", joined)
        self.assertIn("完成阶段 a", joined)
        # user_message 含逐任务一行摘要（id / status / 重派次数 / 简报要点）。
        for task_id, summary in (("a", "完成阶段 a"), ("b", "完成阶段 b"), ("c", "完成阶段 c")):
            self.assertIn(f"[{task_id}] accepted", result.user_message)
            self.assertIn(summary, result.user_message)
        self.assertIn("编排完成", result.user_message)

    # ---------- 2. rework 低上下文 → resume ----------

    def test_rework_low_context_resumes_same_session(self):
        correction = "把导出函数名改成 foo_bar"
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a")]),
                rework_text(correction, "接口命名与契约不一致"),
                accept_text("已按更正说明修正"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [
                    [
                        {"success": True, "context_chars": 100, "summary": "第一轮完成"},
                        {"success": True, "context_chars": 100, "summary": "修复后完成"},
                    ]
                ]
            }
        )
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        record = result.task_results[0]
        self.assertEqual(record.task_id, "a")
        self.assertEqual(record.status, "rework_accepted")
        self.assertEqual(record.redispatch_count, 1)
        self.assertEqual(len(record.reports), 2)
        self.assertEqual(len(record.briefs), 2)
        # 同一实例续跑：该任务只建了一个会话；correction 原样透传给 resume。
        self.assertEqual(len(self.sessions["a"]), 1)
        session = self.sessions["a"][0]
        self.assertEqual(session.run_calls, [""])
        self.assertEqual(session.resume_calls, [correction])
        self.assertEqual(llm.responses, [])

    # ---------- 3. rework 高上下文 → 接力重派 ----------

    def test_rework_high_context_redispatches_new_session(self):
        correction = "补齐 notes/a.md 的导出符号清单"
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a")]),
                rework_text(correction, "交接条目缺失关键内容"),
                accept_text("接力会话已补齐"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [
                    [
                        {
                            "success": True,
                            "context_chars": 90000,  # > 默认阈值 30000
                            "summary": "长上下文第一轮完成",
                            "handoff_items": {"变更文件清单": "notes/a.md 已写入"},
                        }
                    ],
                    [{"success": True, "context_chars": 50, "summary": "接力会话完成"}],
                ]
            }
        )
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        record = result.task_results[0]
        self.assertEqual(record.status, "rework_accepted")
        self.assertEqual(record.redispatch_count, 1)
        # 新建会话接力：两个会话实例，第一轮未走 resume。
        self.assertEqual(len(self.sessions["a"]), 2)
        self.assertEqual(self.sessions["a"][0].resume_calls, [])
        handoff_context = self.sessions["a"][1].run_calls[0]
        self.assertIn(correction, handoff_context)  # 更正说明
        self.assertIn("长上下文第一轮完成", handoff_context)  # 上轮简报摘要
        self.assertIn("notes/a.md 已写入", handoff_context)  # 交接物条目摘要（§7 下游注入）
        self.assertEqual(llm.responses, [])

    # ---------- 4. 重派上界耗尽 ----------

    def test_redispatch_budget_exhausted_fails_and_downstream_skipped(self):
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                rework_text("修正一", "偏离一"),
                rework_text("修正二", "偏离二"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [
                    [
                        {"success": True, "context_chars": 10, "summary": "第一轮"},
                        {"success": True, "context_chars": 10, "summary": "第二轮"},
                    ]
                ],
                "b": [[{"success": True, "context_chars": 10, "summary": "不应执行"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "failed")
        record_a, record_b = result.task_results
        self.assertEqual(record_a.status, "failed")
        self.assertEqual(record_a.redispatch_count, 1)  # max_redispatch=1，重派恰 1 次
        self.assertEqual(len(record_a.reports), 2)
        self.assertEqual(len(record_a.briefs), 2)
        self.assertIn("上界", record_a.note)
        # 下游被跳过：未创建会话、零报告零简报。
        self.assertEqual(record_b.status, "skipped")
        self.assertEqual(record_b.redispatch_count, 0)
        self.assertEqual(record_b.reports, [])
        self.assertEqual(record_b.briefs, [])
        self.assertNotIn("b", self.sessions)
        self.assertIn("b", result.user_message)
        self.assertEqual(llm.responses, [])

    # ---------- 5. planner 准入拒绝 ----------

    def test_planner_rejection_creates_no_session(self):
        reason = "目标偏探索，规划期无法固定验收条件"
        llm = FakeLLM([json.dumps({"admissible": False, "reason": reason}, ensure_ascii=False)])
        factory = self.make_factory({})
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("随便探索一下这个仓库")

        self.assertEqual(result.mode, "rejected")
        self.assertEqual(result.rejection_reason, reason)
        self.assertIsNone(result.plan)
        self.assertEqual(result.task_results, [])
        self.assertEqual(self.creation_log, [])
        self.assertEqual(len(llm.calls), 1)  # 只有规划调用，无把控评估

    # ---------- 6. 空契约 ----------

    def test_empty_contracts_failed_with_fixed_error(self):
        llm = FakeLLM(
            [json.dumps({"admissible": True, "goal": "g", "contracts": []}, ensure_ascii=False)]
        )
        factory = self.make_factory({})
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "failed")
        self.assertEqual(result.errors, ["计划包含 0 个任务契约"])
        self.assertIsInstance(result.plan, TaskPlan)
        self.assertEqual(result.plan.contracts, [])
        self.assertEqual(self.creation_log, [])

    # ---------- 7. 把控评估连续非法 ----------

    def test_eval_invalid_twice_defaults_accept_with_warning(self):
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a")]),
                "这不是 JSON",
                "这也不是 JSON",
            ]
        )
        factory = self.make_factory(
            {"a": [[{"success": True, "context_chars": 10, "summary": "完成"}]]}
        )
        orchestrator = self.make_orchestrator(llm, factory)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        record = result.task_results[0]
        self.assertEqual(record.status, "accepted")
        self.assertEqual(record.redispatch_count, 0)
        self.assertEqual(len(llm.calls), 3)  # 1 规划 + 2 次把控评估（含重试 1 次）
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("把控评估", result.warnings[0])
        self.assertIn("默认接受", result.warnings[0])

    # ---------- 8. OrchestrationResult JSON 往返 ----------

    def test_unreadable_brief_defaults_accept_with_warning(self):
        """完成简报不可读（brief_path 指向不存在的文件）→ 把控默认接受 + warning。

        简报是计划层唯一把控通道：不可读时按"评估失败默认接受"口径放行，
        不阻塞流水线，但必须以 warning 暴露给入口层（§8 信息边界对冲的
        容错分支，真跑从未触发）。
        """
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a")]),
                # 无把控评估调用：简报不可读直接放行。
            ]
        )
        missing_brief = SCRATCH / "artifacts" / "a.brief.json"

        class MissingBriefSession:
            def __init__(self, contract) -> None:
                self.contract = contract
                self.run_calls: list[str] = []

            def run(self, *, handoff_context: str = "") -> TaskRunReport:
                self.run_calls.append(handoff_context)
                return _ReportWithChars(
                    contract_id=self.contract.id,
                    success=True,
                    verified=True,
                    stop_reason=STOP_FINAL_RESPONSE,
                    repair_rounds_used=0,
                    verify_reports=[VerifyReport(ok=True)],
                    final_response="完成",
                    handoff_path="",
                    brief_path=str(missing_brief),
                    handoff_error="",
                    message="任务 a 完成。",
                    context_chars=10,
                )

        def factory(contract):
            self.creation_log.append(contract.id)
            return MissingBriefSession(contract)

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertFalse(missing_brief.exists())  # 前置确认：文件确实不可读
        record = result.task_results[0]
        self.assertEqual(record.status, "accepted")
        self.assertEqual(record.redispatch_count, 0)
        self.assertEqual(record.briefs, [])  # 无简报入账
        self.assertIn("默认接受", record.note)
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("不可读", result.warnings[0])
        self.assertIn("默认接受", result.warnings[0])
        # 只有规划调用：把控评估被跳过，不是重试也不是崩溃。
        self.assertEqual(len(llm.calls), 1)

    def test_orchestration_result_roundtrip(self):
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("a 通过"),
                accept_text("b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_items": {"变更文件清单": "notes/a.md"}}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )
        result = self.make_orchestrator(llm, factory).run("示例目标")

        payload = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))
        restored = OrchestrationResult.from_dict(payload)

        self.assertEqual(restored.to_dict(), result.to_dict())
        self.assertEqual(restored.mode, "completed")
        self.assertIsInstance(restored.plan, TaskPlan)
        self.assertEqual(len(restored.task_results), 2)
        for record in restored.task_results:
            self.assertIsInstance(record, TaskResultRecord)
            self.assertIsInstance(record.reports[0], TaskRunReport)
            self.assertIsInstance(record.briefs[0], CompletionBrief)
        # 空计划 / 拒绝形态也能宽松往返。
        empty = OrchestrationResult(mode="rejected", goal="g", plan=None, rejection_reason="r")
        self.assertEqual(
            OrchestrationResult.from_dict(json.loads(json.dumps(empty.to_dict()))).to_dict(),
            empty.to_dict(),
        )

    # ---------- 9. 首次派发的直接上游交接注入（T5b） ----------

    def test_first_dispatch_injects_direct_upstream_handoff(self):
        llm = FakeLLM(
            [
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                        contract_payload("c", ["b"]),
                    ]
                ),
                accept_text("a 通过"),
                accept_text("b 通过"),
                accept_text("c 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_items": {"变更文件清单": "notes/a.md 已写入",
                                          "测试结论": "a 验收通过"}}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b",
                        "handoff_items": {"变更文件清单": "notes/b.md"}}]],
                "c": [[{"success": True, "context_chars": 10, "summary": "完成 c"}]],
            }
        )

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.warnings, [])
        # 无直接上游 → 空串注入（维持原形态）。
        self.assertEqual(self.sessions["a"][0].run_calls, [""])
        # B 首次 run 收到 A 的交接条目内容。
        context_b = self.sessions["b"][0].run_calls[0]
        self.assertIn("来自上游阶段 a", context_b)
        self.assertIn("notes/a.md 已写入", context_b)
        self.assertIn("a 验收通过", context_b)
        # C 只收直接上游 B（一层，不递归传递）：含 b 内容、不含 a 内容。
        context_c = self.sessions["c"][0].run_calls[0]
        self.assertIn("来自上游阶段 b", context_c)
        self.assertIn("notes/b.md", context_c)
        self.assertNotIn("notes/a.md", context_c)
        self.assertNotIn("a 验收通过", context_c)

    def test_diamond_dual_upstream_handoff_merged_at_join(self):
        """菱形 DAG 汇合（a → b/c → d）：d 首次派发同时收到两份直接上游交接摘要。

        真跑两轮均为线性链，汇合任务的**双上游注入拼接**从未真实发生——此处
        用 mock 钉死拼接语义：按 ``depends_on`` 序逐上游出节，非直接上游不透传。
        """
        llm = FakeLLM(
            [
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                        contract_payload("c", ["a"]),
                        contract_payload("d", ["b", "c"]),
                    ]
                ),
                accept_text("a 通过"),
                accept_text("b 通过"),
                accept_text("c 通过"),
                accept_text("d 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_items": {"变更文件清单": "notes/a.md"}}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b",
                        "handoff_items": {"接口契约": "b_interface_v1"}}]],
                "c": [[{"success": True, "context_chars": 10, "summary": "完成 c",
                        "handoff_items": {"数据契约": "c_schema_v1"}}]],
                "d": [[{"success": True, "context_chars": 10, "summary": "完成 d"}]],
            }
        )

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.warnings, [])
        # 拓扑序串行派发：a 先行，b/c 依次就绪，d 最后汇合。
        self.assertEqual(self.creation_log, ["a", "b", "c", "d"])
        # d 同时收到两个直接上游的交接条目，按 depends_on 序 b → c 拼接。
        context_d = self.sessions["d"][0].run_calls[0]
        self.assertIn("来自上游阶段 b", context_d)
        self.assertIn("b_interface_v1", context_d)
        self.assertIn("来自上游阶段 c", context_d)
        self.assertIn("c_schema_v1", context_d)
        self.assertLess(
            context_d.index("来自上游阶段 b"),
            context_d.index("来自上游阶段 c"),
        )
        # 非直接上游 a 不递归透传到 d。
        self.assertNotIn("notes/a.md", context_d)

    def test_diamond_branch_failure_skips_join_but_not_sibling(self):
        """菱形分支失败传播：b 失败 → 汇合任务 d 跳过（未创建会话），兄弟 c 照常执行。"""
        llm = FakeLLM(
            [
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                        contract_payload("c", ["a"]),
                        contract_payload("d", ["b", "c"]),
                    ]
                ),
                accept_text("a 通过"),
                # b 失败：不产生把控评估。
                accept_text("c 通过"),
                # d 跳过：无会话、无评估。
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_items": {"变更文件清单": "notes/a.md"}}]],
                "b": [[{"success": False, "context_chars": 10,
                        "message": "循环未自然结束"}]],
                "c": [[{"success": True, "context_chars": 10, "summary": "完成 c",
                        "handoff_items": {"数据契约": "c_schema_v1"}}]],
                "d": [[{"success": True, "context_chars": 10, "summary": "完成 d"}]],
            }
        )

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "failed")
        # c 不受兄弟分支失败影响，照常创建会话并被把控接受；d 未创建会话。
        self.assertEqual(self.creation_log, ["a", "b", "c"])
        statuses = {record.task_id: record.status for record in result.task_results}
        self.assertEqual(
            statuses,
            {"a": "accepted", "b": "failed", "c": "accepted", "d": "skipped"},
        )
        # c 收到已接受上游 a 的注入。
        self.assertIn("notes/a.md", self.sessions["c"][0].run_calls[0])
        # 跳过原因点名未通过的上游。
        skipped = next(r for r in result.task_results if r.task_id == "d")
        self.assertIn("b", skipped.note)

    def test_missing_upstream_handoff_skipped_with_warning(self):
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("a 通过"),
                accept_text("b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                # a 成功但未落盘交接物（handoff_path 为空、文件缺失）。
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b",
                        "handoff_items": {"变更文件清单": "notes/b.md"}}]],
            }
        )

        result = self.make_orchestrator(llm, factory).run("示例目标")

        # B 仍正常派发完成，不因上游交接缺失而中断。
        self.assertEqual(result.mode, "completed")
        self.assertIn("b", self.sessions)
        self.assertEqual(self.sessions["b"][0].run_calls, [""])  # 注入退化为空串
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("上游 a", result.warnings[0])
        self.assertIn("交接物缺失", result.warnings[0])

    def test_invalid_upstream_handoff_json_skipped_with_warning(self):
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("a 通过"),
                accept_text("b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                # a 落盘的交接物文件不是合法 JSON（宽松容错路径）。
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_raw": "{ broken json"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(self.sessions["b"][0].run_calls, [""])
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("上游 a", result.warnings[0])
        self.assertIn("交接物缺失", result.warnings[0])

    # ---------- 补充边界 ----------

    def test_session_exception_marks_task_failed_without_interruption(self):
        llm = FakeLLM(
            [plan_payload([contract_payload("a"), contract_payload("b", ["a"])])]
        )

        def factory(contract):
            self.creation_log.append(contract.id)
            if contract.id == "a":
                return BoomSession(contract)
            raise AssertionError("下游任务不应被派发")

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "failed")
        record_a, record_b = result.task_results
        self.assertEqual(record_a.status, "failed")
        self.assertIn("RuntimeError", record_a.note)
        self.assertEqual(record_a.reports, [])
        self.assertEqual(record_b.status, "skipped")
        self.assertEqual(llm.responses, [])  # a 未产出简报，把控评估未发生

    def test_planner_llm_exception_yields_failed(self):
        llm = BoomLLM()
        factory = self.make_factory({})

        result = self.make_orchestrator(llm, factory).run("示例目标")

        self.assertEqual(result.mode, "failed")
        self.assertEqual(len(result.errors), 1)
        self.assertIn("规划", result.errors[0])
        self.assertEqual(self.creation_log, [])

    def test_session_factory_none_requires_tool_registry(self):
        with self.assertRaises(ValueError):
            TaskOrchestrator(llm=object())
        # 提供 tool_registry 时不抛错。
        TaskOrchestrator(llm=object(), tool_registry=object())

    def test_command_timeout_seconds_forwarded_to_task_session(self):
        """透传验证（T6b）：默认会话工厂构造 TaskSession 时带上 command_timeout_seconds。

        用 patch 替换模块内 TaskSession 符号捕获构造 kwargs；显式传值与缺省
        （120.0）各跑一遍单任务快乐路径，确认会话真的收到该值。
        """
        captured: list[dict] = []

        class RecordingTaskSession:
            """TaskSession 替身：记录构造 kwargs，run 返回成功报告（含落盘简报）。"""

            def __init__(self, contract, **kwargs) -> None:
                self.contract = contract
                self.kwargs = dict(kwargs)
                captured.append(self.kwargs)

            def run(self, *, handoff_context: str = "") -> TaskRunReport:
                return make_report(
                    self.contract.id,
                    success=True,
                    context_chars=100,
                    summary="完成阶段",
                    artifacts_dir=SCRATCH / "artifacts",
                )

        with patch("agent.task_orchestrator.TaskSession", RecordingTaskSession):
            explicit = TaskOrchestrator(
                llm=FakeLLM([plan_payload([contract_payload("a")]), accept_text()]),
                tool_registry=object(),
                workspace_root=str(SCRATCH),
                artifacts_dir="artifacts",
                command_timeout_seconds=45.5,
            )
            self.assertEqual(explicit.run("示例目标").mode, "completed")

            default = TaskOrchestrator(
                llm=FakeLLM([plan_payload([contract_payload("b")]), accept_text()]),
                tool_registry=object(),
                workspace_root=str(SCRATCH),
                artifacts_dir="artifacts",
            )
            self.assertEqual(default.run("示例目标二").mode, "completed")

        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["command_timeout_seconds"], 45.5)
        self.assertEqual(captured[1]["command_timeout_seconds"], 120.0)

    # ---------- 11. 进度落盘与恢复（§11） ----------

    def make_persistent_orchestrator(
        self,
        llm,
        factory,
        store: OrchestrationStateStore,
        *,
        orchestration_id: str = "",
        max_orchestrations: int = 20,
    ) -> TaskOrchestrator:
        """带进度落盘的编排器（state_path 指向测试 scratch 目录）。

        ``orchestration_id`` 非空时按 id 寻址那次编排（多编排语义下"恢复指定编排"）。
        """
        return TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(SCRATCH),
            artifacts_dir="artifacts",
            state_path=str(store.path),
            orchestration_id=orchestration_id,
            max_orchestrations=max_orchestrations,
        )

    def run_until_interrupt(self, store: OrchestrationStateStore) -> None:
        """跑 a→b，b 的会话一起跑就抛 KeyboardInterrupt（模拟进程中断）。"""
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
            ]
        )
        base_factory = self.make_factory(
            {
                "a": [
                    [
                        {
                            "success": True,
                            "context_chars": 100,
                            "summary": "完成阶段 a",
                            "handoff_items": {"变更文件清单": "notes/a.md"},
                        }
                    ]
                ]
            }
        )
        creation_log = self.creation_log
        sessions = self.sessions

        def factory(contract):
            if contract.id == "b":
                creation_log.append(contract.id)
                session = InterruptingSession(contract)
                sessions.setdefault("b", []).append(session)
                return session
            return base_factory(contract)

        orchestrator = self.make_persistent_orchestrator(llm, factory, store)
        with self.assertRaises(KeyboardInterrupt):
            orchestrator.run("示例目标")

    def test_state_file_records_plan_then_one_safe_point_per_task(self):
        """安全点顺序：计划定案先落一次，之后每完成一个任务落一次。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                accept_text("阶段 b 通过"),
            ]
        )
        base_factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成阶段 a",
                        "handoff_items": {"变更文件清单": "notes/a.md"}}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成阶段 b"}]],
            }
        )
        # 每建一个会话就读一次进度文件：会话 N 被创建时，前 N-1 个任务必须已落盘。
        snapshots = []

        def factory(contract):
            snapshots.append(store.load())
            return base_factory(contract)

        result = self.make_persistent_orchestrator(llm, factory, store).run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(len(snapshots), 2)
        self.assertEqual([c.id for c in snapshots[0].plan.contracts], ["a", "b"])
        self.assertEqual(snapshots[0].task_results, [])  # 计划安全点：还没有任务完成
        self.assertEqual(snapshots[0].mode, "running")
        self.assertEqual(
            [item["task_id"] for item in snapshots[1].task_results], ["a"]
        )  # b 开跑前 a 已落盘 = 安全点
        final = store.load()
        self.assertEqual(final.mode, "completed")
        self.assertEqual([item["task_id"] for item in final.task_results], ["a", "b"])
        self.assertIn("编排完成", final.user_message)
        # 多编排布局：索引文件 + 分片目录（`<stem>.d/`），外加会话产物目录。
        self.assertEqual(
            sorted(item.name for item in SCRATCH.iterdir()),
            ["artifacts", "state.d", "state.json"],
        )
        # 索引里登记的 id 与分片文件名一致（寻址靠的就是它）。
        entries = store.load_index().entries
        self.assertEqual([entry.orchestration_id for entry in entries], [final.orchestration_id])
        self.assertTrue(store.shard_path(final.orchestration_id).is_file())

    def test_state_persistence_is_disabled_without_state_path(self):
        """缺省 state_path=None 不落盘（库 / 测试口径：不产生任何副作用文件）。"""
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
        factory = self.make_factory({"a": [[{"success": True, "context_chars": 10}]]})

        orchestrator = self.make_orchestrator(llm, factory)

        self.assertEqual(orchestrator.run("示例目标").mode, "completed")
        self.assertIsNone(orchestrator._state_store)

    def test_interrupt_keeps_accepted_task_in_state(self):
        """中断只丢当前任务：已接受的任务留在进度里，mode 仍是 running。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")

        self.run_until_interrupt(store)

        state = store.load()
        self.assertEqual(state.mode, "running")
        self.assertEqual(state.goal, "示例目标")
        self.assertEqual([item["task_id"] for item in state.task_results], ["a"])
        self.assertEqual(state.task_results[0]["status"], "accepted")

    def test_resume_reuses_accepted_and_dispatches_remaining(self):
        """恢复：已接受任务不重跑、不重新规划，未完成任务照常派发并注入上游交接物。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        self.run_until_interrupt(store)
        self.creation_log.clear()

        # 恢复不重新规划 → 本次只应有把控评估调用；少一次都会被记入 calls 断言的差。
        llm = FakeLLM([accept_text("阶段 b 通过")])
        factory = self.make_factory(
            {"b": [[{"success": True, "context_chars": 10, "summary": "完成阶段 b"}]]}
        )

        result = self.make_persistent_orchestrator(llm, factory, store).run("", resume=True)

        self.assertEqual(result.mode, "completed")
        self.assertEqual(self.creation_log, ["b"])  # a 没被重跑
        self.assertEqual(len(llm.calls), 1)  # 只有把控评估（无规划调用）
        record_a, record_b = result.task_results
        self.assertEqual([record_a.task_id, record_b.task_id], ["a", "b"])
        self.assertEqual(record_a.status, "accepted")
        self.assertEqual(len(record_a.reports), 1)  # 复用的是上次那份报告
        self.assertEqual(record_b.status, "accepted")
        # 上游交接物照常注入（复用任务的报告携带 handoff_path）。
        self.assertIn("notes/a.md", self.sessions["b"][-1].run_calls[0])
        joined = "\n".join(result.warnings)
        self.assertIn("恢复编排", joined)
        self.assertIn("复用 1 个已完成任务", joined)
        # 复用任务仍在汇总里（不能因为"没重跑"就从报告里消失）。
        self.assertIn("[a] accepted", result.user_message)
        self.assertIn("完成阶段 b", result.user_message)

    def test_resume_rejects_different_goal(self):
        """目标不一致 → 拒绝恢复（防止把落盘进度接到另一个目标上）。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        self.run_until_interrupt(store)
        self.creation_log.clear()
        llm = FakeLLM([])  # 不该有任何 LLM 调用

        result = self.make_persistent_orchestrator(llm, self.make_factory({}), store).run(
            "另一个目标", resume=True
        )

        self.assertEqual(result.mode, "failed")
        self.assertEqual(result.plan, None)
        self.assertIn("另一个目标", result.errors[0])
        self.assertIn("拒绝恢复", result.errors[0])
        self.assertEqual(self.creation_log, [])
        self.assertEqual(llm.calls, [])

    def test_resume_without_progress_file_fails(self):
        """没有进度文件 → failed 并说明原因，绝不静默改成"新起一次"。"""
        store = OrchestrationStateStore(SCRATCH / "missing.json")
        llm = FakeLLM([])

        result = self.make_persistent_orchestrator(llm, self.make_factory({}), store).run(
            "", resume=True
        )

        self.assertEqual(result.mode, "failed")
        self.assertIn("没有可恢复的编排进度", result.user_message)
        self.assertEqual(self.creation_log, [])
        self.assertEqual(llm.calls, [])

    def test_resume_without_state_path_reports_disabled(self):
        """未配置 task.state_path（不落盘）→ 恢复给明确原因，不抛异常。"""
        orchestrator = self.make_orchestrator(FakeLLM([]), self.make_factory({}))

        result = orchestrator.run("", resume=True)

        self.assertEqual(result.mode, "failed")
        self.assertIn("落盘未启用", result.user_message)
        self.assertEqual(self.creation_log, [])

    def test_resume_when_everything_accepted_creates_no_session(self):
        """按 id 恢复一次已全部接受的编排 → 幂等：零会话、零 LLM 调用，仍报 completed。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text("阶段 a 通过")])
        factory = self.make_factory(
            {"a": [[{"success": True, "context_chars": 10, "summary": "完成阶段 a"}]]}
        )
        first = self.make_persistent_orchestrator(llm, factory, store).run("示例目标")
        self.assertEqual(first.mode, "completed")
        self.assertTrue(first.orchestration_id)
        self.creation_log.clear()

        resume_llm = FakeLLM([])
        result = self.make_persistent_orchestrator(
            resume_llm,
            self.make_factory({}),
            store,
            orchestration_id=first.orchestration_id,
        ).run("", resume=True)

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.orchestration_id, first.orchestration_id)
        self.assertEqual(self.creation_log, [])
        self.assertEqual(resume_llm.calls, [])
        self.assertEqual([record.task_id for record in result.task_results], ["a"])
        self.assertTrue(any("无需恢复" in item for item in result.warnings))

    def test_prune_keeps_only_newest_orchestrations(self):
        """每次编排终态后按 max_orchestrations 淘汰最旧（并保护本次的 id）。"""

        def run_once(goal: str, store: OrchestrationStateStore) -> str:
            llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
            factory = self.make_factory({"a": [[{"success": True, "context_chars": 10}]]})
            result = self.make_persistent_orchestrator(
                llm, factory, store, max_orchestrations=1
            ).run(goal)
            self.assertEqual(result.mode, "completed")
            return result.orchestration_id

        store = OrchestrationStateStore(SCRATCH / "state.json")
        first = run_once("第一次", store)
        second = run_once("第二次", store)

        self.assertNotEqual(first, second)
        self.assertEqual(
            [entry.orchestration_id for entry in store.load_index().entries], [second]
        )
        # 被淘汰的编排连分片一起删掉（不留孤儿，否则下次读取会被自愈捡回来）。
        self.assertFalse(store.shard_path(first).is_file())
        self.assertTrue(store.shard_path(second).is_file())

    def test_prune_zero_disables_retention(self):
        """max_orchestrations=0 = 不限：两次编排都留在索引里。"""

        def run_once(goal: str, store: OrchestrationStateStore) -> str:
            llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
            factory = self.make_factory({"a": [[{"success": True, "context_chars": 10}]]})
            return self.make_persistent_orchestrator(
                llm, factory, store, max_orchestrations=0
            ).run(goal).orchestration_id

        store = OrchestrationStateStore(SCRATCH / "state.json")
        ids = {run_once("第一次", store), run_once("第二次", store)}

        self.assertEqual(
            {entry.orchestration_id for entry in store.load_index().entries}, ids
        )

    def test_resume_without_id_picks_latest_resumable(self):
        """未给 id 时取**最近一次可续跑**的编排：已全部接受的那些不算。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text("阶段 a 通过")])
        factory = self.make_factory(
            {"a": [[{"success": True, "context_chars": 10, "summary": "完成阶段 a"}]]}
        )
        done = self.make_persistent_orchestrator(llm, factory, store).run("先做完一次")
        self.assertEqual(done.mode, "completed")

        # 没有任何可续跑的编排 → 明确失败，且文案区分于"完全没有进度"。
        result = self.make_persistent_orchestrator(
            FakeLLM([]), self.make_factory({}), store
        ).run("", resume=True)
        self.assertEqual(result.mode, "failed")
        self.assertIn("没有可续跑的编排进度", result.user_message)
        self.assertNotIn("不存在、不可读或格式不符", result.user_message)

    def test_resume_redispatches_failed_and_skipped_tasks(self):
        """上次 failed / skipped 的任务不属于安全点：恢复时重新派发。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        llm = FakeLLM([plan_payload([contract_payload("a"), contract_payload("b", ["a"])])])
        factory = self.make_factory({"a": [[{"success": False, "message": "工具循环崩溃"}]]})
        first = self.make_persistent_orchestrator(llm, factory, store).run("示例目标")
        self.assertEqual([record.status for record in first.task_results], ["failed", "skipped"])
        self.creation_log.clear()

        retry_llm = FakeLLM([accept_text("阶段 a 通过"), accept_text("阶段 b 通过")])
        retry_factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "这次完成阶段 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成阶段 b"}]],
            }
        )

        result = self.make_persistent_orchestrator(retry_llm, retry_factory, store).run(
            "", resume=True
        )

        self.assertEqual(result.mode, "completed")
        self.assertEqual(self.creation_log, ["a", "b"])
        self.assertEqual([record.status for record in result.task_results], ["accepted", "accepted"])
        joined = "\n".join(result.warnings)
        self.assertIn("a（上次 failed）", joined)
        self.assertIn("b（上次 skipped）", joined)

    def test_persist_failure_degrades_to_warning(self):
        """落盘失败（父路径是文件）只记一条告警，不打断编排。"""
        blocker = SCRATCH / "blocker"
        blocker.write_text("不是目录", encoding="utf-8")
        store = OrchestrationStateStore(blocker / "state.json")
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
        factory = self.make_factory(
            {"a": [[{"success": True, "context_chars": 10, "summary": "完成阶段 a"}]]}
        )

        result = self.make_persistent_orchestrator(llm, factory, store).run("示例目标")

        self.assertEqual(result.mode, "completed")
        failures = [item for item in result.warnings if "落盘失败" in item]
        self.assertEqual(len(failures), 1)  # 每个安全点都会失败，但同一条只记一次
        self.assertIn("无法恢复", failures[0])

    # ---------- 12. 进度观测（progress_sink） ----------

    def test_progress_sink_receives_orchestration_phase_events(self):
        """粗粒度编排阶段：规划 → 逐任务派发 / 结局 → 简报把控，全走同一个 sink。"""
        sink = RecordingProgress()
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                accept_text("阶段 b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成阶段 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成阶段 b"}]],
            }
        )
        orchestrator = TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(SCRATCH),
            artifacts_dir="artifacts",
            progress_sink=sink,
        )

        self.assertEqual(orchestrator.run("示例目标").mode, "completed")

        messages = [event.message for event in sink.events]
        self.assertEqual({event.stage for event in sink.events}, {"task"})  # 统一阶段名
        self.assertIn("正在规划：把目标拆解为宏观阶段计划。", messages)
        self.assertIn("规划完成：2 个阶段（a → b）。", messages)
        self.assertIn("派发任务 a：阶段 a", messages)
        self.assertIn("任务 a 完成（已通过计划层把控）。", messages)
        self.assertIn("正在把控任务 a 的完成简报（仅凭简报判断是否偏离契约）。", messages)
        self.assertIn("派发任务 b：阶段 b", messages)
        self.assertIn("任务 b 完成（已通过计划层把控）。", messages)
        # 顺序有意义：派发在前、结局在后（CLI / GUI 靠它表达"正在跑哪个任务"）。
        done_a = messages.index("任务 a 完成（已通过计划层把控）。")
        self.assertLess(messages.index("派发任务 a：阶段 a"), done_a)
        self.assertLess(done_a, messages.index("派发任务 b：阶段 b"))
        # 结构化 detail 供前端分组（task_id / status）。
        task_events = [event for event in sink.events if event.detail.get("task_id")]
        self.assertEqual({event.detail["task_id"] for event in task_events}, {"a", "b"})
        self.assertIn("accepted", [event.detail.get("status") for event in task_events])

    def test_progress_sink_reports_failure_and_skip(self):
        """失败 / 跳过也要有进度行（否则长任务卡住时看不出卡在哪）。"""
        sink = RecordingProgress()
        llm = FakeLLM([plan_payload([contract_payload("a"), contract_payload("b", ["a"])])])
        factory = self.make_factory(
            {"a": [[{"success": False, "message": "工具循环崩溃"}]]}
        )
        orchestrator = TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(SCRATCH),
            artifacts_dir="artifacts",
            progress_sink=sink,
        )

        self.assertEqual(orchestrator.run("示例目标").mode, "failed")

        messages = [event.message for event in sink.events]
        self.assertTrue(any(item.startswith("任务 a 失败：") for item in messages))
        self.assertTrue(any(item.startswith("任务 b 被跳过：") for item in messages))

    def test_progress_sink_reports_resume_lines(self):
        """恢复运行：复用与继续派发都要可见（复用任务不算"什么都没发生"）。"""
        store = OrchestrationStateStore(SCRATCH / "state.json")
        self.run_until_interrupt(store)
        sink = RecordingProgress()
        llm = FakeLLM([accept_text("阶段 b 通过")])
        factory = self.make_factory(
            {"b": [[{"success": True, "context_chars": 10, "summary": "完成阶段 b"}]]}
        )
        orchestrator = TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(SCRATCH),
            artifacts_dir="artifacts",
            state_path=str(store.path),
            progress_sink=sink,
        )

        self.assertEqual(orchestrator.run("", resume=True).mode, "completed")

        messages = [event.message for event in sink.events]
        self.assertIn("恢复编排：复用 1 个已完成任务，继续派发 1 个未完成任务（b）。", messages)
        self.assertIn("复用已完成任务 a（accepted），不重跑。", messages)
        self.assertIn("派发任务 b：阶段 b", messages)

    def test_progress_sink_routed_into_task_session_event_sink(self):
        """细粒度工具循环进度：编排器把 ProgressBackfill 作为 event_sink 交给会话。"""
        sink = RecordingProgress()

        captured, _ = self.capture_default_session_kwargs(progress_sink=sink)

        event_sink = captured[0]["event_sink"]
        self.assertIsNotNone(event_sink)
        # 编排阶段事件与循环事件共用同一个 sink：这里只看喂进去的那一条。
        before = len(sink.events)
        event_sink(
            LoopEvent(
                kind=EVENT_TOOL_START,
                step=3,
                payload={"tool_name": "file_read", "tool_call_id": "call-1"},
            )
        )
        # 每条 tool_start / tool_end 现在产生两条进度事件：人类可读进度行
        # （stage=tool，CLI 照旧打印）+ message 空载的结构化事件
        # （stage=tool_call_start，供 GUI 工具卡片取真实参数 / 结果）。
        self.assertEqual(len(sink.events), before + 2)
        human_line = sink.events[-2]
        structured = sink.events[-1]
        self.assertEqual(human_line.stage, "tool")  # 循环事件转成进度（不是编排阶段名）
        self.assertIn("file_read", human_line.message)
        self.assertEqual(human_line.detail["step"], 3)
        self.assertEqual(structured.stage, "tool_call_start")
        self.assertEqual(structured.message, "")

    def test_without_progress_sink_session_event_sink_is_none(self):
        """不注入 sink → 会话 event_sink 为 None（与 TaskSession 缺省一致，行为不变）。"""
        captured, _ = self.capture_default_session_kwargs()

        self.assertIsNone(captured[0]["event_sink"])

    def test_progress_sink_absent_keeps_orchestrator_fields_none(self):
        orchestrator = self.make_orchestrator(FakeLLM([]), self.make_factory({}))

        self.assertIsNone(orchestrator._progress_sink)
        self.assertIsNone(orchestrator._event_sink)

    # ---------- P0 权限门禁接线 / P1 环境事实 ----------

    def capture_default_session_kwargs(self, **orchestrator_kwargs):
        """跑单任务快乐路径，返回（默认会话工厂构造 TaskSession 的 kwargs 列表, llm）。

        与 ``test_command_timeout_seconds_forwarded_to_task_session`` 同一手法：
        patch 模块内 ``TaskSession`` 符号捕获构造 kwargs，验证"接线是否真的到达
        会话"。``tool_registry`` 缺省用占位对象（仅验证透传时不需要真注册表）。
        """
        captured: list[dict] = []
        registry = orchestrator_kwargs.pop("tool_registry", object())

        class RecordingTaskSession:
            def __init__(self, contract, **kwargs) -> None:
                self.contract = contract
                captured.append(dict(kwargs))

            def run(self, *, handoff_context: str = "") -> TaskRunReport:
                return make_report(
                    self.contract.id,
                    success=True,
                    context_chars=100,
                    summary="完成阶段",
                    artifacts_dir=SCRATCH / "artifacts",
                )

        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
        with patch("agent.task_orchestrator.TaskSession", RecordingTaskSession):
            orchestrator = TaskOrchestrator(
                llm=llm,
                tool_registry=registry,
                workspace_root=str(SCRATCH),
                artifacts_dir="artifacts",
                **orchestrator_kwargs,
            )
            self.assertEqual(orchestrator.run("示例目标").mode, "completed")
        return captured, llm

    def test_permission_policy_is_wrapped_into_gate_forwarded_to_session(self):
        """给了策略 → 编排器自己包成 PolicyPermissionGate 并透传给任务会话。

        这是 P0 缺口的正面回归：修复前 ``main()`` 构造的 ``ToolPermissionPolicy``
        从未传进 ``/task`` 路径，任务会话只能拿 ``TaskSession`` 的保守缺省门禁。
        """
        policy = RecordingPolicy()

        captured, _ = self.capture_default_session_kwargs(permission_policy=policy)

        gate = captured[0]["permission_gate"]
        self.assertIsInstance(gate, PolicyPermissionGate)
        # 包装不是摆设：判定真的落到注入策略上，三态原样搬运。
        decision = gate.decide(ToolCall(tool_name="file_write", arguments={}))
        self.assertEqual(policy.calls, ["file_write"])
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "禁止该工具")

    def test_production_like_policy_unblocks_write_tools(self):
        """生产口径策略（放开 local_write）→ 任务会话的门禁放行写类工具。

        与上一例互补：上一例只证明"委托发生了"，本例证明"委托的是能放行的策略"
        ——即修复后执行 agent 真的能写文件（用真注册表的 file_write 判定）。
        """
        policy = ToolPermissionPolicy(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only", "local_write"],
                auto_allow_tools=[],
                auto_deny_tools=[],
                require_confirmation_tools=[],
            )
        )

        captured, _ = self.capture_default_session_kwargs(
            permission_policy=policy, tool_registry=build_default_registry()
        )

        gate = captured[0]["permission_gate"]
        self.assertTrue(gate.decide(ToolCall(tool_name="file_write", arguments={})).allowed)

    def test_explicit_gate_wins_over_policy(self):
        """显式 gate 优先：已是 Port 对象时不再包装，原样透传（策略被忽略）。"""
        gate = AllowAllPermissionGate()
        policy = RecordingPolicy()

        captured, _ = self.capture_default_session_kwargs(
            permission_gate=gate, permission_policy=policy
        )

        self.assertIs(captured[0]["permission_gate"], gate)
        self.assertEqual(policy.calls, [])

    def test_no_permission_wiring_forwards_none(self):
        """两者都不给 → 透传 None，任务会话退回保守缺省门禁。

        断言 None（而不是断言"放行"）：缺省必须是安全侧——出问题的是生产入口
        "没接线"，不是缺省值本身，故这里锁住"不会静默变成全放行"。
        """
        captured, _ = self.capture_default_session_kwargs()

        self.assertIsNone(captured[0]["permission_gate"])

    def test_planner_env_facts_reach_planner_system_prompt(self):
        """planner_env_facts → 规划调用的 system 末尾（P1 环境事实注入）。"""
        captured, llm = self.capture_default_session_kwargs(
            planner_env_facts=["- 事实行一", "- 事实行二"]
        )

        self.assertEqual(len(captured), 1)
        system = llm.calls[0][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("# 本机运行环境（事实）", system["content"])
        self.assertIn("- 事实行一", system["content"])
        self.assertIn("- 事实行二", system["content"])

    def test_planner_without_env_facts_keeps_prompt_byte_identical(self):
        """缺省不注入 → 规划 system 与提示词文件字节一致（既有契约不变）。"""
        prompt_text = (
            pathlib.Path(__file__).resolve().parent.parent
            / "prompt"
            / "task_plan_macro.prompt"
        ).read_text(encoding="utf-8")

        _, llm = self.capture_default_session_kwargs()

        self.assertEqual(llm.calls[0][0]["content"], prompt_text)

    def test_eval_verdict_dataclass_shape(self):
        verdict = EvalVerdict(verdict="rework", correction="c", reason="r")
        self.assertEqual((verdict.verdict, verdict.correction, verdict.reason), ("rework", "c", "r"))
        self.assertEqual(EvalVerdict(verdict="accept").correction, "")
        self.assertEqual(EvalVerdict(verdict="accept").reason, "")
    def test_plan_editing_disabled_no_change(self):
        """开关关闭 → 行为与未启用时完全一致：计划不变，且不多发任何 LLM 调用。"""
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                accept_text("阶段 b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory)
        # 默认关闭（生产路径不传该参数时的真实形态）。
        self.assertFalse(orchestrator._allow_plan_editing)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual([c.id for c in result.plan.contracts], ["a", "b"])
        # 没有任何编辑调用：规划 1 次 + 把控 2 次，且假 LLM 队列恰好被消费完。
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(len(llm.responses), 0)

    def test_plan_editing_add_contract_dispatched(self):
        """一个 add_contract 的 op → 新增阶段真的被派发执行（用 creation_log 断言）。"""
        add_extra = json.dumps(
            {"ops": [{"op": "add_contract", "contract": contract_payload("extra")}]},
            ensure_ascii=False,
        )
        noop = json.dumps({"ops": []}, ensure_ascii=False)
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                add_extra,
                accept_text("阶段 b 通过"),
                noop,
                accept_text("阶段 extra 通过"),
                noop,
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
                "extra": [[{"success": True, "context_chars": 10, "summary": "完成 extra"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory, plan_editing_enabled=True)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        # 新阶段真的被创建了会话并执行（编辑生效且游标重排后继续调度）。
        self.assertEqual(self.creation_log, ["a", "b", "extra"])
        self.assertEqual(result.task_results[-1].task_id, "extra")
        self.assertEqual(result.task_results[-1].status, "accepted")

    def test_plan_editing_add_dependency_cycle_rejected(self):
        """一个会造成环的 add_dependency op → 被跳过，最终 plan 仍满足 validate_plan().ok。"""
        # 初始 a → b → c；让 b 再依赖 c 会构成 b→c→b 的环。b/c 尚未接受、未被冻结，
        # 所以这条 op 是被"成环校验"本身拒掉的（而不是搭了 frozen 的便车）。
        cycle_op = json.dumps(
            {"ops": [{"op": "add_dependency", "src_id": "b", "dst_id": "c"}]},
            ensure_ascii=False,
        )
        noop = json.dumps({"ops": []}, ensure_ascii=False)
        llm = FakeLLM(
            [
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                        contract_payload("c", ["b"]),
                    ]
                ),
                accept_text("阶段 a 通过"),
                cycle_op,
                accept_text("阶段 b 通过"),
                noop,
                accept_text("阶段 c 通过"),
                noop,
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
                "c": [[{"success": True, "context_chars": 10, "summary": "完成 c"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory, plan_editing_enabled=True)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        # 依赖原样：成环的那条边没有进来。
        deps = {c.id: list(c.depends_on) for c in result.plan.contracts}
        self.assertEqual(deps, {"a": [], "b": ["a"], "c": ["b"]})
        self.assertTrue(validate_plan(result.plan).ok)
        self.assertEqual(self.creation_log, ["a", "b", "c"])

    def test_plan_editing_edit_frozen_contract_rejected(self):
        """针对已接受（frozen）阶段的删 / 解冻 / 改依赖 op 全被拒，它仍在 plan 里。"""
        attack = json.dumps(
            {
                "ops": [
                    {"op": "remove_contract", "contract_id": "a"},
                    {"op": "set_frozen", "contract_id": "a", "frozen": False},
                    {"op": "add_dependency", "src_id": "a", "dst_id": "b"},
                ]
            },
            ensure_ascii=False,
        )
        noop = json.dumps({"ops": []}, ensure_ascii=False)
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                attack,
                accept_text("阶段 b 通过"),
                noop,
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a",
                        "handoff_items": {"变更文件清单": "notes/a.md 已写入",
                                          "测试结论": "a 验收通过"}}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory, plan_editing_enabled=True)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        # 三条 op 全部被拒：计划结构原样，且刚接受的 a 确实被自动冻结了。
        self.assertEqual([c.id for c in result.plan.contracts], ["a", "b"])
        frozen_flags = {c.id: c.frozen for c in result.plan.contracts}
        self.assertEqual(frozen_flags, {"a": True, "b": True})
        deps = {c.id: list(c.depends_on) for c in result.plan.contracts}
        self.assertEqual(deps, {"a": [], "b": ["a"]})
        # 已接受的工作没有被丢掉：b 照常拿到 a 的交接物（删掉 a 会让这里变成空注入）。
        context_b = self.sessions["b"][0].run_calls[0]
        self.assertIn("来自上游阶段 a", context_b)
        self.assertIn("notes/a.md 已写入", context_b)

    def test_plan_editing_result_plan_matches_executed(self):
        """编辑后的计划要到达 result.plan：对外呈现与实际执行完全一致。"""
        add_extra = json.dumps(
            {"ops": [{"op": "add_contract", "contract": contract_payload("extra")}]},
            ensure_ascii=False,
        )
        noop = json.dumps({"ops": []}, ensure_ascii=False)
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                add_extra,
                accept_text("阶段 b 通过"),
                noop,
                accept_text("阶段 extra 通过"),
                noop,
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
                "extra": [[{"success": True, "context_chars": 10, "summary": "完成 extra"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory, plan_editing_enabled=True)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        # result.plan 必须包含编辑新增的阶段（实跑集合与对外计划一致）。
        self.assertEqual([c.id for c in result.plan.contracts], ["a", "b", "extra"])
        self.assertEqual(
            sorted(c.id for c in result.plan.contracts),
            sorted(self.creation_log),
        )

    def test_plan_editing_keeps_one_safe_point_per_task(self):
        """编辑态下 §11「每任务一个安全点」仍成立：每轮都落盘，没有一轮被编辑跳过。"""
        noop = json.dumps({"ops": []}, ensure_ascii=False)
        llm = FakeLLM(
            [
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                noop,
                accept_text("阶段 b 通过"),
                noop,
            ]
        )
        factory = self.make_factory(
            {
                "a": [[{"success": True, "context_chars": 10, "summary": "完成 a"}]],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )
        orchestrator = self.make_orchestrator(llm, factory, plan_editing_enabled=True)
        captured: list[tuple[list[str], int]] = []
        original_persist = orchestrator._persist

        def spy(**kwargs):
            captured.append(
                ([c.id for c in kwargs["plan"].contracts], len(kwargs["records"]))
            )
            return original_persist(**kwargs)

        orchestrator._persist = spy

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        # 安全点 0（0 条记录）→ 每任务一条 → 终态：共 4 次，编辑轮没有偷走安全点。
        self.assertEqual(
            captured,
            [(["a", "b"], 0), (["a", "b"], 1), (["a", "b"], 2), (["a", "b"], 2)],
        )

    # ---------- 先调研再规划（探索式编排） ----------

    @staticmethod
    def _rejection_with_research(
        reason: str = "缺少仓库现状事实", research_goal: str = "调研仓库现有模块结构"
    ) -> str:
        return json.dumps(
            {"admissible": False, "reason": reason, "research_goal": research_goal},
            ensure_ascii=False,
        )

    def test_research_then_replan_happy_path(self):
        """拒绝但带 research_goal 且开关开 → 先派调研探针，读回结论后重新规划并完成。"""
        llm = FakeLLM(
            [
                self._rejection_with_research(),
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
                accept_text("阶段 a 通过"),
                accept_text("阶段 b 通过"),
            ]
        )
        factory = self.make_factory(
            {
                "__research__": [
                    [
                        {
                            "success": True,
                            "context_chars": 50,
                            "summary": "仓库现有模块清单已梳理（调研结论）",
                            "handoff_items": {
                                "调研结论与事实清单": "现有单一入口脚本",
                                "对原目标规划的建议": "先拆核心模块",
                            },
                        }
                    ]
                ],
                "a": [
                    [
                        {
                            "success": True,
                            "context_chars": 10,
                            "summary": "完成 a",
                            "handoff_items": {
                                "变更文件清单": "a 已写入",
                                "测试结论": "a 通过",
                            },
                        }
                    ]
                ],
                "b": [[{"success": True, "context_chars": 10, "summary": "完成 b"}]],
            }
        )
        orchestrator = self.make_orchestrator(
            llm, factory, research_then_replan_enabled=True
        )

        result = orchestrator.run("重构仓库 CLI")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        # 调研探针先于计划任务创建；探针不进 task_results。
        self.assertEqual(self.creation_log, ["__research__", "a", "b"])
        self.assertEqual(
            [record.task_id for record in result.task_results], ["a", "b"]
        )
        # 计划来自重新规划（第二次规划调用产出）。
        self.assertEqual([c.id for c in result.plan.contracts], ["a", "b"])
        # 目标仍记用户原始目标（续跑匹配不受影响）。
        self.assertEqual(result.goal, "重构仓库 CLI")
        # 重新规划的 user 内容：原目标 + 调研前置知识（简报摘要与交接条目都在）。
        replan_user = llm.calls[1][1]["content"]
        self.assertIn("重构仓库 CLI", replan_user)
        self.assertIn("[调研前置知识]", replan_user)
        self.assertIn("仓库现有模块清单已梳理（调研结论）", replan_user)
        self.assertIn("现有单一入口脚本", replan_user)
        # LLM 调用面：2 次规划（拒绝 + 重规划）+ 2 次把控，恰好消费完。
        self.assertEqual(len(llm.calls), 4)
        self.assertEqual(len(llm.responses), 0)

    def test_research_then_replan_disabled_rejects_without_research(self):
        """开关关 → 携带 research_goal 的拒绝照常透传，零会话（v1 契约不变）。"""
        llm = FakeLLM([self._rejection_with_research()])
        factory = self.make_factory({})
        orchestrator = self.make_orchestrator(llm, factory)

        self.assertFalse(orchestrator._research_then_replan_enabled)
        result = orchestrator.run("重构仓库 CLI")

        self.assertEqual(result.mode, "rejected")
        self.assertEqual(result.rejection_reason, "缺少仓库现状事实")
        self.assertEqual(result.warnings, [])
        self.assertEqual(self.creation_log, [])
        self.assertEqual(len(llm.calls), 1)

    def test_research_then_replan_without_research_goal_rejects(self):
        """开关开但拒绝未附带 research_goal → 不凭空编造调研目标，照常拒绝。"""
        llm = FakeLLM(
            [
                json.dumps(
                    {"admissible": False, "reason": "目标偏探索"}, ensure_ascii=False
                )
            ]
        )
        factory = self.make_factory({})
        orchestrator = self.make_orchestrator(
            llm, factory, research_then_replan_enabled=True
        )

        result = orchestrator.run("随便探索一下这个仓库")

        self.assertEqual(result.mode, "rejected")
        self.assertEqual(result.rejection_reason, "目标偏探索")
        self.assertEqual(self.creation_log, [])
        self.assertEqual(len(llm.calls), 1)

    def test_research_session_failure_falls_back_to_rejection(self):
        """调研探针未正常完成 → 回落为原拒绝（mode=rejected、原原因、带告警）。"""
        llm = FakeLLM([self._rejection_with_research()])
        factory = self.make_factory(
            {"__research__": [[{"success": False, "message": "调研步数耗尽"}]]}
        )
        orchestrator = self.make_orchestrator(
            llm, factory, research_then_replan_enabled=True
        )

        result = orchestrator.run("重构仓库 CLI")

        self.assertEqual(result.mode, "rejected")
        self.assertEqual(result.rejection_reason, "缺少仓库现状事实")
        self.assertEqual(self.creation_log, ["__research__"])
        self.assertTrue(any("未正常完成" in w for w in result.warnings))
        # 只有一次规划调用：重规划没有发生。
        self.assertEqual(len(llm.calls), 1)

    def test_replan_failure_falls_back_to_rejection(self):
        """调研成功但重规划又被拒 → 回落为原拒绝，不做调研↔重规划循环。"""
        second_rejection = json.dumps(
            {"admissible": False, "reason": "调研后仍不可规划"}, ensure_ascii=False
        )
        llm = FakeLLM([self._rejection_with_research(), second_rejection])
        factory = self.make_factory(
            {
                "__research__": [
                    [
                        {
                            "success": True,
                            "context_chars": 50,
                            "summary": "调研结论摘要",
                            "handoff_items": {"调研结论与事实清单": "事实"},
                        }
                    ]
                ]
            }
        )
        orchestrator = self.make_orchestrator(
            llm, factory, research_then_replan_enabled=True
        )

        result = orchestrator.run("重构仓库 CLI")

        self.assertEqual(result.mode, "rejected")
        # 原因保持第一次的（用户看到的仍是原始拒绝理由 + 调研未成的告警）。
        self.assertEqual(result.rejection_reason, "缺少仓库现状事实")
        self.assertEqual(self.creation_log, ["__research__"])
        self.assertTrue(any("重新规划" in w for w in result.warnings))
        self.assertEqual(len(llm.calls), 2)


@unittest.skipUnless(shutil.which("git"), "需要 git 才能建临时工作区仓库")
class WorkspaceWatchTest(unittest.TestCase):
    """C 类第 3 层：任务执行窗口内出现"声明产物之外的改动"要被记为未归因并告警。

    这些用例必须跑在**真 git 仓库**里：本仓库把 `data/` 整个 ignore 了，而其它测试的
    临时工作区都在它下面 → 检测在别处是天然空转的（那本身也是一条要记住的边界）。

    **刻意不继承** `OrchestratorTestCase`：那个类里装着本文件全部用例（48 条），继承
    会把它们连带跑一遍、并在"工作区是真 git 仓库"的环境下大面积误报。
    """

    ORCHESTRATION_ID = "orch-watch-0001"

    def setUp(self) -> None:
        force_rmtree(SCRATCH)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.workspace = SCRATCH / "gitws"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._git("init", "-q")
        (self.workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
        self._git("add", ".")
        self._git(
            "-c", "user.email=test@example.com", "-c", "user.name=test",
            "commit", "-qm", "init",
        )
        # 产物命名空间与编排 id 挂钩（注入 id 后才能预先算出它，从而验证"自己人不告警自己人"）。
        self.artifacts = self.workspace / "artifacts" / self.ORCHESTRATION_ID

    def tearDown(self) -> None:
        # 临时仓库里有 git 的只读对象文件：必须用 force_rmtree，否则残留会污染下一个用例
        # （实测：残留的 gitws 让 OrchestratorTestCase 的目录清单断言多出一项）。
        force_rmtree(SCRATCH)

    def _git(self, *args: str) -> None:
        completed = subprocess.run(
            ["git", "-C", str(self.workspace), *args], capture_output=True, check=False
        )
        if completed.returncode != 0:
            raise AssertionError(
                f"git {' '.join(args)} 失败：{completed.stderr.decode('utf-8', 'replace')}"
            )

    def make_watching_orchestrator(
        self, llm, writes: dict[str, str], *, declared: list[str] | None = None,
        watch: bool = True,
    ) -> TaskOrchestrator:
        """工作区 = 真 git 仓库；会话在 run 期间写下 ``writes`` 里的文件。"""

        def factory(contract):
            return WritingSession(contract, writes, self.artifacts)

        return TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(self.workspace),
            artifacts_dir="artifacts",
            orchestration_id=self.ORCHESTRATION_ID,
            workspace_watch=watch,
        )

    def test_extra_workspace_write_is_recorded_and_warned(self):
        """窗口内的额外改动 → 记进记录 + 告警 + 写进 note；但**不阻断**（编排照常完成）。"""
        llm = FakeLLM(
            [plan_payload([contract_payload("a")]), accept_text("阶段 a 通过")]
        )
        orchestrator = self.make_watching_orchestrator(
            llm, {str(self.workspace / "helper.py"): "y = 2\n"}
        )

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")  # 只提示不阻断
        record = result.task_results[0]
        self.assertEqual(record.unattributed_changes, ["helper.py"])
        self.assertTrue(
            any("未归因" in warning for warning in result.warnings),
            f"未告警：{result.warnings}",
        )
        self.assertIn("helper.py", record.note)
        self.assertIn("无法归因", record.note)
        self.assertIn("不属于本阶段声明产物", record.note)

    def test_declared_artifacts_and_bookkeeping_are_exempt(self):
        """声明产物与编排自身账目（产物命名空间）都不算未归因——否则每次任务都告警。"""
        llm = FakeLLM(
            [plan_payload([contract_payload("a", artifacts=["app/db.py"])]), accept_text()]
        )
        # 会话写的是声明内的产物，外加 make_report 落盘的简报 / 交接物（都在命名空间里）。
        self.artifacts.mkdir(parents=True, exist_ok=True)
        orchestrator = self.make_watching_orchestrator(
            llm, {str(self.workspace / "app" / "db.py"): "conn = 1\n"}
        )

        result = orchestrator.run("示例目标")

        record = result.task_results[0]
        self.assertEqual(record.unattributed_changes, [])
        self.assertEqual(result.warnings, [])
        self.assertNotIn("未归因", record.note)

    def test_watch_can_be_switched_off(self):
        """开关关闭 → `unattributed_changes` 为 None（= 未检测，与"检测过且干净"不同）。"""
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])
        orchestrator = self.make_watching_orchestrator(
            llm, {str(self.workspace / "helper.py"): "y = 2\n"}, watch=False
        )

        result = orchestrator.run("示例目标")

        self.assertIsNone(result.task_results[0].unattributed_changes)
        self.assertEqual(result.warnings, [])

    def test_head_move_is_reported_as_unreliable_detection(self):
        """窗口内有人提交 → 前后比较失去参照：单独告警"检测不可靠"，不当作外部改动。"""
        llm = FakeLLM([plan_payload([contract_payload("a")]), accept_text()])

        def factory(contract):
            session = WritingSession(contract, {}, self.artifacts)
            original = session.run  # 先抓住原方法：直接调 session.run 会调到自己（无限递归）

            def run(*, handoff_context: str = "") -> TaskRunReport:
                report = original(handoff_context=handoff_context)
                (self.workspace / "committed.py").write_text("c = 1\n", encoding="utf-8")
                self._git("add", "committed.py")
                self._git(
                    "-c", "user.email=test@example.com", "-c", "user.name=test",
                    "commit", "-qm", "during task",
                )
                return report

            session.run = run  # type: ignore[method-assign]
            return session

        orchestrator = TaskOrchestrator(
            llm=llm,
            session_factory=factory,
            workspace_root=str(self.workspace),
            artifacts_dir="artifacts",
            orchestration_id=self.ORCHESTRATION_ID,
        )
        result = orchestrator.run("示例目标")

        record = result.task_results[0]
        self.assertEqual(record.unattributed_changes, [])
        self.assertTrue(
            any("HEAD" in warning and "不可靠" in warning for warning in result.warnings),
            f"未报告基线漂移：{result.warnings}",
        )    # ---------- 计划编辑功能测试 ----------




if __name__ == "__main__":
    unittest.main()
