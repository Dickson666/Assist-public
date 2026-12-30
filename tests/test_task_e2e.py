"""任务编排集成端到端测试（M3 T7 收官，AGENTS.md）。

与 T2–T6 各模块定向测试互补：这里走**真实组装链路**——TaskOrchestrator 默认
会话工厂 → 真 TaskSession → 真 LoopEngine → 真 run_verify（子进程跑验收命令）
→ 真 HandoffGenerator 落盘；唯一替身是 LLM 与工具执行：

- ``E2EFakeLLM``：一个假模型同时服务四类调用，按 system 提示词锚点路由——
  规划（``.chat`` → 计划 JSON，system = 真 ``prompt/task_plan_macro.prompt``）、
  任务循环（``chat_with_tools`` → 文本协议决策 JSON：一次工具调用后 final）、
  交接/简报生成（``.chat`` → handoff+brief JSON）、把控评估（``.chat`` → eval
  JSON）。交接池耗尽时按 user prompt 里的契约条目兜底生成合法输出；
- ``NoteTool``：注册进真 ``ToolRegistry`` 的最小假工具（对齐 agent_tools 注册
  方式；READ_ONLY 默认权限策略自动放行），只记录调用、无真实副作用；
- 临时文件只写 ``data/_t7_scratch/``（artifacts_dir 指进去），teardown 整目录
  清理；不跑全量套件（升权全量验证由计划层执行，见 roadmap M3 落地记录）。

用例：
1. 单任务 happy path：规划 → 循环（一次工具调用 + final）→ 验收命令真实执行
   通过 → 交接物/简报落盘 → 把控 accept → ``mode=completed``；
2. 两任务链 A→B：B 首次 run 收到含 A 交接条目的 handoff_context（patch
   ``TaskSession.run`` 捕获、行为不变），两任务均 accepted；
2b. 探索型子任务（2026-10 新增）：verify 留空的阶段验收天然通过、不触发修复
   轮，探索结论经交接物流向下游实现型阶段；
3. 返工续跑修复：首轮验收失败一次（flip 命令 exit 1）→ 任务内修复轮通过 →
   把控 rework → 同会话 ``resume(correction)`` → 第二轮通过 →
   ``rework_accepted``、``redispatch_count=1``；
4. 规划准入拒绝：``admissible=false`` → ``mode=rejected`` 且零会话创建；
5. 进度观测：``progress_sink`` 接通后，粗粒度编排阶段（编排器直发）与细粒度工具
   循环进度（``ProgressBackfill`` 转 ``tool_start`` 等）都落到同一个 sink。
6. 先调研再规划（2026-10 新增）：准入拒绝但附带 research_goal → 派 ``__research__``
   探针（真会话 / 真交接生成）→ 读回结论重新规划 → 正常派发；探针不做把控、
   不进 task_results。
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import sys
import unittest
from unittest.mock import patch

from agent.progress import ProgressEvent, ProgressSink
from agent.task_orchestrator import TaskOrchestrator
from agent.task_session import TaskSession
from agent.task_state import OrchestrationStateStore
from agent_tools.base import BaseTool, ToolResult
from agent_tools.registry import ToolRegistry
from llm import BaseLLM, LLMResponse

SCRATCH = pathlib.Path("data") / "_t7_scratch"

# 验收命令统一用真实解释器拼（与 tests/test_task_verify.py / test_task_session.py
# 同一引用模式）：happy path 用恒过命令；返工用例用"首轮 exit 1、其后 exit 0"
# 的 flip 命令驱动"验收失败一次 → 修复轮通过 → 把控返工 → resume 通过"全链路。
OK_COMMAND = f'"{sys.executable}" -c "print(\'ok\')"'
FLIP_COMMAND = (
    f'"{sys.executable}" -c "import pathlib, sys; '
    f"marker = pathlib.Path('t7_flip_marker.txt'); "
    f"seen = marker.exists(); "
    f"marker.write_text('1', encoding='utf-8'); "
    f'sys.exit(0 if seen else 1)"'
)

TOOL_NAME = "task_note_write"

# .chat 路由锚点：三个调用方的 system 提示词各有一个稳定开头（规划 = 真
# prompt 文件；交接 = agent.task_handoff._SYSTEM_PROMPT；把控 = 编排器内嵌
# _EVAL_SYSTEM_PROMPT）。与 tests/test_task_orchestrator.py 的断言锚点一致。
_PLAN_ANCHOR = "任务规划层"
_HANDOFF_ANCHOR = "任务交接物生成器"
_EVAL_ANCHOR = "计划层简报把控者"

_HANDOFF_ITEM_LINE_RE = re.compile(r"^\s+\d+\.\s+(.+)$")


# ---------------------------------------------------------------------------
# 假 LLM：一个对象按 system 锚点路由四类调用
# ---------------------------------------------------------------------------


def _contract_items_from_generation_prompt(user_content: str) -> list[str]:
    """从交接生成 user prompt 解析契约条目原文（兜底输出的键必须与契约一致）。"""

    items: list[str] = []
    in_block = False
    for line in user_content.splitlines():
        if "交接物契约条目" in line:
            in_block = True
            continue
        if in_block:
            match = _HANDOFF_ITEM_LINE_RE.match(line)
            if match:
                items.append(match.group(1).strip())
            elif items:
                break
    return items


def default_handoff_payload_text(user_content: str) -> str:
    """交接池耗尽时的合法兜底输出（键 = 契约条目原文）。"""
    payload = {
        "handoff": {
            item: f"{item}：已完成（兜底输出）"
            for item in _contract_items_from_generation_prompt(user_content)
        },
        "brief": {
            "summary": "完成本任务并通过确定性验收（兜底简报）",
            "produced": [],
            "conclusions": "验收命令退出码 0",
            "risks": "无",
            "deviations": "无",
        },
    }
    return json.dumps(payload, ensure_ascii=False)


class E2EFakeLLM(BaseLLM):
    """同时服务四类调用的脚本化假模型：

    - ``.chat`` 按 system 提示词锚点分流到规划 / 交接 / 把控三个独立响应池；
    - ``chat_with_tools``（引擎路径）走独立响应池，弹出 LLMResponse 决策；
    - 各池耗尽即抛 AssertionError（比静默默认值更能暴露脚本与流程不匹配）。
    """

    def __init__(
        self,
        *,
        plan_responses=(),
        handoff_responses=(),
        eval_responses=(),
        engine_responses=(),
    ) -> None:
        self._plan = list(plan_responses)
        self._handoff = list(handoff_responses)
        self._eval = list(eval_responses)
        self._engine = list(engine_responses)
        self.plan_calls: list[list[dict]] = []
        self.handoff_calls: list[list[dict]] = []
        self.eval_calls: list[list[dict]] = []
        self.engine_calls: list[list[dict]] = []

    # ---- .chat 路由 ----

    @staticmethod
    def _route(messages: list[dict]) -> str:
        system = str(messages[0].get("content") or "") if messages else ""
        if _HANDOFF_ANCHOR in system:
            return "handoff"
        if _EVAL_ANCHOR in system:
            return "eval"
        if _PLAN_ANCHOR in system:
            return "plan"
        raise AssertionError(f"未识别的 .chat 调用（system 开头：{system[:40]!r}）")

    def chat(self, messages) -> str:
        route = self._route(messages)
        pool = {"plan": self._plan, "handoff": self._handoff, "eval": self._eval}[route]
        getattr(self, f"{route}_calls").append([dict(m) for m in messages])
        if pool:
            return pool.pop(0)
        if route == "handoff":
            # 兜底：按 user prompt 里的契约条目生成一份合法交接输出。
            return default_handoff_payload_text(str(messages[-1].get("content") or ""))
        raise AssertionError(f"E2EFakeLLM {route} 响应池已耗尽。")

    # ---- 引擎路径（LLMChatBackend 所需接口） ----

    def _engine_respond(self, messages) -> LLMResponse:
        self.engine_calls.append([dict(m) for m in messages])
        if not self._engine:
            raise AssertionError("E2EFakeLLM 引擎响应池已耗尽。")
        return self._engine.pop(0)

    def chat_with_metadata(self, messages) -> LLMResponse:
        return self._engine_respond(messages)

    def chat_with_tools(self, messages, tools) -> LLMResponse:
        return self._engine_respond(messages)


# ---------------------------------------------------------------------------
# 最小假工具（注册进真 ToolRegistry）与循环决策响应
# ---------------------------------------------------------------------------


class NoteTool(BaseTool):
    """最小假工具：只记录调用并返回固定成功观测（READ_ONLY 默认自动放行）。"""

    name = TOOL_NAME
    description = "测试用最小工具：记录一条任务笔记，无真实副作用。"
    parameters_schema = {
        "type": "object",
        "properties": {"note": {"type": "string"}},
        "required": [],
    }

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def run(self, arguments: dict) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult.ok("笔记已记录：" + str(arguments.get("note", "")))


def text_tool(arguments: dict | None = None) -> LLMResponse:
    """文本协议工具调用响应（与 tests/test_task_session.py 同构）。"""
    payload = {
        "type": "tool_call",
        "tool_name": TOOL_NAME,
        "reason": "执行任务需要",
        "intent": f"调用{TOOL_NAME}",
        "arguments": arguments or {},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def text_final(content: str = "任务完成") -> LLMResponse:
    """文本协议 final 响应。"""
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


# ---------------------------------------------------------------------------
# 计划 / 交接 / 把控的脚本化输出（与 tests/test_task_orchestrator.py 同构）
# ---------------------------------------------------------------------------


def contract_payload(
    task_id: str,
    depends_on: list[str] | None = None,
    *,
    commands: list[str] | None = None,
    handoff_items: list[str] | None = None,
) -> dict:
    return {
        "id": task_id,
        "title": f"阶段 {task_id}",
        "depends_on": list(depends_on or []),
        "input": ("上游交接：" + "、".join(depends_on)) if depends_on else "无上游交接物",
        "verify": {"commands": list(commands if commands is not None else [OK_COMMAND]), "artifacts": []},
        "handoff": {"items": list(handoff_items or ["变更文件清单", "测试结论"])},
        "budget": {"max_steps": 10, "max_cost_usd": None, "max_redispatch": 1},
    }


def plan_payload(contracts: list[dict], goal: str = "示例目标") -> str:
    return json.dumps(
        {"admissible": True, "goal": goal, "contracts": contracts},
        ensure_ascii=False,
    )


def rejection_text(reason: str) -> str:
    return json.dumps({"admissible": False, "reason": reason}, ensure_ascii=False)


def handoff_payload_text(
    items: list[str],
    *,
    values: dict[str, str] | None = None,
    summary: str = "完成本任务并通过确定性验收",
) -> str:
    """合法交接生成输出（键 = 契约条目原文；values 可覆盖单条内容）。"""
    payload = {
        "handoff": {
            item: (values or {}).get(item, f"{item}：已完成") for item in items
        },
        "brief": {
            "summary": summary,
            "produced": ["notes/done.md"],
            "conclusions": "确定性验收通过",
            "risks": "无",
            "deviations": "无",
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def accept_text(reason: str = "按契约完成，无偏离") -> str:
    return json.dumps(
        {"verdict": "accept", "reason": reason, "correction": ""},
        ensure_ascii=False,
    )


def rework_text(correction: str, reason: str = "与契约存在偏离") -> str:
    return json.dumps(
        {"verdict": "rework", "reason": reason, "correction": correction},
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# 测试基类
# ---------------------------------------------------------------------------


class TaskE2ETestCase(unittest.TestCase):
    """真实组装链路的公共底座：真注册表 + 假工具 + 默认会话工厂。"""

    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tool = NoteTool()
        self.registry = ToolRegistry()
        self.registry.register(self.tool)  # 对齐 agent_tools 的注册方式

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def make_orchestrator(self, llm: E2EFakeLLM, **kwargs) -> TaskOrchestrator:
        """默认会话工厂（session_factory=None → 真 TaskSession）。"""
        kwargs.setdefault("workspace_root", str(SCRATCH))
        kwargs.setdefault("artifacts_dir", "artifacts")
        return TaskOrchestrator(llm=llm, tool_registry=self.registry, **kwargs)

    def artifact_path(
        self, task_id: str, suffix: str, *, orchestration_id: str = ""
    ) -> pathlib.Path:
        """产物路径：多编排下落在 ``artifacts/<编排 id>/`` 里（不平铺）。

        ``orchestration_id`` 为空时返回平铺路径——只在"根本没有编排 id"的断言
        （例如"没有任何产物"）里用得上。
        """
        base = SCRATCH / "artifacts"
        if orchestration_id:
            base = base / orchestration_id
        return base / f"{task_id}.{suffix}.json"


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------


class TestSingleTaskHappyPath(TaskE2ETestCase):
    """用例 1：单任务 happy path 全链路（真会话 / 真验收 / 真落盘）。"""

    ITEMS = ["变更文件清单", "测试结论"]
    SUMMARY = "完成 a 阶段并自测通过"

    def test_single_task_completes_and_persists_artifacts(self):
        llm = E2EFakeLLM(
            plan_responses=[plan_payload([contract_payload("a", handoff_items=self.ITEMS)])],
            handoff_responses=[
                handoff_payload_text(
                    self.ITEMS,
                    values={
                        "变更文件清单": "notes/a.md（本阶段新增）",
                        "测试结论": "a 阶段验收命令 exit 0",
                    },
                    summary=self.SUMMARY,
                )
            ],
            eval_responses=[accept_text("简报与契约一致")],
            engine_responses=[text_tool({"note": "a 阶段开工"}), text_final("a 阶段完成")],
        )
        orchestrator = self.make_orchestrator(llm)

        result = orchestrator.run("示例目标")

        # ---- 编排结局 ----
        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.rejection_reason, "")
        self.assertIsNotNone(result.plan)
        self.assertEqual(len(result.task_results), 1)
        record = result.task_results[0]
        self.assertEqual(record.task_id, "a")
        self.assertEqual(record.status, "accepted")
        self.assertEqual(record.redispatch_count, 0)
        self.assertIn("[a] accepted", result.user_message)
        # 计划经真 Planner → 真校验器：契约原样抵达派发层。
        self.assertEqual(result.plan.contracts[0].verify.commands, [OK_COMMAND])
        self.assertEqual(result.plan.contracts[0].handoff.items, self.ITEMS)

        # ---- 唯一任务一次 run：验收命令真实执行且通过 ----
        self.assertEqual(len(record.reports), 1)
        report = record.reports[0]
        self.assertTrue(report["success"])
        self.assertTrue(report["verified"])
        self.assertEqual(report["repair_rounds_used"], 0)
        self.assertEqual(len(report["verify_reports"]), 1)
        verify = report["verify_reports"][0]
        self.assertTrue(verify["ok"])
        self.assertEqual(verify["command_results"][0]["exit_code"], 0)

        # ---- 假工具被真实循环调用过一次（真 ToolRegistry 执行路径） ----
        self.assertEqual(self.tool.calls, [{"note": "a 阶段开工"}])

        # ---- 交接物 / 简报落盘：内容合法且与契约对齐 ----
        namespace = result.orchestration_id
        self.assertTrue(namespace, "编排完成后必须带上可寻址的 orchestration_id")
        handoff_file = self.artifact_path("a", "handoff", orchestration_id=namespace)
        brief_file = self.artifact_path("a", "brief", orchestration_id=namespace)
        self.assertTrue(handoff_file.is_file())
        self.assertTrue(brief_file.is_file())
        handoff_data = json.loads(handoff_file.read_text(encoding="utf-8"))
        self.assertEqual(handoff_data["task_id"], "a")
        self.assertEqual(list(handoff_data["items"]), self.ITEMS)
        self.assertEqual(handoff_data["items"]["变更文件清单"], "notes/a.md（本阶段新增）")
        brief_data = json.loads(brief_file.read_text(encoding="utf-8"))
        self.assertEqual(brief_data["summary"], self.SUMMARY)
        self.assertEqual(brief_data["produced"], ["notes/done.md"])
        self.assertEqual(report["handoff_path"], handoff_file.as_posix())
        self.assertEqual(report["brief_path"], brief_file.as_posix())

        # ---- LLM 调用面：1 规划 + 2 引擎 + 1 交接 + 1 把控，各走各路 ----
        self.assertEqual(len(llm.plan_calls), 1)
        self.assertEqual(len(llm.engine_calls), 2)
        self.assertEqual(len(llm.handoff_calls), 1)
        self.assertEqual(len(llm.eval_calls), 1)
        # 把控只凭简报与契约：user 内容含任务 id 与真实生成的简报摘要。
        eval_joined = "\n".join(str(m.get("content") or "") for m in llm.eval_calls[0])
        self.assertIn("id：a", eval_joined)
        self.assertIn(self.SUMMARY, eval_joined)
        # 引擎首轮输入带真 TaskSession 的任务 system 提示词。
        self.assertIn("实践层任务执行者", llm.engine_calls[0][0]["content"])


class TestTwoTaskChain(TaskE2ETestCase):
    """用例 2：两任务链 A→B，下游首次派发注入上游交接条目（真落盘文件）。"""

    def test_downstream_receives_upstream_handoff_context(self):
        llm = E2EFakeLLM(
            plan_responses=[
                plan_payload(
                    [
                        contract_payload("a"),
                        contract_payload("b", ["a"]),
                    ]
                )
            ],
            handoff_responses=[
                handoff_payload_text(
                    ["变更文件清单", "测试结论"],
                    values={
                        "变更文件清单": "notes/a.md 已写入",
                        "测试结论": "a 阶段验收通过",
                    },
                    summary="完成 a 阶段",
                ),
                # b 的交接用兜底输出即可（不影响本用例断言）。
            ],
            eval_responses=[accept_text("a 通过"), accept_text("b 通过")],
            engine_responses=[
                text_tool({"note": "a 开工"}),
                text_final("a 完成"),
                text_tool({"note": "b 开工"}),
                text_final("b 完成"),
            ],
        )
        orchestrator = self.make_orchestrator(llm)

        # 捕获各会话 run 收到的 handoff_context（patch 后行为不变）。
        original_run = TaskSession.run
        # 第三个元素存**会话对象本身**而不是它的 id：`id()` 是内存地址，前一个会话被回收
        # 后地址会被下一个对象复用，于是"两个任务各建一个会话"的断言会偶发失败（实测出现过）。
        # 把对象留在列表里即持有强引用，地址不可能复用。
        run_calls: list[tuple[str, str, object]] = []

        def recording_run(session, *, handoff_context=""):
            report = original_run(session, handoff_context=handoff_context)
            run_calls.append((report.contract_id, handoff_context, session))
            return report

        with patch.object(TaskSession, "run", recording_run):
            result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.warnings, [])  # 上游交接物真实存在，无告警
        self.assertEqual(
            [record.status for record in result.task_results], ["accepted", "accepted"]
        )
        # 两个任务各建一个会话（实例不同；持有对象引用，见上面的注释）。
        self.assertEqual(len({id(session) for _, _, session in run_calls}), 2)
        # A 无直接上游 → 空串注入（维持原形态）。
        self.assertEqual(run_calls[0][0], "a")
        self.assertEqual(run_calls[0][1], "")
        # B 收到来自 A 落盘交接文件的条目摘要（真 HandoffGenerator 产物）。
        self.assertEqual(run_calls[1][0], "b")
        context_b = run_calls[1][1]
        self.assertIn("来自上游阶段 a", context_b)
        self.assertIn("notes/a.md 已写入", context_b)
        self.assertIn("a 阶段验收通过", context_b)
        self.assertTrue(
            self.artifact_path(
                "a", "handoff", orchestration_id=result.orchestration_id
            ).is_file()
        )
        # 引擎调用面：每任务 2 次（工具 + final），共 4 次。
        self.assertEqual(len(llm.engine_calls), 4)
        self.assertEqual(len(llm.eval_calls), 2)


class TestExploratorySubtask(TaskE2ETestCase):
    """用例 2b（2026-10 新增）：探索型子任务（verify 留空）全链路。

    规划提示词允许「含探索型子任务的目标」：探索型阶段 verify 留空 → 真确定性
    验收器对空 spec 天然通过（不跑任何命令 / 产物检查，也就不触发修复轮）；
    完成简报由把控语义评估；探索结论经交接物流向下游实现型阶段（真落盘文件 +
    首次派发注入）。整体探索型目标仍拒绝（用例 4 锁定）。
    """

    EXPLORE_ITEMS = ["现有模块清单及职责（结论）", "推荐落点与理由（结论）"]

    def test_exploratory_stage_completes_and_feeds_downstream(self):
        llm = E2EFakeLLM(
            plan_responses=[
                plan_payload(
                    [
                        {
                            # 探索型阶段：verify 留空、handoff 照常规划（结论条目）。
                            "id": "explore",
                            "title": "调研仓库现状",
                            "depends_on": [],
                            "input": "从仓库现状出发，无上游交接物；要探索：现有模块结构",
                            "verify": {"commands": [], "artifacts": []},
                            "handoff": {"items": self.EXPLORE_ITEMS},
                            "budget": {
                                "max_steps": 10,
                                "max_cost_usd": None,
                                "max_redispatch": 1,
                            },
                        },
                        contract_payload("implement", ["explore"]),
                    ],
                    goal="先调研再实现",
                )
            ],
            handoff_responses=[
                handoff_payload_text(
                    self.EXPLORE_ITEMS,
                    values={
                        "现有模块清单及职责（结论）": "note_tool 是唯一注册工具（调研结论）",
                        "推荐落点与理由（结论）": "统计逻辑落在新模块（调研结论）",
                    },
                    summary="调研完成",
                ),
                # implement 的交接用兜底输出即可（不影响本用例断言）。
            ],
            eval_responses=[
                accept_text("探索结论与 handoff 承诺一致"),
                accept_text("实现通过"),
            ],
            engine_responses=[
                text_tool({"note": "explore 开工"}),
                text_final("调研完成"),
                text_tool({"note": "implement 开工"}),
                text_final("实现完成"),
            ],
        )
        orchestrator = self.make_orchestrator(llm)

        # 捕获各会话 run 收到的 handoff_context（patch 后行为不变）。
        original_run = TaskSession.run
        run_calls: list[tuple[str, str]] = []

        def recording_run(session, *, handoff_context=""):
            report = original_run(session, handoff_context=handoff_context)
            run_calls.append((report.contract_id, handoff_context))
            return report

        with patch.object(TaskSession, "run", recording_run):
            result = orchestrator.run("先调研再实现")

        # ---- 编排结局：探索型阶段走完整管线，完成且无告警 ----
        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        self.assertEqual(
            [(r.task_id, r.status) for r in result.task_results],
            [("explore", "accepted"), ("implement", "accepted")],
        )
        # 计划经真 Planner → 真校验器：探索型契约原样抵达派发层（verify 留空）。
        self.assertEqual(result.plan.contracts[0].id, "explore")
        self.assertEqual(result.plan.contracts[0].verify.commands, [])
        self.assertEqual(result.plan.contracts[0].verify.artifacts, [])

        # ---- 探索型阶段：verify 留空 → 确定性验收天然通过、不触发修复轮 ----
        explore_report = result.task_results[0].reports[0]
        self.assertTrue(explore_report["success"])
        self.assertTrue(explore_report["verified"])
        self.assertEqual(explore_report["repair_rounds_used"], 0)
        self.assertEqual(len(explore_report["verify_reports"]), 1)
        verify = explore_report["verify_reports"][0]
        self.assertTrue(verify["ok"])
        # 空 spec：没有命令 / 产物检查可跑，也就没有任何失败可收。
        self.assertEqual(verify["command_results"], [])
        self.assertEqual(verify["artifact_results"], [])
        self.assertEqual(verify["failures"], [])

        # ---- 探索结论经交接物流向下游实现型阶段（真落盘文件 + 首次派发注入）----
        self.assertEqual(run_calls[0][0], "explore")
        self.assertEqual(run_calls[0][1], "")  # 无上游 → 空注入（维持原形态）
        self.assertEqual(run_calls[1][0], "implement")
        context_implement = run_calls[1][1]
        self.assertIn("来自上游阶段 explore", context_implement)
        self.assertIn("note_tool 是唯一注册工具（调研结论）", context_implement)
        self.assertTrue(
            self.artifact_path(
                "explore", "handoff", orchestration_id=result.orchestration_id
            ).is_file()
        )

        # ---- LLM 调用面：1 规划 + 4 引擎 + 2 交接 + 2 把控，各走各路 ----
        self.assertEqual(len(llm.plan_calls), 1)
        self.assertEqual(len(llm.engine_calls), 4)
        self.assertEqual(len(llm.handoff_calls), 2)
        self.assertEqual(len(llm.eval_calls), 2)


class TestResearchThenReplan(TaskE2ETestCase):
    """用例 6（2026-10 新增）：先调研再规划全链路（真会话 / 真交接生成 / 真读回）。

    准入拒绝但附带 research_goal、开关打开 → 编排器先派 ``__research__`` 探针
    （真 TaskSession：verify 留空 → 确定性验收天然通过 → 真交接生成落盘），读回
    简报与交接条目后带着结论重新规划；探针不做简报把控（eval 只服务计划任务）、
    不进 task_results；产物按编排命名空间落盘（id 在派发探针**之前**已定）。
    """

    RESEARCH_ITEMS = ["调研结论与事实清单", "对原目标规划的建议"]

    def test_rejection_with_research_goal_runs_research_then_replans(self):
        rejection = json.dumps(
            {
                "admissible": False,
                "reason": "目标方向明确，但缺少对仓库现有结构的了解",
                "research_goal": "调研仓库现有模块结构",
            },
            ensure_ascii=False,
        )
        llm = E2EFakeLLM(
            plan_responses=[
                rejection,
                plan_payload([contract_payload("a"), contract_payload("b", ["a"])]),
            ],
            handoff_responses=[
                handoff_payload_text(
                    self.RESEARCH_ITEMS,
                    values={
                        "调研结论与事实清单": "仓库只有单一入口脚本（调研结论）",
                        "对原目标规划的建议": "先拆核心模块再接入口（调研结论）",
                    },
                    summary="调研完成：现状已梳理",
                ),
                # a / b 的交接用兜底输出即可（不影响本用例断言）。
            ],
            eval_responses=[accept_text("a 通过"), accept_text("b 通过")],
            engine_responses=[
                text_tool({"note": "调研开工"}),
                text_final("调研完成"),
                text_tool({"note": "a 开工"}),
                text_final("a 完成"),
                text_tool({"note": "b 开工"}),
                text_final("b 完成"),
            ],
        )
        orchestrator = self.make_orchestrator(llm, research_then_replan_enabled=True)

        result = orchestrator.run("重构仓库 CLI")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.warnings, [])
        # 调研探针不进 task_results；计划任务照常执行并接受。
        self.assertEqual(
            [(r.task_id, r.status) for r in result.task_results],
            [("a", "accepted"), ("b", "accepted")],
        )
        # 探针产物按编排命名空间真实落盘（id 在派发探针之前已定）。
        research_handoff = self.artifact_path(
            "__research__", "handoff", orchestration_id=result.orchestration_id
        )
        self.assertTrue(research_handoff.is_file())
        # 重新规划的 user 内容带调研前置知识（真交接生成产物读回）。
        replan_user = str(llm.plan_calls[1][-1].get("content") or "")
        self.assertIn("重构仓库 CLI", replan_user)
        self.assertIn("[调研前置知识]", replan_user)
        self.assertIn("调研完成：现状已梳理", replan_user)
        self.assertIn("仓库只有单一入口脚本（调研结论）", replan_user)
        # LLM 调用面：2 规划（拒绝 + 重规划）+ 6 引擎（探针 + a + b 各 2）+
        # 3 交接（探针 1 + 计划任务 2 兜底）+ 2 把控（探针不做把控）。
        self.assertEqual(len(llm.plan_calls), 2)
        self.assertEqual(len(llm.engine_calls), 6)
        self.assertEqual(len(llm.handoff_calls), 3)
        self.assertEqual(len(llm.eval_calls), 2)


class TestReworkResume(TaskE2ETestCase):
    """用例 3：验收先失败后过 + 把控 rework → 同会话 resume 修复 → rework_accepted。"""

    def test_first_round_fail_then_govern_rework_resume_passes(self):
        correction = "更正说明：按交接契约补齐测试结论条目后重新交付。"
        llm = E2EFakeLLM(
            plan_responses=[plan_payload([contract_payload("a", commands=[FLIP_COMMAND])])],
            handoff_responses=[
                handoff_payload_text(
                    ["变更文件清单", "测试结论"], summary="第一轮完成"
                ),
                handoff_payload_text(
                    ["变更文件清单", "测试结论"], summary="更正后完成"
                ),
            ],
            eval_responses=[
                rework_text(correction, "简报与契约条目存在偏离"),
                accept_text("已按更正说明修正"),
            ],
            engine_responses=[
                text_final("第一轮结束"),  # run：验收第 1 次 exit 1
                text_final("按失败明细修正后完成"),  # 修复轮：验收第 2 次过
                text_final("更正后完成"),  # resume：验收第 3 次过
            ],
        )
        orchestrator = self.make_orchestrator(llm)

        original_run = TaskSession.run
        original_resume = TaskSession.resume
        run_calls: list[tuple[str, int]] = []
        resume_calls: list[tuple[str, str, int]] = []

        def recording_run(session, *, handoff_context=""):
            report = original_run(session, handoff_context=handoff_context)
            run_calls.append((report.contract_id, id(session)))
            return report

        def recording_resume(session, *, correction=""):
            report = original_resume(session, correction=correction)
            resume_calls.append((report.contract_id, correction, id(session)))
            return report

        with patch.object(TaskSession, "run", recording_run), patch.object(
            TaskSession, "resume", recording_resume
        ):
            result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        self.assertEqual(result.warnings, [])
        record = result.task_results[0]
        self.assertEqual(record.task_id, "a")
        self.assertEqual(record.status, "rework_accepted")
        self.assertEqual(record.redispatch_count, 1)
        self.assertEqual(len(record.reports), 2)
        self.assertEqual(len(record.briefs), 2)

        # 首轮 run：验收失败 1 次 → 任务内修复轮通过（flip 命令真实执行 2 次）。
        first = record.reports[0]
        self.assertTrue(first["success"])
        self.assertEqual(first["repair_rounds_used"], 1)
        self.assertEqual(len(first["verify_reports"]), 2)
        self.assertFalse(first["verify_reports"][0]["ok"])
        self.assertEqual(first["verify_reports"][0]["command_results"][0]["exit_code"], 1)
        self.assertTrue(first["verify_reports"][1]["ok"])

        # 把控 rework → 续跑修复：同一会话实例 resume，correction 原样透传。
        self.assertEqual(len(run_calls), 1)
        self.assertEqual(run_calls[0][0], "a")
        self.assertEqual(len(resume_calls), 1)
        self.assertEqual(resume_calls[0][0], "a")
        self.assertEqual(resume_calls[0][1], correction)
        self.assertEqual(resume_calls[0][2], run_calls[0][1])  # 同一 TaskSession 实例

        # resume 周期：验收第 3 次执行通过；更正说明在上下文尾部作为新输入。
        second = record.reports[1]
        self.assertTrue(second["success"])
        self.assertEqual(len(second["verify_reports"]), 1)
        self.assertTrue(second["verify_reports"][0]["ok"])
        self.assertEqual(len(llm.engine_calls), 3)
        resume_input = llm.engine_calls[2]
        self.assertEqual(resume_input[-1]["role"], "user")
        self.assertIn(correction, resume_input[-1]["content"])
        # 上下文连续性：修复轮失败明细仍在同一 Context 里。
        joined_first_repair = "\n".join(
            str(m.get("content") or "") for m in llm.engine_calls[1]
        )
        self.assertIn("命令退出码非 0", joined_first_repair)
        self.assertIn("请修正后重试", joined_first_repair)

        # 两轮简报落盘并被把控消费（eval 池按序 rework → accept）。
        self.assertTrue(
            self.artifact_path(
                "a", "brief", orchestration_id=result.orchestration_id
            ).is_file()
        )
        self.assertEqual(len(llm.eval_calls), 2)


class TestPlannerRejection(TaskE2ETestCase):
    """用例 4：规划准入拒绝 → mode=rejected、零会话创建。"""

    def test_inadmissible_goal_rejects_without_any_session(self):
        reason = "目标偏探索，规划期无法固定验收条件"
        llm = E2EFakeLLM(plan_responses=[rejection_text(reason)])
        orchestrator = self.make_orchestrator(llm)

        original_init = TaskSession.__init__
        created: list[str] = []

        def recording_init(session, contract, **kwargs):
            created.append(contract.id)
            original_init(session, contract, **kwargs)

        with patch.object(TaskSession, "__init__", recording_init):
            result = orchestrator.run("随便探索一下这个仓库")

        self.assertEqual(result.mode, "rejected")
        self.assertEqual(result.rejection_reason, reason)
        self.assertIsNone(result.plan)
        self.assertEqual(result.task_results, [])
        self.assertEqual(created, [])  # 零会话创建
        # 只有规划调用：无循环 / 交接 / 把控，也无任何落盘。
        self.assertEqual(len(llm.plan_calls), 1)
        self.assertEqual(llm.engine_calls, [])
        self.assertEqual(llm.handoff_calls, [])
        self.assertEqual(llm.eval_calls, [])
        self.assertFalse((SCRATCH / "artifacts").exists())


class RecordingProgress(ProgressSink):
    """把进度事件收进列表的假 ProgressSink（端到端进度断言用）。"""

    def __init__(self) -> None:
        self.events: list[ProgressEvent] = []

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event)


class TestProgressSinkWiring(TaskE2ETestCase):
    """用例 5：progress_sink 接进编排后，粗粒度阶段与细粒度循环进度都到同一个 sink。

    这段只能在真实组装链路上验：假会话（其余单测用的替身）不会往 event_sink 发
    循环事件，因此"编排器是否真把 ProgressBackfill 交给了 LoopEngine"在那里断言
    不到。这里用真 TaskSession / 真 LoopEngine + 假 sink，让 ``tool_start`` 真的
    走完 事件 → ProgressBackfill → sink 这条路。
    """

    ITEMS = ["变更文件清单"]

    def test_phase_and_loop_events_share_one_sink(self):
        sink = RecordingProgress()
        llm = E2EFakeLLM(
            plan_responses=[plan_payload([contract_payload("a", handoff_items=self.ITEMS)])],
            eval_responses=[accept_text("简报与契约一致")],
            engine_responses=[text_tool({"note": "a 阶段开工"}), text_final("a 阶段完成")],
        )
        orchestrator = self.make_orchestrator(llm, progress_sink=sink)

        result = orchestrator.run("示例目标")

        self.assertEqual(result.mode, "completed")
        stages = {event.stage for event in sink.events}
        # 粗粒度编排阶段（编排器直接发）与细粒度循环阶段（ProgressBackfill 转）并存。
        self.assertIn("task", stages)
        self.assertIn("llm", stages)
        self.assertIn("tool", stages)
        messages = [event.message for event in sink.events]
        self.assertIn("正在规划：把目标拆解为宏观阶段计划。", messages)
        self.assertIn("派发任务 a：阶段 a", messages)
        self.assertIn("任务 a 完成（已通过计划层把控）。", messages)
        # 循环事件来自真 LoopEngine：工具名是注册进真注册表的那个假工具。
        self.assertTrue(
            any(f"执行工具 {TOOL_NAME}" == item for item in messages),
            messages,
        )
        self.assertTrue(any(item.startswith("工具 ") and "完成" in item for item in messages))
        # 进度行顺序：先"正在规划"，再进入该任务的循环，最后是结局行。
        self.assertLess(messages.index("正在规划：把目标拆解为宏观阶段计划。"), messages.index("派发任务 a：阶段 a"))
        self.assertLess(
            messages.index(f"执行工具 {TOOL_NAME}"),
            messages.index("任务 a 完成（已通过计划层把控）。"),
        )


class TestMultiOrchestrationIsolation(TaskE2ETestCase):
    """两次编排含**同名阶段**：产物各自落在自己的命名空间里，互不覆盖。

    这是多编排改造要解决的核心缺陷：产物原本按 ``<task_id>`` 平铺，而 ``task_id`` 只在
    单个计划内唯一 —— 于是"第二个计划里也叫 backend 的阶段"会把第一个的交接物写掉，
    而下游注入与 `task action=detail` 正是按那个路径读回。
    """

    ITEMS = ["变更文件清单", "测试结论"]

    def run_once(self, *, goal: str, marker: str, state_path: str):
        """跑一次只含 ``backend`` 阶段的编排，交接物内容里带上标记以便区分。"""
        llm = E2EFakeLLM(
            plan_responses=[
                plan_payload(
                    [contract_payload("backend", handoff_items=self.ITEMS)], goal=goal
                )
            ],
            handoff_responses=[
                handoff_payload_text(
                    self.ITEMS,
                    values={"变更文件清单": marker, "测试结论": f"{marker}：验收 exit 0"},
                    summary=marker,
                )
            ],
            eval_responses=[accept_text(f"{marker} 与契约一致")],
            engine_responses=[text_final(f"{marker}完成")],
        )
        orchestrator = self.make_orchestrator(llm, state_path=state_path)
        return orchestrator.run(goal)

    def test_same_stage_id_in_two_orchestrations_does_not_collide(self):
        state_path = str(SCRATCH / "state.json")
        first = self.run_once(goal="第一次", marker="第一次的交接物", state_path=state_path)
        second = self.run_once(goal="第二次", marker="第二次的交接物", state_path=state_path)

        self.assertEqual(first.mode, "completed")
        self.assertEqual(second.mode, "completed")
        self.assertNotEqual(first.orchestration_id, second.orchestration_id)

        # 同一个 task_id（backend）在两次编排里各有一份，且内容没有互相污染。
        first_handoff = self.artifact_path(
            "backend", "handoff", orchestration_id=first.orchestration_id
        )
        second_handoff = self.artifact_path(
            "backend", "handoff", orchestration_id=second.orchestration_id
        )
        self.assertNotEqual(first_handoff, second_handoff)
        self.assertTrue(first_handoff.is_file())
        self.assertTrue(second_handoff.is_file())
        self.assertEqual(
            json.loads(first_handoff.read_text(encoding="utf-8"))["items"]["变更文件清单"],
            "第一次的交接物",
        )
        self.assertEqual(
            json.loads(second_handoff.read_text(encoding="utf-8"))["items"]["变更文件清单"],
            "第二次的交接物",
        )
        # 不再有平铺残留（旧布局会把第二次的写进 artifacts/backend.handoff.json）。
        self.assertFalse((SCRATCH / "artifacts" / "backend.handoff.json").exists())

        # 索引里两条都在，且都能按 id 读回各自的目标。
        store = OrchestrationStateStore(state_path)
        entries = store.load_index().entries
        self.assertEqual(
            {entry.orchestration_id for entry in entries},
            {first.orchestration_id, second.orchestration_id},
        )
        self.assertEqual(store.load(first.orchestration_id).goal, "第一次")
        self.assertEqual(store.load(second.orchestration_id).goal, "第二次")

    def test_reports_record_their_own_namespaced_paths(self):
        """记录里的 handoff_path 指向各自命名空间（下游注入靠它读回，不能靠公式猜）。"""
        state_path = str(SCRATCH / "state.json")
        first = self.run_once(goal="第一次", marker="甲", state_path=state_path)
        second = self.run_once(goal="第二次", marker="乙", state_path=state_path)

        store = OrchestrationStateStore(state_path)
        for result in (first, second):
            loaded = store.load(result.orchestration_id)
            handoff_path = loaded.task_results[0]["reports"][0]["handoff_path"]
            # 路径里带自己的编排 id（命名空间），且能直接解析到真实文件。
            self.assertIn(result.orchestration_id, handoff_path)
            self.assertIn("backend.handoff.json", handoff_path)
            self.assertTrue(pathlib.Path(handoff_path).is_file())


if __name__ == "__main__":
    unittest.main()
