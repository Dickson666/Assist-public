"""宏观 Planner 测试（M3 T4，agent/task_planner.py）。

覆盖：
- 合法计划 → ok=True、topo_order 正确、单次调用、消息构造正确；
- admissible=false → rejection_reason 透传；
- 首轮非法 JSON / 校验失败 → 修复轮成功（llm_calls=2，修复消息含逐条错误
  与上一轮原输出）；
- 连续失败 → ok=False、errors 为最后一轮校验错误、llm_calls=1+max_repair_rounds；
- ```json 围栏容忍（带 / 不带语言标注）；
- prompt 文件缺失 → PlannerError 且不触碰 LLM；
- LLM 异常 → PlannerError 包装原异常；
- 调用次数不超过 1+max_repair_rounds；
- P1 环境事实注入：事实追加在 system 末尾、缺省时 system 与提示词文件字节一致、
  修复轮沿用同一 system；
- 探索型子任务（2026-10 新增）：verify 留空的阶段是合法契约，解析与校验照常通过。
- research_goal 透传（2026-10 新增）：拒绝时可附带调研目标；缺失 / 非字符串 /
  空白视为未附带。

内联 FakeLLM，绝不触真实 LLM；纯内存测试，无临时文件。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from agent.task_plan import TaskPlan, validate_plan
from agent.task_planner import (
    PlannerError,
    TaskPlanner,
    describe_planning_environment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_PATH = REPO_ROOT / "prompt" / "task_plan_macro.prompt"


class FakeLLM:
    """内联假 LLM：只实现 TaskPlanner 依赖的 .chat(list[dict]) -> str。"""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            raise AssertionError("FakeLLM 收到超出预期的调用次数")
        return self.responses.pop(0)


class BoomLLM:
    """每次调用都抛异常的假 LLM。"""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict]) -> str:
        self.calls += 1
        raise RuntimeError("网络中断")


def valid_payload() -> dict:
    """admissible=true 的合法计划（db → backend → frontend）。"""
    return {
        "admissible": True,
        "goal": "交付带数据库的 Web 服务",
        "contracts": [
            {
                "id": "db",
                "title": "实现数据库层",
                "depends_on": [],
                "input": "从仓库现状出发，无上游交接物",
                "verify": {
                    "commands": ["python -m pytest tests/test_db.py"],
                    "artifacts": [
                        {
                            "path": "app/db.py",
                            "must_exist": True,
                            "contains": ["class Db"],
                        }
                    ],
                },
                "handoff": {
                    "items": ["变更文件清单：app/db.py", "数据表结构与访问接口签名"]
                },
                "budget": {"max_steps": 60, "max_cost_usd": None, "max_redispatch": 1},
            },
            {
                "id": "backend",
                "title": "实现后端接口",
                "depends_on": ["db"],
                "input": "消费 db 阶段交接的数据表结构与访问接口签名",
                "verify": {
                    "commands": ["python -m pytest tests/test_api.py"],
                    "artifacts": [],
                },
                "handoff": {"items": ["对外接口契约：/api/items", "测试结论"]},
                "budget": {"max_steps": 60, "max_cost_usd": None, "max_redispatch": 1},
            },
            {
                "id": "frontend",
                "title": "实现前端页面",
                "depends_on": ["backend"],
                "input": "消费 backend 阶段交接的 /api/items 接口契约",
                "verify": {
                    "commands": [],
                    "artifacts": [
                        {
                            "path": "web/index.html",
                            "must_exist": True,
                            "contains": ["/api/items"],
                        }
                    ],
                },
                "handoff": {"items": ["变更文件清单：web/index.html"]},
                "budget": {"max_steps": 45, "max_cost_usd": 2.0, "max_redispatch": 1},
            },
        ],
    }


def cyclic_payload() -> dict:
    """依赖成环（a → b → a）的非法计划，validate_plan 必然拒绝。"""
    return {
        "admissible": True,
        "goal": "g",
        "contracts": [
            {
                "id": "a",
                "title": "阶段 a",
                "depends_on": ["b"],
                "input": "i",
                "verify": {"commands": [], "artifacts": []},
                "handoff": {"items": []},
                "budget": {"max_steps": 60, "max_cost_usd": None, "max_redispatch": 1},
            },
            {
                "id": "b",
                "title": "阶段 b",
                "depends_on": ["a"],
                "input": "i",
                "verify": {"commands": [], "artifacts": []},
                "handoff": {"items": []},
                "budget": {"max_steps": 60, "max_cost_usd": None, "max_redispatch": 1},
            },
        ],
    }


def ghost_dependency_payload() -> dict:
    """depends_on 引用不存在 id 的计划，校验失败但可修复。"""
    payload = valid_payload()
    payload["contracts"][1]["depends_on"] = ["ghost"]
    return payload


class ValidPlanTest(unittest.TestCase):
    """合法计划：单次调用成功，计划与消息构造正确。"""

    def test_valid_plan_ok_and_topo_order(self):
        llm = FakeLLM([json.dumps(valid_payload(), ensure_ascii=False)])
        result = TaskPlanner(llm).plan("交付带数据库的 Web 服务")

        self.assertTrue(result.ok)
        self.assertIsInstance(result.plan, TaskPlan)
        self.assertEqual(result.rejection_reason, "")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(len(result.raw_outputs), 1)

        validation = validate_plan(result.plan)
        self.assertTrue(validation.ok)
        self.assertEqual(validation.topo_order, ["db", "backend", "frontend"])
        self.assertEqual(result.plan.goal, "交付带数据库的 Web 服务")
        self.assertEqual(len(result.plan.contracts), 3)
        self.assertEqual(result.plan.contracts[2].budget.max_steps, 45)
        self.assertIsNone(result.plan.contracts[0].budget.max_cost_usd)

    def test_message_construction(self):
        """system = 缺省提示词全文；user = 用户目标原文；修复不影响首轮消息。"""
        llm = FakeLLM([json.dumps(valid_payload(), ensure_ascii=False)])
        TaskPlanner(llm).plan("交付带数据库的 Web 服务")

        self.assertEqual(len(llm.calls), 1)
        first_call = llm.calls[0]
        self.assertEqual(first_call[0]["role"], "system")
        self.assertEqual(
            first_call[0]["content"], DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")
        )
        self.assertEqual(
            first_call[1], {"role": "user", "content": "交付带数据库的 Web 服务"}
        )

    def test_custom_prompt_path_is_used(self):
        """prompt_path 显式指定（含 Path 对象）时读取该文件作为 system 消息。"""
        # 任意一个仓库内的 prompt 文件，验证显式传入的 Path 会被读取。
        custom_path = REPO_ROOT / "prompt" / "tool_use.prompt"
        llm = FakeLLM([json.dumps(valid_payload(), ensure_ascii=False)])
        result = TaskPlanner(llm, prompt_path=custom_path).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(
            llm.calls[0][0]["content"], custom_path.read_text(encoding="utf-8")
        )


class EnvironmentFactsTest(unittest.TestCase):
    """P1 环境事实注入：让规划器按本机解释器 / 测试运行器写验收命令。

    为什么这组用例重要：规划器是干净无工具会话，探测不到环境，却要产出由执行器
    直接跑的 ``verify.commands``。此前它只能照提示词示例写 ``python -m pytest``，
    在本机（Store 占位符解释器 + 无 pytest）验收必挂——真跑战役实测踩过。
    """

    def test_describe_returns_facts_for_resolved_command(self):
        facts = describe_planning_environment(
            r"C:\Python312\python.exe"
        )

        self.assertTrue(facts)
        joined = "\n".join(facts)
        # 关键事实：解释器命令（必须原样可复制进验收命令）。
        self.assertIn(r"C:\Python312\python.exe", joined)
        # 关键规则：测试运行器统一 unittest；不要写 pytest 形态。
        self.assertIn("unittest", joined)
        self.assertIn("pytest", joined)
        # 每行都是 bullet（与 describe_shell_environment 的行格式一致）。
        for line in facts:
            self.assertTrue(line.startswith("- "), line)
        # 不含机器绝对仓库路径（事实段只讲环境，不讲本仓库位置）。
        self.assertNotIn(str(REPO_ROOT), joined)

    def test_describe_empty_command_yields_no_facts(self):
        """未解析出解释器 → 空列表（宁可不注入，也不给没有可执行内容的说明）。"""
        self.assertEqual(describe_planning_environment(""), [])
        self.assertEqual(describe_planning_environment("   "), [])
        self.assertEqual(describe_planning_environment(None), [])

    def test_facts_are_appended_to_system_prompt(self):
        facts = ["- 事实行一", "- 事实行二"]
        llm = FakeLLM([json.dumps(valid_payload(), ensure_ascii=False)])
        TaskPlanner(llm, env_facts=facts).plan("目标")

        content = llm.calls[0][0]["content"]
        prompt_text = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")
        # 纯追加：提示词正文原样在前（前缀稳定），事实段在末尾。
        self.assertTrue(content.startswith(prompt_text.rstrip()))
        self.assertIn("本机运行环境", content)
        self.assertIn("- 事实行一", content)
        self.assertIn("- 事实行二", content)
        self.assertLess(content.index("- 事实行一"), content.index("- 事实行二"))

    def test_no_facts_keeps_system_byte_identical(self):
        """缺省 / 空 / 全空白事实 → system 与提示词文件字节一致（既有契约不变）。"""
        prompt_text = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")
        for env_facts in (None, [], ["", "   "]):
            llm = FakeLLM([json.dumps(valid_payload(), ensure_ascii=False)])
            TaskPlanner(llm, env_facts=env_facts).plan("目标")

            self.assertEqual(llm.calls[0][0]["content"], prompt_text)

    def test_repair_round_reuses_same_system_with_facts(self):
        """修复轮沿用同一 system（含事实）——前缀稳定，事实不因重试丢失。"""
        llm = FakeLLM(
            [
                "这不是 JSON",
                json.dumps(valid_payload(), ensure_ascii=False),
            ]
        )
        result = TaskPlanner(
            llm, max_repair_rounds=1, env_facts=["- 事实行"]
        ).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(len(llm.calls), 2)
        for call in llm.calls:
            self.assertIn("- 事实行", call[0]["content"])
            self.assertEqual(call[0]["role"], "system")


class RejectionTest(unittest.TestCase):
    """准入拒绝（admissible=false）：不硬拆，原因透传。"""

    def test_admissible_false_passes_reason_through(self):
        reason = "目标偏探索，规划期无法固定各阶段的验收条件"
        llm = FakeLLM([json.dumps({"admissible": False, "reason": reason}, ensure_ascii=False)])
        result = TaskPlanner(llm).plan("随便探索一下这个仓库")

        self.assertFalse(result.ok)
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejection_reason, reason)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(len(result.raw_outputs), 1)

    def test_admissible_false_without_reason_uses_fallback(self):
        llm = FakeLLM(['{"admissible": false}'])
        result = TaskPlanner(llm).plan("目标")

        self.assertFalse(result.ok)
        self.assertTrue(result.rejection_reason)
        self.assertEqual(result.llm_calls, 1)


class RepairRoundTest(unittest.TestCase):
    """首轮失败 → 修复轮成功；修复消息含逐条错误与上一轮原输出。"""

    def test_invalid_json_repaired(self):
        first = "这不是 JSON，只是普通文本"
        second = json.dumps(valid_payload(), ensure_ascii=False)
        llm = FakeLLM([first, second])
        result = TaskPlanner(llm, max_repair_rounds=1).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.raw_outputs, [first, second])
        self.assertEqual(len(result.raw_outputs), 2)

        repair_user = llm.calls[1][1]["content"]
        self.assertIn("目标", repair_user)
        self.assertIn("不是合法 JSON", repair_user)
        self.assertIn(first, repair_user)

    def test_validation_failure_repaired(self):
        first = json.dumps(ghost_dependency_payload(), ensure_ascii=False)
        llm = FakeLLM([first, json.dumps(valid_payload(), ensure_ascii=False)])
        result = TaskPlanner(llm, max_repair_rounds=1).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(validate_plan(result.plan).topo_order, ["db", "backend", "frontend"])

        repair_user = llm.calls[1][1]["content"]
        self.assertIn("不存在的阶段 id", repair_user)
        self.assertIn("'ghost'", repair_user)
        self.assertIn(first, repair_user)

    def test_missing_admissible_field_repaired(self):
        llm = FakeLLM(['{"goal": "缺少 admissible"}', json.dumps(valid_payload(), ensure_ascii=False)])
        result = TaskPlanner(llm).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(result.llm_calls, 2)
        self.assertIn("admissible", llm.calls[1][1]["content"])


class PersistentFailureTest(unittest.TestCase):
    """连续失败：有界重试后返回 ok=False 与最后一轮校验错误。"""

    def test_persistent_validation_failure(self):
        bad = json.dumps(cyclic_payload(), ensure_ascii=False)
        llm = FakeLLM([bad, bad, bad])
        result = TaskPlanner(llm, max_repair_rounds=2).plan("目标")

        self.assertFalse(result.ok)
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejection_reason, "")
        self.assertEqual(result.llm_calls, 3)  # 1 + max_repair_rounds
        self.assertEqual(len(result.raw_outputs), 3)

        expected_errors = list(
            validate_plan(TaskPlan.from_dict(cyclic_payload())).errors
        )
        self.assertEqual(result.errors, expected_errors)
        self.assertIn("依赖成环", "\n".join(result.errors))

    def test_llm_calls_capped_at_one_plus_repair_rounds(self):
        llm = FakeLLM(["乱输出一", "乱输出二", "乱输出三", "乱输出四", "乱输出五"])
        result = TaskPlanner(llm, max_repair_rounds=1).plan("目标")

        self.assertFalse(result.ok)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(len(result.raw_outputs), 2)
        self.assertTrue(result.errors)

    def test_zero_repair_rounds_fails_fast(self):
        llm = FakeLLM(["不是 JSON"])
        result = TaskPlanner(llm, max_repair_rounds=0).plan("目标")

        self.assertFalse(result.ok)
        self.assertEqual(result.llm_calls, 1)
        self.assertIn("不是合法 JSON", "\n".join(result.errors))


class FenceToleranceTest(unittest.TestCase):
    """```json 围栏容忍：带 / 不带语言标注均能解析。"""

    def test_json_tagged_fence(self):
        payload_text = json.dumps(valid_payload(), ensure_ascii=False)
        llm = FakeLLM([f"```json\n{payload_text}\n```"])
        result = TaskPlanner(llm).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(result.llm_calls, 1)

    def test_plain_fence(self):
        payload_text = json.dumps(valid_payload(), ensure_ascii=False)
        llm = FakeLLM([f"```\n{payload_text}\n```"])
        result = TaskPlanner(llm).plan("目标")

        self.assertTrue(result.ok)
        self.assertEqual(result.llm_calls, 1)


class ErrorSurfaceTest(unittest.TestCase):
    """错误面：prompt 缺失 → PlannerError；LLM 异常 → 包装为 PlannerError。"""

    def test_missing_prompt_raises_planner_error_without_touching_llm(self):
        missing = REPO_ROOT / "tests" / "_no_such_prompt_dir" / "missing.prompt"
        llm = FakeLLM([])
        with self.assertRaises(PlannerError):
            TaskPlanner(llm, prompt_path=str(missing)).plan("目标")
        self.assertEqual(llm.calls, [])

    def test_llm_exception_wrapped_as_planner_error(self):
        boom = BoomLLM()
        with self.assertRaises(PlannerError) as caught:
            TaskPlanner(boom).plan("目标")
        self.assertEqual(boom.calls, 1)
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)


def exploratory_payload() -> dict:
    """含探索型子任务的合法计划（explore → implement）：探索型阶段 verify 留空。"""
    return {
        "admissible": True,
        "goal": "先调研现状再实现",
        "contracts": [
            {
                "id": "explore",
                "title": "调研仓库现状",
                "depends_on": [],
                "input": "从仓库现状出发，无上游交接物；要探索：现有模块结构",
                "verify": {"commands": [], "artifacts": []},
                "handoff": {"items": ["现状清单（结论）", "推荐落点（结论）"]},
                "budget": {"max_steps": 40, "max_cost_usd": None, "max_redispatch": 1},
            },
            {
                "id": "implement",
                "title": "实现功能",
                "depends_on": ["explore"],
                "input": "消费 explore 阶段交接的现状结论",
                "verify": {"commands": ["python -m unittest tests.test_x"], "artifacts": []},
                "handoff": {"items": ["变更文件清单"]},
                "budget": {"max_steps": 60, "max_cost_usd": None, "max_redispatch": 1},
            },
        ],
    }


class ExploratoryStageTest(unittest.TestCase):
    """探索型子任务（2026-10 新增）：verify 留空的阶段是合法契约。

    准入提示词允许「含探索型子任务的目标」（整体探索型目标仍拒绝）；探索型
    阶段的 verify 留空、handoff 照常规划——这里锁定该契约形态能被解析、通过
    确定性校验、正常进入派发（编排侧行为见 test_task_e2e.py 的端到端用例）。
    """

    def test_exploratory_stage_plan_ok(self):
        llm = FakeLLM([json.dumps(exploratory_payload(), ensure_ascii=False)])
        result = TaskPlanner(llm).plan("先调研现状再实现")

        self.assertTrue(result.ok)
        self.assertEqual(result.rejection_reason, "")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.llm_calls, 1)

        explore = result.plan.contracts[0]
        # 探索型阶段的契约形态：verify 留空、handoff 照常规划。
        self.assertEqual(explore.verify.commands, [])
        self.assertEqual(explore.verify.artifacts, [])
        self.assertEqual(
            explore.handoff.items, ["现状清单（结论）", "推荐落点（结论）"]
        )
        # 通过确定性校验：拓扑序正确，空 verify 不影响派发。
        validation = validate_plan(result.plan)
        self.assertTrue(validation.ok)
        self.assertEqual(validation.topo_order, ["explore", "implement"])


class ResearchGoalTest(unittest.TestCase):
    """research_goal 透传（2026-10 新增）：拒绝时可附带调研目标。

    拒绝形态支持可选 research_goal（"先做一轮调研就有可能让目标变得可规划"），
    编排器据此决定是否先派调研子任务再重新规划（见编排器侧测试）；缺失 / 非
    字符串 / 空白一律视为未附带——编排层不凭空编造调研目标。
    """

    def test_rejection_with_research_goal_passthrough(self):
        llm = FakeLLM(
            [
                json.dumps(
                    {
                        "admissible": False,
                        "reason": "缺少仓库现状事实",
                        "research_goal": "调研仓库现有模块结构",
                    },
                    ensure_ascii=False,
                )
            ]
        )
        result = TaskPlanner(llm).plan("重构仓库 CLI")

        self.assertFalse(result.ok)
        self.assertEqual(result.rejection_reason, "缺少仓库现状事实")
        self.assertEqual(result.research_goal, "调研仓库现有模块结构")
        self.assertEqual(result.llm_calls, 1)

    def test_rejection_without_research_goal_stays_empty(self):
        llm = FakeLLM(
            [json.dumps({"admissible": False, "reason": "目标偏探索"}, ensure_ascii=False)]
        )
        result = TaskPlanner(llm).plan("随便探索一下这个仓库")

        self.assertFalse(result.ok)
        self.assertEqual(result.rejection_reason, "目标偏探索")
        self.assertEqual(result.research_goal, "")

    def test_non_string_or_blank_research_goal_treated_as_absent(self):
        for bad in (123, "   "):
            llm = FakeLLM(
                [
                    json.dumps(
                        {"admissible": False, "reason": "r", "research_goal": bad},
                        ensure_ascii=False,
                    )
                ]
            )
            result = TaskPlanner(llm).plan("目标")
            self.assertFalse(result.ok)
            self.assertEqual(
                result.research_goal, "", f"research_goal={bad!r} 应视为未附带"
            )


if __name__ == "__main__":
    unittest.main()
