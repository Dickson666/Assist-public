"""任务计划数据结构与计划校验器测试（M3 T1，agent/task_plan.py）。

覆盖：
- 合法计划：topo_order 正确、同构输入结果确定（平局按声明顺序打破）；
- 依赖成环（A→B→A）、自依赖、引用不存在 id、重复 id、空 id 的拒绝；
- TaskPlan / TaskContract 及嵌套类型 to_dict → from_dict JSON 往返无损。

纯内存测试：无 I/O、无 LLM 调用。
"""

import unittest

from agent.task_plan import (
    ArtifactCheck,
    HandoffSpec,
    PlanValidation,
    TaskBudget,
    TaskContract,
    TaskPlan,
    VerifySpec,
    validate_plan,
    add_contract,
    remove_contract,
    add_dependency,
    remove_dependency,
    set_frozen,
)


def make_contract(
    cid: str,
    depends_on: list[str] | None = None,
    *,
    title: str = "",
    commands: list[str] | None = None,
    artifacts: list[ArtifactCheck] | None = None,
    handoff_items: list[str] | None = None,
    budget: TaskBudget | None = None,
) -> TaskContract:
    """构造测试用契约（非默认字段只在显式给出时设置）。"""
    return TaskContract(
        id=cid,
        title=title or f"阶段 {cid}",
        depends_on=list(depends_on or []),
        input=f"输入：{cid}",
        verify=VerifySpec(
            commands=list(commands or []),
            artifacts=list(artifacts or []),
        ),
        handoff=HandoffSpec(items=list(handoff_items or [])),
        budget=budget or TaskBudget(),
    )


def sample_plan() -> TaskPlan:
    """带完整非默认字段的合法计划（db → backend → frontend，用于往返测试）。"""
    return TaskPlan(
        goal="交付带数据库的 Web 服务",
        contracts=[
            make_contract(
                "db",
                title="实现数据库层",
                artifacts=[ArtifactCheck(path="app/db.py", contains=["class Db"])],
                handoff_items=["变更文件清单：app/db.py"],
                budget=TaskBudget(max_steps=30, max_cost_usd=1.5, max_redispatch=1),
            ),
            make_contract(
                "backend",
                depends_on=["db"],
                commands=["python -m pytest tests/test_api.py"],
                handoff_items=["对外接口契约：/api/items"],
            ),
            make_contract(
                "frontend",
                depends_on=["backend"],
                title="实现前端页面",
            ),
        ],
    )


class ValidPlanTest(unittest.TestCase):
    """合法计划：拓扑序正确且确定。"""

    def test_topo_order_respects_dependencies(self):
        plan = TaskPlan(
            goal="g",
            contracts=[
                make_contract("frontend", depends_on=["backend"]),
                make_contract("backend", depends_on=["db"]),
                make_contract("db"),
            ],
        )
        result = validate_plan(plan)
        self.assertTrue(result.ok)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.topo_order, ["db", "backend", "frontend"])

    def test_tie_broken_by_declaration_order(self):
        """同入度时按 contracts 声明顺序打破平局。"""
        plan = TaskPlan(
            goal="g",
            contracts=[
                make_contract("c", depends_on=["a", "b"]),
                make_contract("b"),
                make_contract("a"),
            ],
        )
        result = validate_plan(plan)
        self.assertTrue(result.ok)
        self.assertEqual(result.topo_order, ["b", "a", "c"])

    def test_deterministic_for_isomorphic_inputs(self):
        """同构输入（仅实例不同）得到完全相同的 topo_order。"""
        contracts = [
            make_contract("c", depends_on=["a", "b"]),
            make_contract("b", depends_on=["a"]),
            make_contract("a"),
        ]
        first = validate_plan(TaskPlan(goal="g", contracts=list(contracts)))
        second = validate_plan(TaskPlan(goal="g", contracts=list(contracts)))
        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(first.topo_order, second.topo_order)
        self.assertEqual(first.topo_order, ["a", "b", "c"])

    def test_empty_plan_is_valid(self):
        result = validate_plan(TaskPlan(goal="空计划"))
        self.assertTrue(result.ok)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.topo_order, [])


class InvalidPlanTest(unittest.TestCase):
    """非法计划：逐类拒绝，错误含定位、topo_order 为空。"""

    def assert_rejected(
        self, result: PlanValidation, error_count: int, *fragments: str
    ) -> None:
        self.assertFalse(result.ok)
        self.assertEqual(result.topo_order, [])
        self.assertEqual(len(result.errors), error_count)
        joined = "\n".join(result.errors)
        for fragment in fragments:
            self.assertIn(fragment, joined)

    def test_cycle_rejected(self):
        plan = TaskPlan(
            goal="g",
            contracts=[
                make_contract("a", depends_on=["b"]),
                make_contract("b", depends_on=["a"]),
            ],
        )
        self.assert_rejected(validate_plan(plan), 1, "依赖成环")

    def test_self_dependency_rejected(self):
        plan = TaskPlan(goal="g", contracts=[make_contract("a", depends_on=["a"])])
        self.assert_rejected(validate_plan(plan), 1, "自依赖", "'a'")

    def test_unknown_dependency_rejected(self):
        plan = TaskPlan(
            goal="g",
            contracts=[make_contract("a", depends_on=["ghost"])],
        )
        self.assert_rejected(validate_plan(plan), 1, "不存在的阶段 id", "'ghost'")

    def test_duplicate_id_rejected(self):
        plan = TaskPlan(
            goal="g",
            contracts=[make_contract("a"), make_contract("a")],
        )
        self.assert_rejected(validate_plan(plan), 1, "重复声明")

    def test_empty_id_rejected(self):
        plan = TaskPlan(goal="g", contracts=[make_contract("")])
        self.assert_rejected(validate_plan(plan), 1, "id 为空")


class RoundTripTest(unittest.TestCase):
    """to_dict → from_dict JSON 往返无损。"""

    def test_task_plan_round_trip(self):
        plan = sample_plan()
        restored = TaskPlan.from_dict(plan.to_dict())
        self.assertEqual(restored, plan)
        self.assertEqual(restored.to_dict(), plan.to_dict())

    def test_task_contract_round_trip(self):
        contract = sample_plan().contracts[0]
        restored = TaskContract.from_dict(contract.to_dict())
        self.assertEqual(restored, contract)

    def test_nested_types_round_trip(self):
        for value in (
            ArtifactCheck(path="a/b.py", must_exist=False, contains=["x", "y"]),
            VerifySpec(commands=["echo hi"], artifacts=[ArtifactCheck(path="a.py")]),
            HandoffSpec(items=["清单", "接口"]),
            TaskBudget(max_steps=10, max_cost_usd=0.5, max_redispatch=0),
        ):
            restored = type(value).from_dict(value.to_dict())
            self.assertEqual(restored, value)
            self.assertIsInstance(restored, type(value))

    def test_from_dict_defaults_for_missing_fields(self):
        contract = TaskContract.from_dict({"id": "db", "title": "数据库"})
        self.assertEqual(contract, TaskContract(id="db", title="数据库"))
        self.assertEqual(contract.verify, VerifySpec())
        self.assertEqual(contract.budget, TaskBudget())


class PureFunctionTest(unittest.TestCase):
    """任务计划纯函数测试：增删改依赖、冻结状态等。"""

    def setUp(self) -> None:
        # 创建一个基础计划：A -> B -> C
        self.contract_a = TaskContract(
            id="A", title="Task A", depends_on=[], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget()
        )
        self.contract_b = TaskContract(
            id="B", title="Task B", depends_on=["A"], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget()
        )
        self.contract_c = TaskContract(
            id="C", title="Task C", depends_on=["B"], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget()
        )
        self.plan = TaskPlan(goal="测试目标", contracts=[self.contract_a, self.contract_b, self.contract_c])

    def test_add_contract_success(self):
        new_contract = TaskContract(
            id="D", title="Task D", depends_on=[], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget()
        )
        new_plan = add_contract(self.plan, new_contract)
        self.assertEqual(len(new_plan.contracts), 4)
        self.assertIn(new_contract, new_plan.contracts)
        # 原计划不变
        self.assertEqual(len(self.plan.contracts), 3)

    def test_add_contract_duplicate_id(self):
        duplicate_contract = TaskContract(
            id="A", title="Duplicate A", depends_on=[], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget()
        )
        with self.assertRaises(ValueError) as ctx:
            add_contract(self.plan, duplicate_contract)
        self.assertIn("already exists", str(ctx.exception))

    def test_remove_contract_success(self):
        new_plan = remove_contract(self.plan, "B")
        self.assertEqual(len(new_plan.contracts), 2)
        self.assertEqual([c.id for c in new_plan.contracts], ["A", "C"])
        # B 应该被移除，且 A 和 C 的 depends_on 应该被清理
        # A 依赖 []（未变）
        # C 原来依赖 ["B"]，现在应该依赖 []
        self.assertEqual(new_plan.contracts[0].depends_on, [])
        self.assertEqual(new_plan.contracts[1].depends_on, [])
        # 原计划不变
        self.assertEqual(len(self.plan.contracts), 3)

    def test_remove_contract_nonexistent(self):
        with self.assertRaises(ValueError) as ctx:
            remove_contract(self.plan, "Z")
        self.assertIn("not found", str(ctx.exception))

    def test_remove_contract_frozen(self):
        # 冻结合同 B
        frozen_b = TaskContract(
            id="B", title="Task B", depends_on=["A"], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget(), frozen=True
        )
        # 创建一个包含冻结合同的计划
        plan_frozen = TaskPlan(goal="测试目标", contracts=[self.contract_a, frozen_b, self.contract_c])
        with self.assertRaises(ValueError) as ctx:
            remove_contract(plan_frozen, "B")
        self.assertIn("frozen", str(ctx.exception))

    def test_add_dependency_success(self):
        # 添加一个新依赖：C 依赖 A（使得 A -> B -> C 和 A -> C）
        new_plan = add_dependency(self.plan, "C", "A")
        # 查找 C 合同
        contracts_by_id = {c.id: c for c in new_plan.contracts}
        self.assertIn("A", contracts_by_id["C"].depends_on)
        self.assertIn("B", contracts_by_id["C"].depends_on)  # 原有依赖保留
        # 原计划不变
        contracts_by_id_orig = {c.id: c for c in self.plan.contracts}
        self.assertEqual(contracts_by_id_orig["C"].depends_on, ["B"])

    def test_add_dependency_already_exists(self):
        # 已经存在 B 依赖 A
        new_plan = add_dependency(self.plan, "B", "A")
        # 应该返回原计划（不变）
        self.assertEqual(new_plan, self.plan)

    def test_add_dependency_self_loop(self):
        with self.assertRaises(ValueError) as ctx:
            add_dependency(self.plan, "A", "A")
        self.assertIn("self-dependency", str(ctx.exception))

    def test_add_dependency_nonexistent(self):
        with self.assertRaises(ValueError) as ctx:
            add_dependency(self.plan, "Z", "A")
        self.assertIn("not found", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            add_dependency(self.plan, "A", "Z")
        self.assertIn("not found", str(ctx.exception))

    def test_add_dependency_creates_cycle(self):
        # 添加依赖 B -> C 会导致环：B -> C -> B
        # 现有依赖：A -> B -> C（即 B 依赖 A，C 依赖 B）
        # 加上 B 依赖 C 形成环
        with self.assertRaises(ValueError) as ctx:
            add_dependency(self.plan, "B", "C")
        self.assertIn("invalid plan after adding dependency", str(ctx.exception))

    def test_add_dependency_frozen_src(self):
        # 冻结源合同 B
        frozen_b = TaskContract(
            id="B", title="Task B", depends_on=["A"], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget(), frozen=True
        )
        plan_frozen = TaskPlan(goal="测试目标", contracts=[self.contract_a, frozen_b, self.contract_c])
        with self.assertRaises(ValueError) as ctx:
            add_dependency(plan_frozen, "B", "C")  # 试图修改 B 的 depends_on
        self.assertIn("frozen", str(ctx.exception))

    def test_remove_dependency_success(self):
        # 移除现有依赖：B 依赖 A
        new_plan = remove_dependency(self.plan, "B", "A")
        contracts_by_id = {c.id: c for c in new_plan.contracts}
        self.assertEqual(contracts_by_id["B"].depends_on, [])
        # 其他合同不变
        self.assertEqual(contracts_by_id["A"].depends_on, [])
        self.assertEqual(contracts_by_id["C"].depends_on, ["B"])
        # 原计划不变
        contracts_by_id_orig = {c.id: c for c in self.plan.contracts}
        self.assertEqual(contracts_by_id_orig["B"].depends_on, ["A"])

    def test_remove_dependency_nonexistent(self):
        with self.assertRaises(ValueError) as ctx:
            remove_dependency(self.plan, "B", "C")
        self.assertIn("does not exist", str(ctx.exception))

    def test_remove_dependency_frozen_src(self):
        frozen_b = TaskContract(
            id="B", title="Task B", depends_on=["A"], input="", verify=VerifySpec(),
            handoff=HandoffSpec(), budget=TaskBudget(), frozen=True
        )
        plan_frozen = TaskPlan(goal="测试目标", contracts=[self.contract_a, frozen_b, self.contract_c])
        with self.assertRaises(ValueError) as ctx:
            remove_dependency(plan_frozen, "B", "A")
        self.assertIn("frozen", str(ctx.exception))

    def test_set_frozen_success(self):
        new_plan = set_frozen(self.plan, "B", True)
        contracts_by_id = {c.id: c for c in new_plan.contracts}
        self.assertTrue(contracts_by_id["B"].frozen)
        # 其他合同不变
        self.assertFalse(contracts_by_id["A"].frozen)
        self.assertFalse(contracts_by_id["C"].frozen)
        # 原计划不变
        self.assertFalse(self.plan.contracts[1].frozen)

    def test_set_frozen_already_frozen(self):
        # 先冻结
        plan_frozen = set_frozen(self.plan, "B", True)
        # 再次设置为 True 应该返回同一个计划（无变化）
        newer_plan = set_frozen(plan_frozen, "B", True)
        self.assertEqual(newer_plan, plan_frozen)

    def test_set_frozen_nonexistent(self):
        with self.assertRaises(ValueError) as ctx:
            set_frozen(self.plan, "Z", True)
        self.assertIn("not found", str(ctx.exception))

    def test_set_frozen_cannot_unfreeze(self):
        """frozen 是单向闸：已冻结的契约不能被解冻（否则护栏可被一条 op 拆掉）。"""
        plan_frozen = set_frozen(self.plan, "B", True)
        with self.assertRaises(ValueError) as ctx:
            set_frozen(plan_frozen, "B", False)
        self.assertIn("frozen", str(ctx.exception))

    def test_frozen_survives_json_roundtrip(self):
        """frozen 随 to_dict → from_dict 往返不丢（§11 恢复依赖这一点）。"""
        plan_frozen = set_frozen(self.plan, "B", True)
        restored = TaskPlan.from_dict(plan_frozen.to_dict())
        self.assertEqual(
            {c.id: c.frozen for c in restored.contracts},
            {"A": False, "B": True, "C": False},
        )


if __name__ == "__main__":
    unittest.main()
