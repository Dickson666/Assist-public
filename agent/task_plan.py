"""任务计划数据结构与计划校验器（M3，AGENTS.md）。

本模块是任务编排重写的纯数据层：

- ``TaskPlan`` / ``TaskContract`` 及其嵌套类型：计划数据即 DAG（§3.3），
  每个宏观阶段一份 ``TaskContract``（§5），``depends_on`` 声明调度依赖；
- ``validate_plan``：计划校验器纯函数——对 Planner 产出做拓扑排序，
  有环直接拒绝（"无回环"是机械保证而非提示词约定，§3.3 / §13）；
- 全部类型提供 ``to_dict`` / ``from_dict``，JSON 往返无损（§11 恢复与
  持久化的数据基础）；
- ``truncate_text``：共享的文本截断工具（2026-10 随编排器拆分引入，见其
  docstring）。

硬边界：仅标准库、无 I/O、无 LLM 调用、无副作用——纯数据与纯函数。
风格参考 ``旧版实现``（frozen dataclass + asdict）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence


def truncate_text(text: str, limit: int) -> str:
    """截断过长文本（尾部加省略号），保证 note / 摘要长度有界。

    放在**最低层数据模块**（2026-10 随编排器拆分引入）：记录层（task_records）、
    交接注入（task_handoff）、调研读回（task_research）与编排器都要用，而
    task_records ↔ task_handoff 存在类型互依（记录层引用 CompletionBrief），
    放任何一侧都会成环——task_plan 不依赖任何 task_* 模块，是唯一的公共下层。
    """
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


# ---------- 契约的文本渲染（一处定义，四处调用） ----------------------------
# 同一份契约在四处被渲染给模型看：交接生成 prompt（task_handoff）、
# 把控 user 内容（task_govern）、任务执行 prompt（task_session）、
# `task action=detail section=scope`（agent_tools.task_tools）。四处**排版风格
# 不同是有意的**（有的要一行概览、有的要逐条编号、有的要 Markdown 列表），但
# "契约里写了什么"必须来自同一处——否则上游给 `ArtifactCheck` 加一个字段，就得
# 记得同时改四个渲染点，漏一处就静默漂移。


def handoff_item_lines(items: Sequence[str]) -> list[str]:
    """`handoff.items` 的编号行（`  1. 条目`）——三处渲染共用同一份编号排版。"""
    return [f"  {index}. {item}" for index, item in enumerate(items, start=1)]


def artifact_requirement_text(check: ArtifactCheck) -> str:
    """单个产物断言的**语义**文本：`必须存在` / `必须包含子串 a、b`。

    返回语义片段而不是成品排版：调用方按自己的风格拼分隔符与前后缀。
    **新增 `ArtifactCheck` 字段时只改这里**，四处渲染自动带上。
    """
    parts: list[str] = []
    if check.must_exist:
        parts.append("必须存在")
    if check.contains:
        parts.append("必须包含子串 " + "、".join(str(item) for item in check.contains))
    return "，".join(parts)


def verify_spec_summary(
    spec: VerifySpec,
    *,
    command_label: str = "命令",
    artifact_label: str = "产物",
) -> str:
    """`verify` 的一行概览（命令与产物断言用「；」串起来）；两条都空时返回空串。

    给"要一行概览"的两处用（交接生成 prompt、把控 user 内容）。它们是同一份拼接，
    只差标签词（「验收命令」vs「命令」），因此标签做成参数而不是各写一遍。
    """
    parts: list[str] = []
    if spec.commands:
        parts.append(f"{command_label}：" + "；".join(spec.commands))
    if spec.artifacts:
        parts.append(
            f"{artifact_label}：" + "；".join(item.path for item in spec.artifacts)
        )
    return "；".join(parts)


@dataclass(frozen=True)
class ArtifactCheck:
    """产物断言：对某相对路径的确定性检查（§5 verify.artifacts）。"""

    # 相对仓库根的 POSIX 斜杠路径（如 "app/db.py"）。
    path: str
    # 产物文件是否必须存在。
    must_exist: bool = True
    # 文本文件必须包含的子串（可选；用于断言契约字段齐全）。
    contains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ArtifactCheck":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            path=payload.get("path", ""),
            must_exist=payload.get("must_exist", True),
            contains=list(payload.get("contains") or []),
        )


@dataclass(frozen=True)
class VerifySpec:
    """确定性验收条件（§5 / §9）：命令 + 产物断言，回答"做完没"。"""

    # 逐条执行的 shell 命令，退出码 0 即通过（如 "python -m pytest tests/test_api.py"）。
    commands: list[str] = field(default_factory=list)
    # 产物断言列表，由确定性验收器逐条检查。
    artifacts: list[ArtifactCheck] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "VerifySpec":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            commands=list(payload.get("commands") or []),
            artifacts=[
                item if isinstance(item, ArtifactCheck) else ArtifactCheck.from_dict(item)
                for item in (payload.get("artifacts") or [])
            ],
        )


@dataclass(frozen=True)
class HandoffSpec:
    """交接物契约（§5 / §7）：给下一阶段的内容清单，必须可据此行动。"""

    # 交接物条目（变更文件清单 / 对外接口契约 / 测试结论 / 未完成事项 / 下一阶段注意点）。
    items: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "HandoffSpec":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(items=list(payload.get("items") or []))


@dataclass(frozen=True)
class TaskBudget:
    """任务级预算（§5 / §10），防死循环的硬约束。"""

    # 单任务最大步数（LoopEngine 工具循环步数上限）。
    max_steps: int = 60
    # 成本上限（美元）；None 表示不设成本上限。
    max_cost_usd: float | None = None
    # v1 返工重派上限：每任务至多 1 次（§8，不计回边）。
    max_redispatch: int = 1

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TaskBudget":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            max_steps=payload.get("max_steps", 60),
            max_cost_usd=payload.get("max_cost_usd"),
            max_redispatch=payload.get("max_redispatch", 1),
        )


@dataclass(frozen=True)
class TaskContract:
    """阶段契约（§5）：Planner 为每个宏观阶段生成的一份"任务说明 + 验收 + 预算"。"""

    # 阶段标识（如 "db" / "backend"），计划内唯一。
    id: str
    # 宏观目标一句话（如"实现后端代码"）。
    title: str
    # 依赖的上游阶段 id 列表；计划校验器据此做拓扑排序，有环拒绝（§3.3）。
    depends_on: list[str] = field(default_factory=list)
    # 前置知识说明（上游交接物引用/摘要，细节按需读文件）。
    input: str = ""
    # 可检查验收条件（命令 + 产物断言），不是含糊表述（§5 / §9）。
    verify: VerifySpec = field(default_factory=VerifySpec)
    # 交接物契约：给下一阶段的内容清单与格式（§5 / §7）。
    handoff: HandoffSpec = field(default_factory=HandoffSpec)
    # 任务级预算（max_steps / cost 上限 / 重派上限）。
    budget: TaskBudget = field(default_factory=TaskBudget)
    # 是否已冻结（验收接受后不许编辑）。
    frozen: bool = False

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，嵌套类型自动深转换）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TaskContract":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        verify = payload.get("verify") or {}
        handoff = payload.get("handoff") or {}
        budget = payload.get("budget") or {}
        return cls(
            id=payload.get("id", ""),
            title=payload.get("title", ""),
            depends_on=list(payload.get("depends_on") or []),
            input=payload.get("input", ""),
            verify=verify if isinstance(verify, VerifySpec) else VerifySpec.from_dict(verify),
            handoff=handoff if isinstance(handoff, HandoffSpec) else HandoffSpec.from_dict(handoff),
            budget=budget if isinstance(budget, TaskBudget) else TaskBudget.from_dict(budget),
            frozen=bool(payload.get("frozen", False)),
        )


@dataclass(frozen=True)
class TaskPlan:
    """任务计划（§3 / §5）：一个用户目标 + 按功能阶段切分的宏观契约 DAG。"""

    # 用户目标（宏观一句话）。
    goal: str
    # 宏观阶段契约列表，数量 3~5 量级（§3.3 宏观粒度）。
    contracts: list[TaskContract] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，嵌套类型自动深转换）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TaskPlan":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            goal=payload.get("goal", ""),
            contracts=[
                item if isinstance(item, TaskContract) else TaskContract.from_dict(item)
                for item in (payload.get("contracts") or [])
            ],
        )


@dataclass(frozen=True)
class PlanValidation:
    """计划校验结果。

    ``ok`` 为 True 时 ``topo_order`` 是确定性拓扑序（平局按 contracts 声明
    顺序打破）；任一错误存在时 ``ok`` 为 False 且 ``topo_order`` 为空。
    """

    # 计划是否合法（无任何错误）。
    ok: bool
    # 每条一句话、含定位（含契约 id / 引用 id）。
    errors: list[str] = field(default_factory=list)
    # 合法时的拓扑序；非法时为空。
    topo_order: list[str] = field(default_factory=list)


def validate_plan(plan: TaskPlan) -> PlanValidation:
    """校验 ``TaskPlan`` 并做 Kahn 拓扑排序（§3.3，纯函数）。

    检查项：
    - id 为空 / 重复声明；
    - ``depends_on`` 引用不存在的阶段 id；
    - 自依赖；
    - 依赖成环（A→B→A 及更长的环）。

    合法时返回确定性 ``topo_order``（同入度平局按 contracts 声明顺序打破）；
    非法时 ``ok=False``、``topo_order`` 为空、``errors`` 逐条含定位。
    """
    errors: list[str] = []
    contracts = plan.contracts
    declared_ids = [contract.id for contract in contracts]

    # 1) 空 id / 重复 id（known = 非空且首次声明的 id 集合）。
    known: set[str] = set()
    for index, contract in enumerate(contracts):
        if not contract.id:
            errors.append(
                f"contracts[{index}]（title={contract.title!r}）的 id 为空，"
                "每个阶段契约必须有非空 id。"
            )
        elif contract.id in known:
            errors.append(
                f"contracts[{index}] 的阶段 id {contract.id!r} 重复声明，id 必须唯一。"
            )
        else:
            known.add(contract.id)

    # 2) 引用不存在的 id / 自依赖。
    for index, contract in enumerate(contracts):
        for dep in contract.depends_on:
            if dep == contract.id:
                errors.append(f"契约 {contract.id!r} 依赖自身（自依赖），构成回环。")
            elif dep not in known:
                errors.append(
                    f"契约 {contract.id!r} 的 depends_on 引用了不存在的阶段 id {dep!r}。"
                )

    # 3) Kahn 拓扑排序（去重边；平局按声明顺序打破），剩余节点即环成员。
    declaration_index: dict[str, int] = {}
    for index, cid in enumerate(declared_ids):
        if cid and cid not in declaration_index:
            declaration_index[cid] = index
    indegree: dict[str, int] = {cid: 0 for cid in known}
    adjacency: dict[str, set[str]] = {cid: set() for cid in known}
    for contract in contracts:
        cid = contract.id
        if cid not in known:
            continue
        for dep in contract.depends_on:
            if dep in known and dep != cid and cid not in adjacency[dep]:
                adjacency[dep].add(cid)
                indegree[cid] += 1
    order: list[str] = []
    remaining = set(known)
    while remaining:
        ready = [cid for cid in remaining if indegree[cid] == 0]
        if not ready:
            cycle = sorted(remaining, key=declaration_index.__getitem__)
            errors.append(
                "依赖成环，无法拓扑排序；涉及阶段："
                + "、".join(repr(cid) for cid in cycle)
                + "。"
            )
            break
        ready.sort(key=declaration_index.__getitem__)
        node = ready[0]
        order.append(node)
        remaining.discard(node)
        for successor in adjacency[node]:
            indegree[successor] -= 1

    return PlanValidation(ok=not errors, errors=errors, topo_order=order if not errors else [])


def add_contract(plan: TaskPlan, contract: TaskContract) -> TaskPlan:
    """返回新的 TaskPlan，在其中加入 contract；id 已存在 → raise ValueError"""
    if any(c.id == contract.id for c in plan.contracts):
        raise ValueError(f"contract id {contract.id} already exists")
    new_contracts = list(plan.contracts) + [contract]
    new_plan = TaskPlan(goal=plan.goal, contracts=new_contracts)
    validation = validate_plan(new_plan)
    if not validation.ok:
        raise ValueError("invalid plan after adding contract")
    return new_plan


def remove_contract(plan: TaskPlan, contract_id: str) -> TaskPlan:
    """返回新的 TaskPlan，在其中移除 id 为 contract_id 的契约；
    id 不存在 → raise ValueError；
    删掉该节点后，必须同时清理所有其它节点对它的 depends_on 引用"""
    # Find index of contract to remove
    idx = None
    for i, c in enumerate(plan.contracts):
        if c.id == contract_id:
            idx = i
            break
    if idx is None:
        raise ValueError(f"contract id {contract_id} not found")
    # If the contract is frozen, refuse to remove
    if plan.contracts[idx].frozen:
        raise ValueError(f"contract {contract_id} is frozen and cannot be removed")
    # Build new contracts list without the removed one
    new_contracts = [c for i, c in enumerate(plan.contracts) if i != idx]
    # For each remaining contract, remove contract_id from depends_on
    cleaned_contracts = []
    for c in new_contracts:
        if contract_id in c.depends_on:
            new_deps = [d for d in c.depends_on if d != contract_id]
            cleaned_contracts.append(
                TaskContract(
                    id=c.id,
                    title=c.title,
                    depends_on=new_deps,
                    input=c.input,
                    verify=c.verify,
                    handoff=c.handoff,
                    budget=c.budget,
                    frozen=c.frozen,
                )
            )
        else:
            cleaned_contracts.append(c)
    new_plan = TaskPlan(goal=plan.goal, contracts=cleaned_contracts)
    validation = validate_plan(new_plan)
    if not validation.ok:
        raise ValueError("invalid plan after removing contract")
    return new_plan


def add_dependency(plan: TaskPlan, src_id: str, dst_id: str) -> TaskPlan:
    """语义是**让 src_id 依赖 dst_id**
    （即把 dst_id 追加进 src_id 的 depends_on）。
    src/dst 不存在、src==dst、或该边已存在时按下列规则处理：
    不存在或自环 → raise ValueError；已存在 → 原样返回"""
    # Check existence
    src_contract = None
    dst_contract = None
    for c in plan.contracts:
        if c.id == src_id:
            src_contract = c
        if c.id == dst_id:
            dst_contract = c
    if src_contract is None:
        raise ValueError(f"source contract id {src_id} not found")
    if dst_contract is None:
        raise ValueError(f"destination contract id {dst_id} not found")
    if src_id == dst_id:
        raise ValueError(f"self-dependency not allowed for {src_id}")
    # If the edge already exists, return the plan unchanged
    if dst_id in src_contract.depends_on:
        return plan
    # 冻结即不可变：这条边改写的是 src 的 depends_on，dst 只是引用目标，无需冻结检查。
    if src_contract.frozen:
        raise ValueError(f"source contract {src_id} is frozen and cannot be modified")
    # Build new contracts with updated depends_on for src_contract
    new_contracts = []
    for c in plan.contracts:
        if c.id == src_id:
            new_deps = list(c.depends_on) + [dst_id]
            new_contracts.append(
                TaskContract(
                    id=c.id,
                    title=c.title,
                    depends_on=new_deps,
                    input=c.input,
                    verify=c.verify,
                    handoff=c.handoff,
                    budget=c.budget,
                    frozen=c.frozen,
                )
            )
        else:
            new_contracts.append(c)
    new_plan = TaskPlan(goal=plan.goal, contracts=new_contracts)
    validation = validate_plan(new_plan)
    if not validation.ok:
        raise ValueError("invalid plan after adding dependency")
    return new_plan


def remove_dependency(plan: TaskPlan, src_id: str, dst_id: str) -> TaskPlan:
    """从 src_id.depends_on 中移除 dst_id；
    该边不存在 → raise ValueError"""
    src_contract = None
    for c in plan.contracts:
        if c.id == src_id:
            src_contract = c
            break
    if src_contract is None:
        raise ValueError(f"source contract id {src_id} not found")
    if dst_id not in src_contract.depends_on:
        raise ValueError(f"dependency from {src_id} to {dst_id} does not exist")
    if src_contract.frozen:
        raise ValueError(f"source contract {src_id} is frozen and cannot be modified")
    # Build new contracts with updated depends_on for src_contract
    new_contracts = []
    for c in plan.contracts:
        if c.id == src_id:
            new_deps = [d for d in c.depends_on if d != dst_id]
            new_contracts.append(
                TaskContract(
                    id=c.id,
                    title=c.title,
                    depends_on=new_deps,
                    input=c.input,
                    verify=c.verify,
                    handoff=c.handoff,
                    budget=c.budget,
                    frozen=c.frozen,
                )
            )
        else:
            new_contracts.append(c)
    new_plan = TaskPlan(goal=plan.goal, contracts=new_contracts)
    validation = validate_plan(new_plan)
    if not validation.ok:
        raise ValueError("invalid plan after removing dependency")
    return new_plan


def set_frozen(plan: TaskPlan, contract_id: str, frozen: bool) -> TaskPlan:
    """设置 contract 的 frozen 状态；
    如果 contract 不存在 → raise ValueError"""
    # Find the contract
    target_contract = None
    for c in plan.contracts:
        if c.id == contract_id:
            target_contract = c
            break
    if target_contract is None:
        raise ValueError(f"contract id {contract_id} not found")
    # 同值幂等：不产生新对象（编排器对刚接受任务的自动冻结依赖这一点，可无条件调用）。
    if target_contract.frozen == frozen:
        return plan
    # 走到这里意味着要"改变"一个已冻结的契约——唯一可能是解冻，这正是护栏要挡的：
    # 否则模型可以用一条 set_frozen(id, false) 的 op 拆掉护栏再删改已验收的阶段。
    if target_contract.frozen:
        raise ValueError(f"contract {contract_id} is frozen and cannot be modified")
    new_contracts = []
    for c in plan.contracts:
        if c.id == contract_id:
            new_contracts.append(
                TaskContract(
                    id=c.id,
                    title=c.title,
                    depends_on=c.depends_on,
                    input=c.input,
                    verify=c.verify,
                    handoff=c.handoff,
                    budget=c.budget,
                    frozen=frozen,
                )
            )
        else:
            new_contracts.append(c)
    new_plan = TaskPlan(goal=plan.goal, contracts=new_contracts)
    validation = validate_plan(new_plan)
    if not validation.ok:
        raise ValueError("invalid plan after setting frozen")
    return new_plan


def apply_edit_ops(plan: TaskPlan, ops: list, *, max_edits: int) -> tuple[TaskPlan, int]:
    """把模型输出的计划编辑 op 列表逐条应用；返回 ``(新计划, 实际计数)``。

    动态改写剩余计划（``task.plan_editing``）的**应用侧**（2026-10 随编排器拆分
    从 ``_dispatch`` 内联块移入；计数口径与原实现逐行为一致）：

    - 只认五种 op（``add_dependency`` / ``remove_dependency`` / ``add_contract`` /
      ``remove_contract`` / ``set_frozen``）；非 dict 条目与未知 op 类型跳过；
    - 编辑原语对非法计划（成环 / 编辑冻结阶段）抛 ``ValueError``——该条跳过、
      其余继续（**不会中途丢弃已应用的前几条**，原语本身即"全有或全无"）；
    - **计数口径**：已知 op 类型且未抛 ``ValueError`` 即计一条（即便参数缺失未
      真正改动——与原实现一致，防"刷无效 op 绕过预算"）；``max_edits`` 是**剩余
      额度**（单次编排上限 3 条，由调用方持有总数），达到即停止；
    - 返回的"新计划"可能是原对象（幂等输入）：调用方自行 ``validate_plan`` 并用
      **同一性**判断是否真的发生了改动，据此决定是否重置调度游标。
    """
    edited = plan
    applied = 0
    for op in ops:
        if applied >= max_edits:
            break
        if not isinstance(op, dict):
            continue
        op_type = op.get("op")
        try:
            if op_type == "add_dependency":
                src_id = op.get("src_id")
                dst_id = op.get("dst_id")
                if src_id is not None and dst_id is not None:
                    edited = add_dependency(edited, src_id, dst_id)
            elif op_type == "remove_dependency":
                src_id = op.get("src_id")
                dst_id = op.get("dst_id")
                if src_id is not None and dst_id is not None:
                    edited = remove_dependency(edited, src_id, dst_id)
            elif op_type == "add_contract":
                contract_dict = op.get("contract")
                if isinstance(contract_dict, dict):
                    edited = add_contract(edited, TaskContract.from_dict(contract_dict))
            elif op_type == "remove_contract":
                contract_id = op.get("contract_id")
                if contract_id is not None:
                    edited = remove_contract(edited, contract_id)
            elif op_type == "set_frozen":
                contract_id = op.get("contract_id")
                frozen = op.get("frozen")
                if contract_id is not None and isinstance(frozen, bool):
                    edited = set_frozen(edited, contract_id, frozen)
            else:
                # 未知操作类型，跳过
                continue
        except ValueError:
            # 操作导致无效计划（成环、编辑冻结阶段等），跳过此操作
            continue
        applied += 1
    return edited, applied
