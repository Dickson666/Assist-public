"""任务运行壳 TaskSession（M3，AGENTS.md §6 / §7 / §8）。

把"单个宏观任务"（一份 ``TaskContract``）包成一个独立、可测的执行单元：

- 直接组合 ``LoopEngine`` + harness adapters（**不用** ``HarnessRunner``：它每次
  run 新建 Context 且不外露，无法满足 §6 修复轮"延续同一 HarnessContext"的硬
  要求——验收失败报告要 append 进 tail 后再次 ``engine.run``；``RepeatGuard``
  每次 run 自动 reset 属预期行为）；
- 完成定义（§6）：自然 final（stop_reason=final_response）**且** ``run_verify``
  通过。Loop 非自然 final（步数耗尽 / 权限暂停 / 取消等）直接 failed，不跑
  验收；协议无效在修复重试耗尽后按宽容 final 语义处理（``LoopConfig.
  lenient_final``，本会话固定开启）：模型仍有实质输出时以该输出为 final
  收尾进入验收——误判 final 的代价由验收 / 修复轮回收，判死的代价是全部
  已完成工作作废（2026-10 编排冒烟实测）；
- 验收失败 → 任务内修复轮（不是编排层回边，§6）：至多 ``max_repair_rounds``
  轮（默认 2），每轮把 ``VerifyReport.failures`` 人读文案 + "请修正后重试"
  追加进 tail 重跑循环；
- 验收通过后调 ``HandoffGenerator`` 一次 LLM 交互落盘交接物 + 完成简报
  （§7 / §8 同源）；``HandoffGenerationError`` → success=False：简报是计划层
  唯一把控通道，无简报不可接受；
- ``resume(correction=...)``：返工重派的"续跑修复"入口（§8，上下文短路径）——
  把计划层更正说明 append 进实例当前 Context 的 tail 后重走完整周期（机制与
  任务内修复轮同构，触发源不同）；``repair_rounds_used`` 在实例生命周期内
  累计，``TaskRunReport.context_chars`` 记录结束时上下文规模（全部消息
  content 拼接字符数），供计划层返工分流的上下文阈值判断；
- 预算：``contract.budget.max_steps`` → ``LoopConfig(max_steps=...)``；
  ``max_cost_usd`` v1 不强制中断（仅在报告 message 注明），成本强制留
  T5 / 集成层处理。
- 嵌套深度（``agent.task_depth``）：整个执行周期包在 ``task_depth_scope()`` 里，
  使 ``task`` 工具在任务会话内部看到深度 ≥1 并被**前置拒绝**
  （上限 ``task.max_depth``，默认 1）。递增点选在这里，是因为本类是**所有入口
  共用的那一个会话边界**（``/task`` 命令行路径、``task`` 工具路径、测试注入的
  ``session_factory`` 替身都经它）；若只在工具里递增，``/task`` 派出的会话深度
  仍是 0，那条路上的递归就拦不住。
- 可在任务内部使用文件阅读、命令执行等工具进行子任务级调研（如查阅库文档、做 spike 实验），将结果写入 handoff 或 final_response，以向下游阶段提供技术支持，而不影响宏观计划的结构。

硬边界：仅标准库 + ``agent.task_plan`` / ``agent.task_verify`` /
``agent.task_handoff`` + ``harness.*``；不修改 harness/ 与任何现有文件；
提示词内嵌为模块常量（无 prompt 文件）；无机器绝对路径入库。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agent.task_depth import task_depth_scope
from agent.task_handoff import HandoffGenerationError, HandoffGenerator, artifacts_base
from agent.task_plan import (
    TaskContract,
    artifact_requirement_text,
    handoff_item_lines,
)
from agent.task_verify import VerifyReport, run_verify
from harness.adapters import (
    LLMChatBackend,
    PolicyPermissionGate,
    RegistrySpecProvider,
    RegistryToolExecutor,
)
from harness.context import (
    HarnessContext,
    final_assistant_text,
    system_message,
    user_message,
)
from harness.loop import LoopConfig, LoopEngine
from harness.policies import AllowedToolGate
from harness.protocol import STOP_FINAL_RESPONSE

__all__ = ["TaskRunReport", "TaskSession"]

# 任务执行 system 提示词（内嵌常量，§6 / §7：角色 = 实践层执行者，只专注本
# 任务，完成后自然结束不空转；产出要求按 contract.title / input / handoff.items）。
_TASK_SYSTEM_PROMPT = """你是实践层任务执行者，负责独立完成下面这个明确的宏观任务。

执行纪律：
- 只专注本任务：不要处理任务范围外的事情，也不要等待、反问或空转；
- 需要的信息用工具按需获取，细节以上下游文件为准，不要臆测；
- 全部工作完成并通过验收后，直接给出最终总结（final_response）并自然结束，
  不要在完成后继续调用工具。

当前任务契约：
- 任务 id：{task_id}
- 宏观目标：{title}
- 前置输入与说明：{contract_input}
- 验收条件（完成后由系统确定性检查，通过与否不由你自行声明）：
{verify_lines}
- 交接物要求（完成后必须能按以下条目交付具体内容，禁止含糊表述）：
{handoff_lines}"""

# 修复轮追加进 tail 的提示词结尾（测试与上层定位修复消息的锚点文本）。
_REPAIR_TAIL_PHRASE = (
    "请修正后重试。"
    "注意：若你已确认某项失败与事实不符（例如断言的是产物不存在、而它明明存在），"
    "请直接说明该判断依据并说明该项无法通过改动产物解决，不要反复尝试同一件事——"
    "系统会据此认定该验收条件不可满足并交回计划层修正。"
)


@dataclass(frozen=True)
class TaskRunReport:
    """一次 TaskSession.run 的汇总报告（JSON 往返无损，供编排层持久化）。"""

    # 所属阶段契约 id（与 TaskContract.id 一致）。
    contract_id: str
    # 任务是否成功（= 自然 final + 验收通过 + 交接物简报落盘，三者齐备）。
    success: bool
    # 确定性验收是否通过（交接生成失败时仍为 True，§6 Verified 落在验收）。
    verified: bool
    # 最后一次 LoopEngine run 的 stop_reason（原样透传）。
    stop_reason: str
    # 实际执行的修复轮数（验收一次通过为 0）。
    repair_rounds_used: int
    # 每次验收的 VerifyReport，按执行顺序（长度 = 1 + 修复轮数）。
    verify_reports: list[VerifyReport] = field(default_factory=list)
    # 最后一次自然 final 的回复文本（未自然 final 时为引擎的收尾提示）。
    final_response: str = ""
    # 交接物落盘路径（POSIX 斜杠；未落盘为空串）。
    handoff_path: str = ""
    # 完成简报落盘路径（POSIX 斜杠；未落盘为空串）。
    brief_path: str = ""
    # 交接物 / 简报生成失败原因（成功为空串）。
    handoff_error: str = ""
    # 一句话人读结论（含预算注记）。
    message: str = ""
    # run/resume 结束时当前 HarnessContext 全部消息 content 拼接后的字符数
    #（§8 返工分流：计划层按该值选"续跑修复"或"接力重派"）。
    context_chars: int = 0

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（嵌套 VerifyReport 一并转换）。"""
        return {
            "contract_id": self.contract_id,
            "success": self.success,
            "verified": self.verified,
            "stop_reason": self.stop_reason,
            "repair_rounds_used": self.repair_rounds_used,
            "verify_reports": [report.to_dict() for report in self.verify_reports],
            "final_response": self.final_response,
            "handoff_path": self.handoff_path,
            "brief_path": self.brief_path,
            "handoff_error": self.handoff_error,
            "message": self.message,
            "context_chars": self.context_chars,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "TaskRunReport":
        """从 dict 重建（嵌套 VerifyReport 自动还原，JSON 往返无损）。"""
        return cls(
            contract_id=payload.get("contract_id", ""),
            success=bool(payload.get("success", False)),
            verified=bool(payload.get("verified", False)),
            stop_reason=payload.get("stop_reason", ""),
            repair_rounds_used=int(payload.get("repair_rounds_used", 0)),
            verify_reports=[
                item if isinstance(item, VerifyReport) else VerifyReport.from_dict(item)
                for item in (payload.get("verify_reports") or [])
            ],
            final_response=payload.get("final_response", ""),
            handoff_path=payload.get("handoff_path", ""),
            brief_path=payload.get("brief_path", ""),
            handoff_error=payload.get("handoff_error", ""),
            message=payload.get("message", ""),
            context_chars=int(payload.get("context_chars", 0)),
        )


def _context_chars(context: HarnessContext) -> int:
    """Context 的消息字符规模（§8 返工分流阈值判断依据）。

    统计口径 = 每条消息的 ``content`` 字符数 **＋ assistant 消息里 tool_calls 的参数
    字符数**。为什么必须带上后者：native 工具调用轮的正文可以是空串，而工具参数
    （例如整份写入文件的正文，实测单次 10k~22k 字符）只存在于 ``tool_calls`` 里——
    2026-10 起循环回灌的助手消息 content 刻意留空（避免同一份参数被计费两次，见
    `harness/loop.py`），只数 content 会把上下文里最大的一块结构性内容漏掉，使
    ``resume_max_context_chars`` 的分流判断系统性偏小（该阈值量的是"上下文规模够大
    就要换干净会话重派"）。

    含 stable_prefix 与 ephemeral_tail；不追求 token 精确估算，只要可比、单调增长。
    """
    total = 0
    for message in context.messages():
        total += len(str(message.get("content") or ""))
        for call in message.get("tool_calls") or ():
            if not isinstance(call, dict):
                continue
            # 循环回灌的是 OpenAI 兼容结构（function.name / function.arguments）；
            # 兼容扁平结构（name / arguments），因为决策层给的是那一种。
            function = call.get("function")
            holder = function if isinstance(function, dict) else call
            total += len(str(holder.get("name") or ""))
            total += len(str(holder.get("arguments") or ""))
    return total


def _registered_tool_names(registry) -> list[str]:
    """取注册表当前可用（未停用）的工具名，作为本任务的动作空间。

    全量 schema 静态进前缀、不逐轮选择工具（现状语义，见 HarnessRunner）。
    鸭子类型容错：注册表没有 ``list()`` 或调用异常时返回空表 —— 空表与
    HarnessRunner 的空名单语义一致（不限制门禁、不提供 schema）。
    """
    getter = getattr(registry, "list", None)
    if not callable(getter):
        return []
    try:
        tools = list(getter() or [])
    except Exception:  # noqa: BLE001 —— 名单失败按空表处理，不让会话构造失败
        return []
    names: list[str] = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if name is None and isinstance(tool, dict):
            name = tool.get("name")
        if name:
            names.append(str(name))
    return names


class TaskSession:
    """单任务运行壳：LoopEngine 工具循环 + 确定性验收 + 任务内修复轮 + 交接落盘。

    生命周期：先 ``run()`` 开启任务（创建 Context），之后可按计划层返工决策
    ``resume(correction=...)`` 续跑修复（§8"续跑修复"路径）——上下文跨修复轮
    与 resume 持续延续；整体重跑任务请新建实例。构造即建引擎（与
    HarnessRunner._resolved_engine 同构的组件拼装）。
    """

    def __init__(
        self,
        contract: TaskContract,
        *,
        llm,
        tool_registry,
        permission_gate=None,
        workspace_root: str | Path = ".",
        artifacts_dir: str = "artifacts",
        artifacts_namespace: str = "",
        max_repair_rounds: int = 2,
        command_timeout_seconds: float = 120.0,
        max_tool_result_chars: int = 4000,
        event_sink=None,
    ) -> None:
        """``llm`` 为 BaseLLM 兼容对象（有 ``.chat``）：经 ``LLMChatBackend``
        供引擎，同一 llm 供 ``HandoffGenerator``。

        ``permission_gate`` 缺省用 ``PolicyPermissionGate(ToolPermissionPolicy())``
        （与 HarnessRunner 的缺省构造一致；延迟 import agent.permissions，避免
        把产品层模块拖进常规 import 链）。

        ``max_tool_result_chars`` 是**轮内**单条工具观测的字符上限（2026-10 补齐）：
        任务路径此前用 `LoopConfig` 默认 0（不截断），单任务上下文可达 20 万字符。
        缺省值 4000 与全局配置 `agent.max_tool_result_chars` 的实测值**相同**，但
        **不是从它读来的**——`chat.py` 构造 `TaskOrchestrator` 时未传该参数，走的
        是本类的缺省值；改了 `agent.max_tool_result_chars` 只会影响主聊天循环
        （`harness/runner.py` 与 Web 两入口），**不影响 `/task` 路径**。要对齐需在
        `chat.py` 的 `orchestrator_factory` 里显式透传。
        """
        self._contract = contract
        self._llm = llm
        self._registry = tool_registry
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        # 产物命名空间（= 编排 id；空串 = 旧版平铺布局），见 task_handoff.artifacts_base。
        self._artifacts_namespace = artifacts_namespace
        self._max_repair_rounds = max(0, int(max_repair_rounds))
        self._command_timeout_seconds = float(command_timeout_seconds)
        self._max_tool_result_chars = max(0, int(max_tool_result_chars))
        self._event_sink = event_sink
        # 实例生命周期状态：Context 跨 run/resume 延续；修复轮计数跨周期累计。
        self._context: HarnessContext | None = None
        self._repair_rounds_used = 0

        if permission_gate is None:
            from agent.permissions import ToolPermissionPolicy

            permission_gate = PolicyPermissionGate(
                ToolPermissionPolicy(),
                tool_registry,
                user_message="",
            )
        self._permission_gate = permission_gate

        tool_names = _registered_tool_names(tool_registry)
        self._specs = RegistrySpecProvider(tool_registry, tool_names)
        # 与 HarnessRunner._resolved_engine 同构：LoopEngine + adapters 直接组合。
        self._engine = LoopEngine(
            model=LLMChatBackend(llm),
            executor=RegistryToolExecutor(tool_registry),
            allowed_gate=AllowedToolGate(set(tool_names) if tool_names else None),
            permission_gate=self._permission_gate,
            # lenient_final=True：收尾协议遗忘宽容——修复重试耗尽后模型仍有
            # 实质输出时按 final 收尾进入验收（确定性验收兜底），不再判死。
            config=LoopConfig(
                max_steps=int(contract.budget.max_steps),
                lenient_final=True,
                # 轮内观测截断（2026-10 补齐，见 __init__ docstring）。
                max_tool_result_chars=self._max_tool_result_chars,
            ),
            event_sink=event_sink,
        )

    # ---------- 对外主流程 ------------------------------------------------

    def run(self, *, handoff_context: str = "") -> TaskRunReport:
        """执行单个宏观任务，返回 ``TaskRunReport``。

        流程：组装稳定前缀（system = 任务执行提示词；user = handoff_context）→
        ``HarnessContext(stable_prefix=...)`` → 走完整执行周期（见
        ``_execute_cycle``）。重开任务会重置实例的上下文与修复轮计数。
        """
        self._repair_rounds_used = 0
        self._context = HarnessContext(
            stable_prefix=self._build_prefix_messages(handoff_context)
        )
        # 进入任务会话边界：内部（含任务内修复轮）的 task 工具调用会看到深度 ≥1。
        with task_depth_scope():
            return self._execute_cycle()

    def resume(self, *, correction: str) -> TaskRunReport:
        """返工重派"续跑修复"入口（§8）：追加更正说明后重走完整周期。

        把 ``correction`` 作为 user 消息 append 进实例当前 Context 的 tail，
        然后按与 ``run()`` 完全一致的周期执行：engine.run → 自然 final 则
        ``run_verify`` → 失败且修复轮未耗尽则追加失败文案再跑 → 验收通过则
        生成并落盘交接物 + 完成简报（含 ``HandoffGenerationError`` →
        success=False）。

        - ``repair_rounds_used`` 在实例生命周期内累计（``correction`` 本身是
          计划层重派而非任务内修复轮，不计入；周期内的修复轮照常计入）；
        - ``verify_reports`` 仅含本次 run/resume 周期的验收结果；
        - 必须先 ``run()`` 过，否则 ValueError。
        """
        if self._context is None:
            raise ValueError("没有可续跑的上下文；请先调用 run()。")
        self._context.append(user_message(correction))
        # 同 run()：续跑修复同样处在任务会话边界内（深度护栏对两条路径一致）。
        with task_depth_scope():
            return self._execute_cycle()

    def _execute_cycle(self) -> TaskRunReport:
        """完整执行周期：engine.run → 验收 → 任务内修复轮 → 交接落盘。

        ``self._context`` / ``self._repair_rounds_used`` 为实例级状态：上下文
        跨周期延续（修复轮文案与计划层更正说明都 append 进同一 tail），修复轮
        计数跨 run/resume 累计（防死循环预算不因 resume 重置）。
        """
        context = self._context
        verify_reports: list[VerifyReport] = []
        stop_reason = ""
        final_response = ""
        # 上一轮的失败项签名（"无进展即停"判据，见下方循环内注释）。
        previous_failures: tuple[str, ...] | None = None

        while True:
            loop_run = self._engine.run(
                context,
                tool_spec_provider=self._specs.tool_specs,
            )
            result = loop_run.result
            stop_reason = result.stop_reason
            # 终答只在**消息流**里（LoopResult 不带用户可见文本）：最后一条不带
            # tool_calls 的 assistant 消息就是它；没有就是"这一轮没产出终答"。
            final_response = final_assistant_text(context.ephemeral_tail)

            # 完成定义（§6）：只有自然 final 才进验收；步数耗尽 / 权限暂停 /
            # 取消 / 协议无效等一律直接 failed，**且不触发修复轮**。
            if stop_reason != STOP_FINAL_RESPONSE:
                # 诊断性验收（2026-10）：判定完全不变（仍未通过、不进修复），只是
                # 把验收结果附进报告。此前这里连验收都不跑，于是报告只能说"循环未
                # 自然结束"——真跑实测中那种"活已干完、验收命令全绿、只差一条坏断言"
                # 的失败因此完全不可见，排查要多花一整轮（见 docs/development-progress.md）。
                diagnostic = run_verify(
                    self._contract.verify,
                    workspace_root=self._workspace_root,
                    command_timeout_seconds=self._command_timeout_seconds,
                )
                verify_reports.append(diagnostic)
                diagnosis = (
                    "诊断性验收**已通过**——失败原因在循环收尾，不在产物。"
                    if diagnostic.ok
                    else "诊断性验收同样未通过。"
                )
                return self._report(
                    success=False,
                    verified=False,
                    stop_reason=stop_reason,
                    repair_rounds_used=self._repair_rounds_used,
                    verify_reports=verify_reports,
                    final_response=final_response,
                    context=context,
                    message=(
                        f"任务 {self._contract.id!r} 失败：循环未自然结束"
                        f"（stop_reason={stop_reason}），按完成定义直接判失败"
                        "（不触发修复）。已附带诊断性验收结果供排查：" + diagnosis
                    ),
                )

            report = run_verify(
                self._contract.verify,
                workspace_root=self._workspace_root,
                command_timeout_seconds=self._command_timeout_seconds,
            )
            verify_reports.append(report)
            if report.ok:
                break
            # 无进展即停（2026-10）：修复轮的全部目的就是消掉这些失败项。若本轮
            # 失败项与上一轮**逐字相同**，说明那次修复没有产生任何效果，再开一个
            # 周期只会重复烧预算（每个周期都有**独立的**步数预算）。此时报"疑似
            # 不可满足"并停止，把问题交回计划层去修正验收条件，而不是让实践层
            # 继续空转。
            # 判据刻意**保守**：只认"完全没变"，不认"少修好了一条"——后者仍在
            # 收敛，误杀正常任务比多花一轮更糟。
            failure_signature = tuple(report.failures)
            if previous_failures is not None and failure_signature == previous_failures:
                return self._report(
                    success=False,
                    verified=False,
                    stop_reason=stop_reason,
                    repair_rounds_used=self._repair_rounds_used,
                    verify_reports=verify_reports,
                    final_response=final_response,
                    context=context,
                    message=(
                        f"任务 {self._contract.id!r} 失败：修复一轮后验收失败项"
                        f"**逐字未变**（{len(failure_signature)} 条），判定为验收条件"
                        "不可满足或无法靠修改产物解决，提前停止修复。未变的失败项："
                        f"{list(failure_signature)!r}"
                    ),
                )
            previous_failures = failure_signature
            if self._repair_rounds_used >= self._max_repair_rounds:
                return self._report(
                    success=False,
                    verified=False,
                    stop_reason=stop_reason,
                    repair_rounds_used=self._repair_rounds_used,
                    verify_reports=verify_reports,
                    final_response=final_response,
                    context=context,
                    message=(
                        f"任务 {self._contract.id!r} 失败：确定性验收在"
                        f" {self._repair_rounds_used} 轮修复后仍未通过"
                        f"（本次周期共验收 {len(verify_reports)} 次），"
                        "未生成交接物。"
                    ),
                )
            # 任务内修复轮：延续同一 HarnessContext，把失败文案作为新输入。
            self._repair_rounds_used += 1
            context.append(user_message(self._repair_prompt(report)))

        # 验收通过 → 交接物 + 完成简报（一次 LLM 交互，同源落盘，§7 / §8）。
        try:
            generator = HandoffGenerator(
                self._llm,
                workspace_root=self._workspace_root,
                artifacts_dir=self._artifacts_dir,
                artifacts_namespace=self._artifacts_namespace,
            )
            generator.generate(self._contract)
        except HandoffGenerationError as error:
            return self._report(
                success=False,
                verified=True,
                stop_reason=stop_reason,
                repair_rounds_used=self._repair_rounds_used,
                verify_reports=verify_reports,
                final_response=final_response,
                context=context,
                handoff_error=str(error),
                message=(
                    f"任务 {self._contract.id!r} 验收通过，但交接物 / 完成简报"
                    "生成失败：简报是计划层唯一把控通道，无简报不可接受，"
                    "按失败处理。"
                ),
            )
        handoff_path, brief_path = self._artifact_paths()
        return self._report(
            success=True,
            verified=True,
            stop_reason=stop_reason,
            repair_rounds_used=self._repair_rounds_used,
            verify_reports=verify_reports,
            final_response=final_response,
            context=context,
            handoff_path=handoff_path,
            brief_path=brief_path,
            message=(
                f"任务 {self._contract.id!r} 完成：验收通过，交接物与完成简报"
                "已落盘。"
            ),
        )

    # ---------- 内部构件 --------------------------------------------------

    def _build_prefix_messages(self, handoff_context: str) -> list[dict]:
        """组装稳定前缀：system = 任务执行提示词；user = handoff_context。"""
        contract = self._contract
        verify_lines: list[str] = []
        for index, command in enumerate(contract.verify.commands, start=1):
            verify_lines.append(f"  {index}. 命令：{command}")
        for offset, artifact in enumerate(contract.verify.artifacts, start=1):
            parts = [f"产物：{artifact.path}"]
            requirement = artifact_requirement_text(artifact)
            if requirement:
                parts.append(requirement)
            verify_lines.append(
                f"  {len(contract.verify.commands) + offset}. " + "，".join(parts)
            )
        if not verify_lines:
            verify_lines.append("  （无）")
        handoff_lines = handoff_item_lines(contract.handoff.items) or ["  （无）"]
        system_prompt = _TASK_SYSTEM_PROMPT.format(
            task_id=contract.id,
            title=contract.title,
            contract_input=contract.input or "（无）",
            verify_lines="\n".join(verify_lines),
            handoff_lines="\n".join(handoff_lines),
        )
        return [
            system_message(system_prompt),
            user_message(handoff_context),
        ]

    def _repair_prompt(self, report: VerifyReport) -> str:
        """修复轮新输入：验收失败明细（人读文案）+ 修正要求。"""
        lines = ["上一轮工作的确定性验收未通过，失败明细如下："]
        for index, failure in enumerate(report.failures, start=1):
            lines.append(f"{index}. {failure}")
        lines.append(_REPAIR_TAIL_PHRASE)
        return "\n".join(lines)

    def _artifact_paths(self) -> tuple[str, str]:
        """交接物 / 简报落盘路径（与 HandoffGenerator._persist 的命名一致）。"""
        base = artifacts_base(
            self._workspace_root, self._artifacts_dir, self._artifacts_namespace
        )
        handoff = base / f"{self._contract.id}.handoff.json"
        brief = base / f"{self._contract.id}.brief.json"
        # POSIX 斜杠：两平台报告形态一致（AGENTS.md 硬约束）。
        return handoff.as_posix(), brief.as_posix()

    def _report(
        self,
        *,
        success: bool,
        verified: bool,
        stop_reason: str,
        repair_rounds_used: int,
        verify_reports: list[VerifyReport],
        final_response: str,
        message: str,
        context: HarnessContext,
        handoff_path: str = "",
        brief_path: str = "",
        handoff_error: str = "",
    ) -> TaskRunReport:
        """汇总报告构造（统一补预算注记与结束时的上下文规模）。"""
        max_cost = self._contract.budget.max_cost_usd
        if max_cost is not None:
            message += (
                f"（预算注记：max_cost_usd={max_cost:g} 为声明值，"
                "v1 不强制中断，成本强制由 T5 / 集成层处理。）"
            )
        return TaskRunReport(
            contract_id=self._contract.id,
            success=success,
            verified=verified,
            stop_reason=stop_reason,
            repair_rounds_used=repair_rounds_used,
            verify_reports=list(verify_reports),
            final_response=final_response,
            handoff_path=handoff_path,
            brief_path=brief_path,
            handoff_error=handoff_error,
            message=message,
            context_chars=_context_chars(context),
        )
