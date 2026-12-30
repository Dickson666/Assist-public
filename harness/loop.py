"""harness 循环引擎 LoopEngine（重构阶段 3 / M1）。

职责（内部重构记录 阶段 3）：
- 纯循环状态机：决策 → 门禁 → 执行 → 观测回灌 → 下一步判断；
- 不直接读取全局 prompt、不 import planner/skill/evidence/mediator，
  所有策略与后端经 Protocol 注入；
- LLM 输出统一由 DecisionAdapter 转成 DecisionSet，工具执行统一经
  ToolBroker 生成 ToolObservation 写回 HarnessContext；
- 返回 LoopRun（LoopResult + LoopEvent 事件流），供上层（阶段 4 的薄
  AgentRunner / 阶段 8 的 chat.py / GUI）消费。

M1 补充（真实接缝/审批恢复）：
- 门禁顺序为 允许名单 → 权限（拒绝 / 需确认 → 暂停） → 去重 → 执行，
  权限暂停不消耗去重槽位；
- 权限需确认时引擎记录 pending_request，上层用 resume_with_approval 在
  不重问模型的前提下执行该请求并继续循环（正式持久化恢复在阶段 5）。

关键设计不变量（改动本文件、或新增任何"每步检查"前必读）：
- **一个 tool_call 恰好一条 role=tool 响应**：助手消息与它自己的观测之间**不允许**
  插入任何可能提前返回的检查；中途停下必须补占位观测，否则兼容服务端直接 400。
- **一切"每步"逻辑都放在 `_run_step` 开头、且必须在 `self._decide(...)` 之前**：
  那是唯一同时满足"上一步 tail 已 wire 合法"与"本次 LLM 调用尚未发起"的位置。
  三个驱动入口（`run` / `resume_with_continuation` / `resume_with_approval`）都汇聚到
  `_run_step`，放这里才对三者一致生效；取消检查遵循这条。
  **例外**：`resume_with_approval` 在进入步循环**前**会直接执行被暂停的那次请求，
  不走 `_run_step`，要覆盖它需单独插检查。
- **门禁顺序不可变**：允许名单 → 权限（拒绝 / 需确认 → 暂停） → 去重 → 执行；权限
  暂停不消耗去重槽位（`RepeatGuard` 在 `check` 通过时预占，恢复用 `mark_executed`）。
- **stable_prefix 字节不可变**：只通过 `append` / `replace_tail_after` 操作 tail。
  跨轮上下文规模由记录层的 `compact` 标记控制（不在轮内做第二套压缩）。
- **新增 stop_reason 是跨层改动**：`HarnessSession._finalize` 目前只区分 完成 / 挂起 /
  取消 三类，新值会落进"完成"分支（照常写会话记录、跑收尾钩子）。
- **新增 `LoopConfig` 字段必须在 `harness/pending.py:loop_config_from_dict` 显式补一行**，
  否则重启恢复会静默退回默认值（该函数 docstring 已声明此契约）。
- **按 run 变化的行为不能只在构造时注入**：引擎在 `HarnessRunner` 内**惰性创建后跨
  run / resume 复用**，需配一个 per-run setter（见 `set_cancel_check`）。
- 不得绕过 `ToolBroker` / `ToolExecutor` 执行工具（会绕过权限与去重）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

from harness.broker import ToolBroker, ToolExecutor
from harness.context import (
    HarnessContext,
    system_message,
    tool_observation_message,
    truncate_observation,
)
from harness.decision import DecisionAdapter
from harness.policies import (
    AllowAllPermissionGate,
    AllowedToolGate,
    ContinueSignal,
    DefaultContinueSignal,
    FailurePolicy,
    NoopVerificationPolicy,
    PermissionGate,
    RepeatGuard,
    StepPolicy,
    VerificationPolicy,
)
from harness.protocol import (
    EVENT_DECISION,
    EVENT_LLM_DELTA,
    EVENT_LLM_END,
    EVENT_LLM_START,
    EVENT_PERMISSION_REQUEST,
    EVENT_TOOL_END,
    EVENT_TOOL_START,
    EVENT_VERIFICATION,
    DecisionSet,
    LoopEvent,
    LoopResult,
    STOP_FINAL_RESPONSE,
    STOP_CANCELLED,
    STOP_INVALID_TOOL_DECISION,
    STOP_LOOP_EXHAUSTED,
    STOP_PENDING_CONFIRMATION,
    STOP_PENDING_MORE_STEPS,
    ToolCall,
    ToolObservation,
)
from llm import LLMResponse
from llm.streaming import LLMStreamDelta

# LoopResult.stop_reason 里**尚未**进 `harness.protocol` 常量集的取值（已在 protocol 的
# 那几个直接 import，不在此重复定义 —— 曾经重复定义过 `STOP_PENDING_MORE_STEPS`，
# 同一字符串出现两个真源）。这些取值字符串是跨层契约（GUI / 回归 / 测试依赖），不可更名。
STOP_PERMISSION_DENIED = "permission_denied"
STOP_UNSELECTED_TOOL = "unselected_tool"
STOP_MAX_SAME_TOOL_CALLS = "max_same_tool_calls"
STOP_TOOL_FAILED_FAST = "tool_failed_fast"


def _exit_code_of(observation: ToolObservation) -> int | None:
    """从观测的 `data` 里取进程退出码（命令类工具的约定键 `exit_code`）。

    取不到、类型不对或无法转整数时一律 None——退出码只对命令系工具有意义
    （`python_run` / `command_*` / 任务验收器），其它工具的成败只看
    `status`。bool 是 int 的子类，显式排除，避免 `exit_code: true` 被当成 1。
    """
    data = observation.data
    if not isinstance(data, dict):
        return None
    value = data.get("exit_code")
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

_REPAIR_PROMPT = (
    "上一条输出不符合工具调用协议，请重新输出符合协议的 tool_call 或 "
    "final_response JSON。"
)

_DEFAULT_VERIFICATION_HINT = (
    "上一步工具执行的结果未通过验证。请先阅读失败输出，定位原因并修正后重试；"
    "不要声称任务已完成。"
)

# 非终答终止的原因（填进收尾提示）。收尾提示是**给模型看的指令**：这些路径会先补一次
# "收尾调用"把它真的发给模型，让它基于已有信息给出终答；模型若仍请求工具就以诊断收尾。
# 历史教训（2026-10）：这句话此前被直接塞进 `LoopResult.final_response` 当成给用户
# 的回答——用户看到的是 harness 的内部提示，而且它还会被写进会话记录与产品记忆，
# 污染之后每一轮。给模型的指令与给用户的回答从此彻底分开。
_WRAP_UP_REASONS = {
    STOP_LOOP_EXHAUSTED: "工具调用已达到步数上限",
    STOP_INVALID_TOOL_DECISION: "上一条输出不符合工具调用协议",
    STOP_PERMISSION_DENIED: "上一次工具调用被权限策略拒绝",
    STOP_UNSELECTED_TOOL: "上一次请求的工具未获授权",
    STOP_MAX_SAME_TOOL_CALLS: "相同工具请求已达到执行上限",
    STOP_TOOL_FAILED_FAST: "工具执行失败，本轮已终止",
}
_WRAP_UP_NOTICE = "{reason}。请基于已有信息给出最终回复，不要再请求调用工具。"


def _envelope_final_text(decision: DecisionSet) -> str:
    """从 invalid 决策里辨认"损坏的终答信封"并取出原文（无则空串）。

    判据刻意收紧：raw 同时**含 final_response、不含 tool_call** 才算——前者
    表明模型想收尾而不是调工具，后者排除"损坏的工具调用"（那种输出绝不能
    当终答展示给用户）。修复重试耗尽后仍走到这里，说明模型大概率逃不出
    同一个转义/结构错误；把原文原样作为终答收尾，代价只是终答里带着残缺
    的 JSON，收益是用户至少能收到回答（2026-10 web GUI 实测死法）。
    """
    raw = (decision.raw or "").strip()
    if raw and "final_response" in raw and "tool_call" not in raw:
        return raw
    return ""


@dataclass(frozen=True)
class LoopConfig:
    max_steps: int = 10
    max_same_tool_calls: int = 1
    max_json_repair_retries: int = 1
    fail_fast_on_tool_error: bool = False
    continuation_steps: int = 0
    # 单条工具观测进入上下文前的字符上限（0 = 不限制，保持改动前行为）。
    max_tool_result_chars: int = 0
    # 验证失败时最多回灌几次修复提示（0 = 关闭验证回路）。
    max_verification_retries: int = 0
    # 宽容 final（默认关）：invalid 决策在修复重试耗尽后，若模型最后一次输出
    # 仍有实质内容，则把该输出原样作为 final_response 收尾，不再判 invalid
    # 终局。仅"有确定性验收兜底"的场景建议开启（任务编排路径）：误判 final
    # 的代价可被 verify / 修复轮回收，判死的代价是全部已完成工作作废。
    lenient_final: bool = False


@dataclass(frozen=True)
class LoopRun:
    result: LoopResult
    events: tuple[LoopEvent, ...] = ()


class ChatBackend(Protocol):
    """可注入的模型后端：输入当前消息与可选工具 schema，返回 LLM 响应。

    M1 提供真实适配 harness.adapters.LLMChatBackend；阶段 6 将正式收敛为
    ToolCallingBackend。

    可选能力 `respond_streaming`（P1）：实现它即声明支持流式；LoopEngine 在
    streaming_enabled 时经 hasattr 探测使用，未实现则回退 `respond`（不发
    增量，行为与从前一致）。结构化 Protocol 不会给鸭子类型注入默认方法，
    因此探测必须在运行时做，不能依赖协议默认实现。
    """

    def respond(
        self,
        messages: list[dict[str, Any]],
        tool_specs: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        ...

    def respond_streaming(
        self,
        messages: list[dict[str, Any]],
        tool_specs: Sequence[dict[str, Any]] | None = None,
        *,
        on_delta: Callable[[LLMStreamDelta], None] | None = None,
    ) -> LLMResponse:
        """`respond` 的流式变体：增量经 on_delta 逐片回调，返回聚合结果。

        可选方法（可不实现）。on_delta 收到 llm.streaming.LLMStreamDelta；
        聚合结果与非流式 LLMResponse 逐字段同构，循环逻辑无需区分两轨。
        """
        ...


EventSink = Callable[[LoopEvent], None]


class LoopEngine:
    """最小工具调用循环引擎：decision → gate → execute → observe → next。"""

    def __init__(
        self,
        *,
        model: ChatBackend,
        adapter: DecisionAdapter | None = None,
        broker: ToolBroker | None = None,
        executor: ToolExecutor | None = None,
        allowed_gate: AllowedToolGate | None = None,
        permission_gate: PermissionGate | None = None,
        repeat_guard: RepeatGuard | None = None,
        failure_policy: FailurePolicy | None = None,
        step_policy: StepPolicy | None = None,
        continue_signal: ContinueSignal | None = None,
        config: LoopConfig | None = None,
        event_sink: EventSink | None = None,
        verification_policy: VerificationPolicy | None = None,
        initial_pending_request: ToolCall | None = None,
        initial_pending_step: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
        # 流式开关（P1）：True 且后端实现 respond_streaming 时，_decide 走流式
        # 路径并经 event_sink 实时外发 llm_delta 事件。刻意**不进 LoopConfig**
        # ——新增 LoopConfig 字段必须在 loop_config_from_dict 显式补一行（否则
        # 重启恢复静默退默认），而开关经构造参数链路注入没有这条持久化语义。
        streaming_enabled: bool = False,
    ) -> None:
        if broker is None and executor is None:
            raise ValueError("LoopEngine 需要 broker 或 executor 至少其一。")
        self._model = model
        self._adapter = adapter or DecisionAdapter()
        self._broker = broker or ToolBroker(executor)  # type: ignore[arg-type]
        self._config = config or LoopConfig()
        self._allowed_gate = allowed_gate or AllowedToolGate()
        self._permission_gate = permission_gate or AllowAllPermissionGate()
        self._repeat_guard = repeat_guard or RepeatGuard(
            max_same_tool_calls=self._config.max_same_tool_calls
        )
        self._failure_policy = failure_policy or FailurePolicy(
            max_json_repair_retries=self._config.max_json_repair_retries,
            fail_fast_on_tool_error=self._config.fail_fast_on_tool_error,
        )
        self._step_policy = step_policy or StepPolicy(
            max_steps=self._config.max_steps
        )
        self._continue_signal = continue_signal or DefaultContinueSignal()
        # 验证回路（WP5）：默认 Noop → 永远通过，不注入即行为不变。
        self._verification_policy = verification_policy or NoopVerificationPolicy()
        self._verification_attempts = 0
        self._event_sink = event_sink
        self._events: list[LoopEvent] = []
        # 步数耗尽后经确认可继续的额外步数（0 = 关闭 continuation）。
        self._continuation_steps = max(0, int(self._config.continuation_steps))
        # 权限确认暂停现场（阶段 5：由 LoopState 恢复时经构造参数注入）。
        self._pending_step: int | None = (
            int(initial_pending_step) if initial_pending_step is not None else None
        )
        self._pending_request: ToolCall | None = initial_pending_request
        # 轮内取消检查（GUI"停止生成"）：返回 True 即在下一个步边界停下。
        self._cancel_check: Callable[[], bool] | None = cancel_check
        self._streaming_enabled = bool(streaming_enabled)

    def set_cancel_check(self, cancel_check: Callable[[], bool] | None) -> None:
        """按 run 注入取消检查。

        引擎在 `HarnessRunner` 内**惰性创建后复用**（一个实例一个引擎），因此取消
        检查不能只在构造时固定 —— 上层每次 run 前用它注入当前轮的事件。
        """
        self._cancel_check = cancel_check

    # ---------- 事件 ----------

    @property
    def event_log_pos(self) -> int:
        """已产生的事件条数（阶段 5：LoopState 记录，供事件流续接）。"""
        return len(self._events)

    @property
    def pending_request(self) -> ToolCall | None:
        """最近一次 run() 因权限确认暂停时记录的工具请求。"""
        return self._pending_request

    @property
    def pending_step(self) -> int | None:
        """权限暂停或 continuation 挂起时的步数（恢复续跑从该步继续）。"""
        return self._pending_step

    @property
    def repeat_seen(self) -> dict[str, int]:
        """重复保护已计次请求的拷贝（阶段 5 持久化用）。"""
        return self._repeat_guard.seen()

    def _emit(
        self,
        kind: str,
        *,
        step: int,
        payload: dict[str, Any] | None = None,
    ) -> None:
        event = LoopEvent(
            kind=kind,
            step=step,
            payload=dict(payload or {}),
        )
        self._events.append(event)
        if self._event_sink is not None:
            self._event_sink(event)

    def _emit_delta(self, *, step: int, payload: dict[str, Any]) -> None:
        """sink-only 发射 llm_delta：**刻意不进 self._events**。

        事件表有两个消费者：`run()` 把全量事件打包装进 LoopRun、
        `event_log_pos` 被 LoopState 持久化用于续跑。逐 token 的增量事件若
        落表，一条长回复就是上千条事件（内存放大 + 续跑事件位标失真），因此
        delta 只回调 event_sink。无 sink 时直接丢弃（观测缺失是合法状态，
        不得影响循环行为——与 agent.progress 的容错约定一致）。
        """
        if self._event_sink is None:
            return
        self._event_sink(
            LoopEvent(
                kind=EVENT_LLM_DELTA,
                step=step,
                payload=dict(payload),
            )
        )

    # ---------- 主循环 ----------

    def _drive(
        self,
        context: HarnessContext,
        *,
        step: int,
        executed: list[ToolCall],
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None] | None,
        suspend_on_exhaustion: bool,
    ) -> LoopRun:
        """步进循环 + 耗尽收尾（`run` / 续跑两条路径的唯一实现）。

        三条入口（`run` / `resume_with_continuation` / `resume_with_approval`）此前
        各写了一遍这段 `while`：何时继续、命中挂起要不要记 `_pending_step`、步数耗尽
        算挂起还是收尾，必须永远保持一致，那正是最容易各自漂移的地方。现在差异只剩
        一个开关：`suspend_on_exhaustion`（只有首次 `run` 会在耗尽时挂起等确认，
        续跑额度用完则直接按上限收尾，不再次挂起）。
        """
        while not self._step_policy.exhausted(step):
            finished = self._run_step(
                context,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )
            if finished is not None:
                if finished.stop_reason == STOP_PENDING_CONFIRMATION:
                    self._pending_step = finished.step
                return LoopRun(finished, tuple(self._events))
            step += 1

        if suspend_on_exhaustion and self._continuation_steps > 0:
            # 启用 continuation：达到上限后挂起，等用户确认再给额外步数。
            self._pending_step = step
            result = LoopResult(
                stop_reason=STOP_PENDING_MORE_STEPS,
                step=step,
                tool_requests=tuple(executed),
            )
        else:
            result = self._finish(
                context,
                stop_reason=STOP_LOOP_EXHAUSTED,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )
        return LoopRun(result, tuple(self._events))

    def run(
        self,
        context: HarnessContext,
        *,
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None]
        | None = None,
    ) -> LoopRun:
        """驱动一次完整 run；会向 context 追加助手/观测消息（仅 tail）。"""
        self._events = []
        self._repeat_guard.reset()
        self._verification_attempts = 0
        self._pending_step = None
        self._pending_request = None
        return self._drive(
            context,
            step=0,
            executed=[],
            tool_spec_provider=tool_spec_provider,
            suspend_on_exhaustion=True,
        )

    def resume_with_continuation(
        self,
        context: HarnessContext,
        *,
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None]
        | None = None,
    ) -> LoopRun:
        """用户确认继续后：从挂起步数继续，临时增加 continuation_steps 额度。

        与 resume_with_approval 不同：continuation 不挂具体工具，直接让模型
        从当前上下文继续决策；额外额度用完后按正常上限收尾（不再次挂起）。
        """
        if self._pending_step is None:
            raise ValueError(
                "没有待继续的循环；请先通过 run() 得到 pending_more_steps。"
            )
        self._events = []
        self._verification_attempts = 0
        step = self._pending_step
        original_max = self._step_policy.max_steps
        self._step_policy.max_steps = original_max + self._continuation_steps
        try:
            return self._drive(
                context,
                step=step,
                executed=[],
                tool_spec_provider=tool_spec_provider,
                suspend_on_exhaustion=False,
            )
        finally:
            self._step_policy.max_steps = original_max

    def resume_with_approval(
        self,
        context: HarnessContext,
        request: ToolCall | None = None,
        *,
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None]
        | None = None,
    ) -> LoopRun:
        """权限确认后：不重问模型，直接执行被暂停的请求并继续循环。

        request 缺省使用 run() 暂停时记录的 pending_request。继续产生的
        事件流从本次恢复开始（正式续跑状态持久化在阶段 5 补齐）。
        """
        approved = request or self._pending_request
        if approved is None:
            raise ValueError(
                "没有待审批的请求；请先通过 run() 得到 pending_confirmation。"
            )
        self._events = []
        self._verification_attempts = 0
        executed: list[ToolCall] = []
        step = self._pending_step if self._pending_step is not None else 0

        self._repeat_guard.mark_executed(approved)
        stopped = self._execute_request(
            context,
            request=approved,
            step=step,
            executed=executed,
            tool_spec_provider=tool_spec_provider,
            approved=True,
        )
        if stopped is not None:
            return LoopRun(stopped, tuple(self._events))

        # 已执行的这一步占掉一个步号，循环从下一步继续。
        return self._drive(
            context,
            step=step + 1,
            executed=executed,
            tool_spec_provider=tool_spec_provider,
            suspend_on_exhaustion=False,
        )

    def _finish(
        self,
        context: HarnessContext,
        *,
        stop_reason: str,
        step: int,
        executed: list[ToolCall],
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None] | None,
        decision: DecisionSet | None = None,
    ) -> LoopResult:
        """以非终答原因收尾：先补**一次**收尾调用，让模型自己给出终答。

        把 `_WRAP_UP_REASONS[stop_reason]` 编成的指令作为 system 消息真的发给模型；
        模型给出终答就成了流尾那条 assistant 消息；仍请求工具 / 仍不可解析则不追加
        消息，这一轮按"未产出终答"收尾——唯一例外是收尾输出仍带终答信封意图
        （`_envelope_final_text`），此时原样收尾。`stop_reason` 原样保留，只是
        "有没有回答"改由流判定（`harness.context.final_assistant_text`）。
        """
        notice = _WRAP_UP_REASONS.get(stop_reason)
        if notice is not None:
            notice_text = _WRAP_UP_NOTICE.format(reason=notice)
            if stop_reason == STOP_INVALID_TOOL_DECISION and decision and decision.is_invalid:
                details = []
                if decision.error:
                    details.append(f"错误原因：{decision.error}")
                if decision.raw:
                    raw_snippet = decision.raw.strip()
                    if len(raw_snippet) > 2000:
                        raw_snippet = raw_snippet[:2000] + "\n... [truncated]"
                    details.append(f"上次模型输出：\n```\n{raw_snippet}\n```")
                if details:
                    notice_text = notice_text + "\n\n" + "\n\n".join(details)
            context.append(system_message(notice_text))
            decision = self._decide(
                context,
                step=step,
                tool_spec_provider=tool_spec_provider,
            )
            if decision.is_final:
                context.append(
                    {"role": "assistant", "content": decision.final_response}
                )
            else:
                # 收尾调用仍解析失败、但输出带着明确的终答信封意图（含
                # final_response、不含 tool_call）：原样收尾。这是本轮最后
                # 一次机会——再判死用户就什么都收不到了。
                envelope = _envelope_final_text(decision)
                if envelope:
                    context.append({"role": "assistant", "content": envelope})
        return LoopResult(
            stop_reason=stop_reason,
            step=step,
            tool_requests=tuple(executed),
        )

    def _run_step(
        self,
        context: HarnessContext,
        *,
        step: int,
        executed: list[ToolCall],
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None]
        | None,
    ) -> LoopResult | None:
        # 取消点固定在"步与步之间"：绝不在取消后继续发起 LLM 或工具调用，
        # 也不会把观测插进助手消息与它自己的响应之间。已发出的那一次调用会跑完
        # —— 工具执行中途无法安全打断，边界只能定在步之间。
        # 取消**不补收尾调用**：用户已要求停下，再花一次模型调用是反着来的。
        if self._cancel_check is not None and self._cancel_check():
            return LoopResult(
                stop_reason=STOP_CANCELLED,
                step=step,
                tool_requests=tuple(executed),
            )

        # 轮内**没有**任何压缩点：跨轮上下文规模由记录层的 `compact` 标记控制
        # （见本文件顶部不变量）。也因此这里不存在"压缩插进助手消息与它自己的
        # 观测之间"的风险——那条不变量只是对将来新增每步逻辑的提醒。

        decision = self._decide(
            context,
            step=step,
            tool_spec_provider=tool_spec_provider,
        )

        if decision.is_invalid:
            # 宽容 final（lenient_final，默认关）：修复重试耗尽后，模型最后
            # 一次输出仍有实质内容（裸 Markdown 总结 / 空 tool_call 等）时，
            # 把该输出原样作为 final 内容收尾，不再判死。2026-10 编排冒烟实测：
            # 执行者完成全部工作、自跑 65 个测试通过，仅因收尾总结忘套协议
            # 信封被 invalid 判死——有确定性验收兜底的场景，误判 final 的代价
            # 可被 verify / 修复轮回收，远小于判死；空输出（无实质内容）仍判死。
            #
            # 终答信封降级（恒开、与 lenient_final 无关）：输出带着明确的
            # 终答意图（含 final_response、不含 tool_call——见
            # `_envelope_final_text`）时，即使 lenient_final 关着也原样收尾。
            # 主聊天路径没有验收兜底，判死的代价是用户收不到任何回答，而
            # 误判的代价只是终答里带着残缺 JSON 原文。
            raw_text = (decision.raw or "").strip()
            lenient = (
                self._config.lenient_final and bool(raw_text)
            ) or bool(_envelope_final_text(decision))
            if lenient:
                context.append(
                    {"role": "assistant", "content": decision.raw}
                )
                return LoopResult(
                    stop_reason=STOP_FINAL_RESPONSE,
                    step=step,
                    tool_requests=tuple(executed),
                )
            return self._finish(
                context,
                stop_reason=STOP_INVALID_TOOL_DECISION,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
                decision=decision,
            )
        if decision.is_final:
            # 终答是**流里的一条普通消息**：先 append 再结束。它是"这一轮产出了回答"
            # 的唯一判据（见 harness.context.final_assistant_text）——运行结果对象
            # 不再另行携带用户可见文本。
            context.append(
                {"role": "assistant", "content": decision.final_response}
            )
            return LoopResult(
                stop_reason=STOP_FINAL_RESPONSE,
                step=step,
                tool_requests=tuple(executed),
            )

        requests = decision.tool_requests
        if not requests:
            return self._finish(
                context,
                stop_reason=STOP_INVALID_TOOL_DECISION,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )

        # 助手决策按 OpenAI 兼容 wire 格式回灌：每个 tool_call 必须有且恰好有一条
        # role=tool 的响应消息，否则服务端直接 400。content 取
        # `decision.assistant_content`（native 路径 = 模型自己的叙述，必须留在流里；
        # 文本协议路径 = 空串，那里的 raw 信封与 tool_calls 内容重复、会重复计费，
        # 理由见 `harness/decision.py`）。thinking 只进旁路 `raw`，绝不回灌。
        context.append(
            {
                "role": "assistant",
                "content": decision.assistant_content,
                "tool_calls": [
                    {
                        "id": request.request_id,
                        "type": "function",
                        "function": {
                            "name": request.tool_name,
                            "arguments": json.dumps(
                                request.arguments or {},
                                ensure_ascii=False,
                            ),
                        },
                    }
                    for request in requests
                ],
            },
            raw={"reasoning": decision.reasoning} if decision.reasoning else None,
        )

        for index, request in enumerate(requests):
            stopped = self._execute_request(
                context,
                request=request,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )
            if stopped is not None:
                if stopped.stop_reason == STOP_PENDING_CONFIRMATION:
                    # 同一决策里排在待确认请求之后的调用本轮不会再执行，但它们的
                    # tool_call 已随助手消息上网：补占位观测，保持"一个 tool_call
                    # 恰好一条 tool 响应"。（待确认请求本身不加占位——恢复后由
                    # 真实执行结果回灌。）
                    for remaining in requests[index + 1 :]:
                        context.append(
                            tool_observation_message(
                                tool_call_id=remaining.request_id,
                                content="（未执行：前序工具调用等待用户确认，本轮暂停。）",
                                status="error",
                            )
                        )
                return stopped

        if not self._continue_signal.should_continue():
            return self._finish(
                context,
                stop_reason=STOP_LOOP_EXHAUSTED,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )
        return None

    def _decide(
        self,
        context: HarnessContext,
        *,
        step: int,
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None]
        | None,
    ) -> DecisionSet:
        """询问模型并处理 invalid 修复重试，返回有效 DecisionSet。

        流式分派（P1）：`streaming_enabled` 且后端实现了 respond_streaming 时
        走流式路径，增量经 _emit_delta 实时外发（sink-only，不进事件表）；否则
        回退 respond（事件流与开关前完全一致）。回撤契约（P2）也收敛在决策点：
        解析出的决策不是终答时（含 invalid 触发修复重试），本轮已流出的增量
        全部作废——在 EVENT_DECISION 之后发一条 reset，消费端据此清空半截文本。
        聚合结果与非流式同构，adapter / 门禁 / 回灌完全不感知走了哪条路径。
        """
        specs = tool_spec_provider() if tool_spec_provider is not None else None
        # hasattr 探测而非协议继承：结构化 Protocol 不给鸭子类型注入默认方法。
        respond_streaming = (
            getattr(self._model, "respond_streaming", None)
            if self._streaming_enabled
            else None
        )
        streamed_any = False

        for repair_attempt in range(
            self._failure_policy.max_json_repair_retries + 1
        ):
            self._emit(
                EVENT_LLM_START,
                step=step,
                payload={"repair_attempt": repair_attempt},
            )

            if respond_streaming is not None:

                def on_delta(delta: LLMStreamDelta) -> None:
                    nonlocal streamed_any
                    streamed_any = True
                    self._emit_delta(
                        step=step,
                        payload={
                            "kind": delta.kind,
                            "text": delta.text,
                            "tool_index": delta.tool_index,
                            "tool_id": delta.tool_id,
                            "tool_name": delta.tool_name,
                            "tool_arguments": delta.tool_arguments,
                            "finish_reason": delta.finish_reason,
                            "repair_attempt": repair_attempt,
                        },
                    )

                response = respond_streaming(
                    context.messages(), specs, on_delta=on_delta
                )
            else:
                response = self._model.respond(context.messages(), specs)

            self._emit(
                EVENT_LLM_END,
                step=step,
                payload={
                    "repair_attempt": repair_attempt,
                    "content_length": len(response.content or ""),
                },
            )
            decision = self._adapter.from_llm_response(response)
            self._emit(
                EVENT_DECISION,
                step=step,
                payload={
                    "repair_attempt": repair_attempt,
                    "kind": decision.kind,
                    "request_count": len(decision.tool_requests),
                },
            )
            if respond_streaming is not None and streamed_any and not decision.is_final:
                # 决策回撤契约（P2）：本轮已流出的增量文本不是给用户看的终答——
                # native 工具轮的 content 会被解析层忽略、mixed 的 final 文本同样
                # 被丢弃、invalid 终局则整轮按失败收尾。发 reset 让消费端清空气泡，
                # 保证"流式文本 = 终答"不变量；否则后续步骤的真终答会与废文本
                # 拼在同一气泡里，直到 done 才被整体替换纠正，中间过程是错的。
                # （invalid 且可重试时：此处已 reset，循环顶部的重试 reset 因
                # streamed_any 已清零而不再触发，不会双重回撤。）
                self._emit_delta(
                    step=step,
                    payload={
                        "reset": True,
                        "repair_attempt": repair_attempt,
                    },
                )
                streamed_any = False
            if not decision.is_invalid:
                return decision
            if self._failure_policy.should_retry_invalid(repair_attempt):
                # 构建包含错误原因与上次原始输出的修复提示
                parts = [_REPAIR_PROMPT]
                if decision.error:
                    parts.append(f"错误原因：{decision.error}")
                if decision.raw:
                    raw_snippet = decision.raw.strip()
                    if len(raw_snippet) > 2000:
                        raw_snippet = raw_snippet[:2000] + "\n... [truncated]"
                    parts.append(f"上次模型输出：\n```\n{raw_snippet}\n```")
                if decision.repair_reason:
                    parts.append(f"解析修复记录：{decision.repair_reason}")
                context.append(system_message("\n\n".join(parts)))
                continue
            return decision
        # 不可达：range 至少执行一次。
        raise RuntimeError("_decide 未产出 DecisionSet。")  # pragma: no cover

    def _execute_request(
        self,
        context: HarnessContext,
        *,
        request: ToolCall,
        step: int,
        executed: list[ToolCall],
        tool_spec_provider: Callable[[], Sequence[dict[str, Any]] | None] | None,
        approved: bool = False,
    ) -> LoopResult | None:
        """单请求处理：门禁（允许→权限→去重）→ 执行 → 观测。

        返回应立即终止的 LoopResult（含 pending）；approved=True 表示请求已
        通过用户确认，跳过允许/权限/去重检查并直接执行。

        门禁拒绝时**必须为这个请求补一条占位观测**再返回：它的 tool_call 已随助手
        消息上网，缺响应会让流不闭合（真实服务端直接 400），也让"一个 tool_call
        恰好一条响应"这条不变量失效。唯一的例外是待确认暂停——那里由恢复路径回灌
        真实结果。
        """
        if not approved:
            if not self._allowed_gate.allows(request):
                self._deny_request(
                    context,
                    request,
                    f"（未执行：工具 {request.tool_name} 未获授权。）",
                )
                return self._finish(
                    context,
                    stop_reason=STOP_UNSELECTED_TOOL,
                    step=step,
                    executed=executed,
                    tool_spec_provider=tool_spec_provider,
                )

            permission = self._permission_gate.decide(request)
            if not permission.allowed:
                if permission.requires_confirmation:
                    self._pending_request = request
                    self._emit(
                        EVENT_PERMISSION_REQUEST,
                        step=step,
                        payload={
                            "tool_name": request.tool_name,
                            "arguments": request.arguments,
                            "reason": permission.reason,
                        },
                    )
                    return LoopResult(
                        stop_reason=STOP_PENDING_CONFIRMATION,
                        step=step,
                        tool_requests=tuple(executed),
                    )
                self._deny_request(
                    context,
                    request,
                    f"（未执行：{permission.reason or '工具调用被权限策略拒绝。'}）",
                )
                return self._finish(
                    context,
                    stop_reason=STOP_PERMISSION_DENIED,
                    step=step,
                    executed=executed,
                    tool_spec_provider=tool_spec_provider,
                )

            repeat = self._repeat_guard.check(request)
            if not repeat.ok:
                self._deny_request(context, request, f"（未执行：{repeat.reason}）")
                return self._finish(
                    context,
                    stop_reason=STOP_MAX_SAME_TOOL_CALLS,
                    step=step,
                    executed=executed,
                    tool_spec_provider=tool_spec_provider,
                )
        else:
            # 恢复路径：直接预占去重槽位（暂停时未计次）。
            self._repeat_guard.mark_executed(request)

        observation = self._run_tool(
            context,
            request=request,
            step=step,
            executed=executed,
        )

        # 验证回路：只读观测给判定，不通过就把修复提示回灌给模型。
        verdict = self._verification_policy.verify(
            request=request,
            observation=observation,
            step=step,
        )
        if not verdict.ok:
            self._emit(
                EVENT_VERIFICATION,
                step=step,
                payload={
                    "tool_name": request.tool_name,
                    "reason": verdict.reason,
                    "attempt": self._verification_attempts,
                },
            )
            if self._verification_attempts < self._config.max_verification_retries:
                self._verification_attempts += 1
                context.append(
                    system_message(verdict.hint or _DEFAULT_VERIFICATION_HINT)
                )

        if (
            observation.status == "error"
            and self._failure_policy.fail_fast_on_tool_error
        ):
            return self._finish(
                context,
                stop_reason=STOP_TOOL_FAILED_FAST,
                step=step,
                executed=executed,
                tool_spec_provider=tool_spec_provider,
            )
        return None

    @staticmethod
    def _deny_request(
        context: HarnessContext,
        request: ToolCall,
        content: str,
    ) -> None:
        """为被门禁拦下的请求补一条占位观测（保持流闭合）。"""
        context.append(
            tool_observation_message(
                tool_call_id=request.request_id,
                content=content,
                status="error",
            )
        )

    def _run_tool(
        self,
        context: HarnessContext,
        *,
        request: ToolCall,
        step: int,
        executed: list[ToolCall],
    ):
        """执行单个工具并把观测回灌进 context；返回 ToolObservation。"""
        self._emit(
            EVENT_TOOL_START,
            step=step,
            payload={
                "tool_name": request.tool_name,
                "tool_call_id": request.request_id,
                # 模型下发的真实参数：GUI 工具卡片要能回答“模型实际发了什么”
                # （此前事件只带工具名，webapp 的 tool_call_start 分支因此永不
                # 可达，参数与结果对用户完全不可见——CLI 侧同样只有工具名）。
                # dict() 拷贝：调用方事后改动原 dict 不影响已发事件。
                "arguments": dict(request.arguments or {}),
            },
        )
        observation = self._broker.execute(request)
        executed.append(request)
        # 观测预算：只截断进入上下文的文本，ToolObservation 本身保持不变
        # （data/error 仍供验证策略等下游读取）。
        content, truncated = truncate_observation(
            observation.content,
            self._config.max_tool_result_chars,
        )
        context.append(
            tool_observation_message(
                tool_call_id=observation.tool_call_id,
                content=content,
                status=observation.status,
                error=observation.error,
            ),
            # 被截掉的完整输出进旁路原文（只审计、永不回放）：记录层因此仍能回答
            # "工具原本返回了什么"，而流里保持"模型当时看到了什么"。
            raw={"content": observation.content} if truncated else None,
        )
        self._emit(
            EVENT_TOOL_END,
            step=step,
            payload={
                "tool_name": request.tool_name,
                "tool_call_id": observation.tool_call_id,
                "success": observation.status == "success",
                # 真实结果与失败原因（未经上下文预算截断的原文）+ 退出码。
                # 注意命令类工具 exit_code≠0 时 status 仍是 success——失败
                # 信息在 exit_code 与 stderr 里（agent_tools/command_tools.py
                # 的约定），所以“成功/失败”的展示判据必须是 exit_code，不是
                # success：后者只表示“工具自身没抛异常”。
                "content": observation.content,
                "error": observation.error,
                "exit_code": _exit_code_of(observation),
                "content_chars": len(observation.content or ""),
                "truncated": truncated,
            },
        )
        return observation
