"""harness 运行器壳（M2 / M4）：把 LoopEngine 结果映射回 AgentRunResult。

用途：在不改对外 `AgentRunResult` 字段的前提下，让 chat.py / GUI 后端的
单轮 agent 路径切到新语义（LoopEngine + adapters）；M4 起旧 AgentRunner
已下线，`AgentRunConfig` / `AgentRunResult` 两个兼容数据类随本模块维护。

边界说明：
- 工具“计划/选择”与 prompt/schema 组装属于上层策略，经构造参数注入；
  本模块只负责编排 LoopEngine 并把结果映射回兼容类型；
- 权限确认（pending）目前为进程内同 runner 的暂停/恢复；落盘重启级恢复
  （LoopState 持久化）在阶段 5 补齐；
- import 豁免范围（WP2 收紧）：仅 `runner.py` / `session.py` 允许 import
  基础设施 `agent.*`（errors / progress / trace），不得 import 产品层
  （memory / persona / mediator / prompt / skills）；协议对象统一来自
  `harness.protocol`。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from harness.adapters import (
    LLMChatBackend,
    PolicyPermissionGate,
    RegistrySpecProvider,
    RegistryToolExecutor,
)
from harness.context import HarnessContext, final_assistant_text
from harness.loop import LoopConfig, LoopEngine
from harness.pending import (
    ACTION_TYPE_APPROVAL,
    ACTION_TYPE_CONTINUATION,
    LoopState,
)
from harness.policies import AllowedToolGate, PermissionGate, RepeatGuard
from harness.protocol import ToolCall


@dataclass(frozen=True)
class AgentRunConfig:
    """旧 AgentRunConfig 兼容数据类（M4 起随 harness.runner 维护）。

    只保留真正被消费的字段：挑选工具数与 reasoning 字段的消费者已在 M4 移除
    （全量工具 schema 进静态前缀），继续声明即为“文档撒谎”，故一并删除。
    """

    max_tool_steps: int = 10
    max_same_tool_calls: int = 1
    max_tool_result_chars: int = 4000
    continuation_tool_steps: int = 2
    max_json_repair_retries: int = 1
    max_verification_retries: int = 0


@dataclass(frozen=True)
class AgentRunResult:
    """旧 AgentRunResult 兼容数据类（对外字段保持稳定）。

    `selected_skills` 字段已随技能选择下线（2026-09）删除——技能不再参与逐轮选择，
    也没有任何写入点；对外契约里只剩 `selected_tools`（= 本会话允许的全部工具名）。
    """

    final_response: str
    selected_tools: list[str]
    tool_calls: list[dict]
    stop_reason: str
    trace_id: str | None = None
    # harness 路径恒为 None：挂起 id 是 LoopState 落盘现场时才产生的
    # （harness/session.py 的 _export_pending_state → TurnContext.pending_action_id），
    # LoopEngine 不构造它。字段保留仅为对外字段稳定，不要用它判断是否挂起；
    # 判挂起用 stop_reason，取待审批请求用 runner.pending_request。
    pending_action_id: str | None = None


def loop_config_from_agent_run_config(agent_config: AgentRunConfig) -> LoopConfig:
    """把旧 AgentRunConfig 字段映射为 LoopConfig（过渡期兼容）。"""
    return LoopConfig(
        max_steps=getattr(agent_config, "max_tool_steps", None) or 10,
        max_same_tool_calls=(
            getattr(agent_config, "max_same_tool_calls", None) or 1
        ),
        max_json_repair_retries=(
            getattr(agent_config, "max_json_repair_retries", None) or 1
        ),
        # 修复：continuation 额度此前未映射，导致 pending_more_steps 不可达。
        continuation_steps=max(
            0,
            int(getattr(agent_config, "continuation_tool_steps", 0) or 0),
        ),
        # 工具观测进入上下文前的字符上限（0 = 不限制）。
        max_tool_result_chars=max(
            0,
            int(getattr(agent_config, "max_tool_result_chars", 0) or 0),
        ),
        # 验证失败时的修复提示额度（0 = 关闭验证回路）。
        max_verification_retries=max(
            0,
            int(getattr(agent_config, "max_verification_retries", 0) or 0),
        ),
    )


def executed_requests_to_tool_call_dicts(
    requests: Sequence[ToolCall],
) -> list[dict[str, Any]]:
    """把已执行请求映射为 AgentRunResult.tool_calls 的兼容条目。

    `success=True` / `status="executed"` 是兼容壳的**近似**：能进 LoopResult 的
    tool_requests 只表示“该请求已被派发执行”，不含成败。真实成败与耗时在 trace
    里（HarnessEventRouter/TraceBackfill 按 tool_call_id 回填）与工具观测里。
    需要判断成败的下游请读 trace，不要读这里的字段。
    """
    tool_calls: list[dict[str, Any]] = []
    for request in requests:
        tool_calls.append(
            {
                "tool_name": request.tool_name,
                "arguments": dict(request.arguments or {}),
                "reason": request.reason,
                "intent": request.intent,
                "request_id": request.request_id,
                "success": True,
                "status": "executed",
                "content": "",
                "error": "",
            }
        )
    return tool_calls


def loop_run_to_agent_run_result(
    loop_result,
    *,
    final_response: str = "",
    selected_tools: Sequence[str] = (),
    trace_id: str | None = None,
) -> AgentRunResult:
    """把 harness LoopRun 映射成兼容的 AgentRunResult（过渡期壳）。

    `final_response` 由调用方从**消息流**里取（`final_assistant_text`）：LoopResult
    只带控制信号，不再携带用户可见文本。
    """
    result = loop_result.result
    return AgentRunResult(
        final_response=final_response,
        selected_tools=list(selected_tools),
        tool_calls=executed_requests_to_tool_call_dicts(result.tool_requests),
        stop_reason=result.stop_reason,
        trace_id=trace_id,
        # LoopResult 不产出挂起 id（也没有 trace_id 可回落）：两个值只能由调用方给。
        pending_action_id=None,
    )


class HarnessRunner:
    """新语义运行器壳：LoopEngine + 真实接缝适配，输出 AgentRunResult。

    生命周期：一个 runner 持有**一个**引擎与一份上下文，跨 run / resume 复用——
    进程内确认流正是靠这一点做到“不重问模型直接执行被暂停的请求”。因此同一个
    runner 不适合并发跑多个 turn；多轮对话请一轮新建一个 runner（HarnessSession
    就是这么做的）。
    """

    def __init__(
        self,
        *,
        llm_client,
        tool_registry,
        permission_gate: PermissionGate | None = None,
        permission_policy=None,
        allowed_tool_names: Iterable[str] | None = None,
        config: LoopConfig | None = None,
        event_sink=None,
        user_message: str = "",
        verification_policy=None,
        # 流式开关（P1）：经构造参数链路（config → session → runner）注入引擎，
        # 刻意不进 LoopConfig——避免触碰 loop_config_from_dict 的持久化契约。
        streaming_enabled: bool = False,
    ) -> None:
        # 延迟导入：agent.permissions 只在“没显式注入 permission_gate”时才用到。
        # 入口层通常自行构造 gate，因此常规路径不会加载产品层模块。
        from agent.permissions import ToolPermissionPolicy

        self._llm_client = llm_client
        self._registry = tool_registry
        self._allowed_names = list(allowed_tool_names or [])
        self._config = config or LoopConfig()
        self._event_sink = event_sink
        self._user_message = user_message
        self._verification_policy = verification_policy
        self._streaming_enabled = bool(streaming_enabled)

        if permission_gate is None:
            policy = permission_policy or ToolPermissionPolicy()
            permission_gate = PolicyPermissionGate(
                policy,
                tool_registry,
                user_message=user_message,
            )
        self._permission_gate = permission_gate
        self._backend = LLMChatBackend(llm_client)
        self._executor = RegistryToolExecutor(tool_registry)
        self._specs = RegistrySpecProvider(tool_registry, self._allowed_names)
        # 引擎与最后上下文跨 run/resume 复用（进程内确认流）。
        self._engine: LoopEngine | None = None
        self._context: HarnessContext | None = None

    @property
    def allowed_tool_names(self) -> list[str]:
        return list(self._allowed_names)

    @property
    def pending_request(self):
        """最近一次 run() 权限暂停时记录的 ToolCall（若无暂停返回 None）。"""
        if self._engine is None:
            return None
        return self._engine.pending_request

    @property
    def pending_step(self):
        """最近一次挂起（权限暂停或 continuation）时的步数。"""
        if self._engine is None:
            return None
        return self._engine.pending_step

    @property
    def tail_messages(self) -> list[dict[str, Any]]:
        """最近一次 run 的 ephemeral_tail（wire 消息，只读深拷贝）。"""
        if self._context is None:
            return []
        return self._context.ephemeral_tail

    @property
    def record_raws(self) -> list[dict[str, Any] | None]:
        """与 `tail_messages` 逐位对应的旁路原文（只落盘审计，永不回放）。"""
        if self._context is None:
            return []
        return self._context.tail_raws

    def _final_response(self) -> str:
        """本轮终答（流尾最后一条不带 tool_calls 的 assistant 消息）。

        只是把它读出来填进对外的兼容字段；没有终答时返回空串，上层据此判定"这一轮
        没产出回答"。见 `harness.context.final_assistant_text`。
        """
        if self._context is None:
            return ""
        return final_assistant_text(self._context.ephemeral_tail)

    def set_allowed_tool_names(self, tool_names: Iterable[str]) -> None:
        """替换允许名单。

        必须与 spec provider 同步：在当前语义下“允许名单”同时就是“发给模型的
        schema 集合”（全量 schema 静态进前缀），只改一处会出现门禁放行但模型看不到
        该工具 schema（或反之）的错配。已建好的引擎不会跟着变，故应在 run() 之前调用。
        """
        self._allowed_names = list(tool_names or [])
        self._specs.set_tool_names(self._allowed_names)

    def _new_engine(
        self,
        *,
        config: LoopConfig,
        allowed_names: Sequence[str],
        repeat_seen: dict[str, int] | None = None,
        pending_request: ToolCall | None = None,
        pending_step: int | None = None,
    ) -> LoopEngine:
        """建一个绑定"当前允许名单 + 给定配置"的引擎（三条路径唯一构造点）。

        三条路径（首次 run / 进程内暂停恢复 / 从 LoopState 快照恢复）此前各写
        一遍 `LoopEngine(...)`，其中 `_resolved_engine` 那份**刻意**不带
        repeat_guard 与 pending 现场，靠与另两份逐行比对才能确认差异是有意的；
        现在差异全部显式体现在参数上（默认值即"首次 run"那一份）。
        """
        extra: dict[str, Any] = {}
        # `repeat_seen` 为空等价于不传：`RepeatGuard` 的默认就是"计次为空、上限取
        # 配置里的 max_same_tool_calls"，与引擎内部的默认构造完全一致。
        if repeat_seen:
            extra["repeat_guard"] = RepeatGuard(
                max_same_tool_calls=config.max_same_tool_calls,
                seen=repeat_seen,
            )
        return LoopEngine(
            model=self._backend,
            executor=self._executor,
            allowed_gate=AllowedToolGate(set(allowed_names) if allowed_names else None),
            permission_gate=self._permission_gate,
            config=config,
            event_sink=self._event_sink,
            verification_policy=self._verification_policy,
            streaming_enabled=self._streaming_enabled,
            initial_pending_request=pending_request,
            initial_pending_step=pending_step,
            **extra,
        )

    @property
    def _resolved_engine(self) -> LoopEngine:
        # 惰性构建：构造 runner 时还不知道是否真会 run（session 可能只读
        # allowed_tool_names）；一旦建成即复用，保证上下文与去重状态连续。
        if self._engine is None:
            self._engine = self._new_engine(
                config=self._config,
                allowed_names=self._allowed_names,
            )
        return self._engine

    def run(
        self,
        messages: list[dict[str, Any]],
        user_message: str | None = None,
        *,
        trace_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentRunResult:
        """新语义单轮执行；messages 视为 stable_prefix（schema 由上层组装）。

        `user_message` 形参只为兼容旧调用方签名（旧 runner 用它做日志与权限判定）
        而保留：新路径下用户输入已在 prompt 装配阶段并入 messages，故这里显式丢弃。
        每次 run 都新建 Context——stable_prefix 由调用方给定，tail 从空开始。

        `cancel_check` 由上层按轮注入（引擎在本 runner 内复用，不能只在构造时固定）：
        返回 True 时循环会在下一个步边界停下并给出 `stop_reason="cancelled"`。
        """
        del user_message
        context = HarnessContext(stable_prefix=list(messages))
        self._context = context
        engine = self._resolved_engine
        engine.set_cancel_check(cancel_check)
        loop_run = engine.run(
            context,
            tool_spec_provider=self._specs.tool_specs,
        )
        return loop_run_to_agent_run_result(
            loop_run,
            final_response=self._final_response(),
            selected_tools=self._allowed_names,
            trace_id=trace_id,
        )

    def resume_after_approval(
        self,
        *,
        trace_id: str | None = None,
    ) -> AgentRunResult:
        """确认被暂停请求后恢复（同一 runner/进程内；落盘恢复走 resume_from_state）。"""
        engine = self._resolved_engine
        if engine.pending_request is None or self._context is None:
            raise ValueError(
                "没有待审批的请求；请先调用 run() 得到 pending_confirmation。"
            )
        loop_run = engine.resume_with_approval(
            self._context,
            tool_spec_provider=self._specs.tool_specs,
        )
        return loop_run_to_agent_run_result(
            loop_run,
            final_response=self._final_response(),
            selected_tools=self._allowed_names,
            trace_id=trace_id,
        )

    def _export_state(
        self,
        *,
        engine: LoopEngine,
        context: HarnessContext,
        action_type: str,
        tool_call: ToolCall | None,
        user_message: str,
        reason: str,
        trace_id: str | None,
    ) -> LoopState:
        """把当前挂起现场导成可落盘的 `LoopState`（两个 pending_* 的唯一实现）。

        两类挂起只差 `action_type` 与 `tool_call`（continuation 不挂具体工具），
        其余 13 个字段逐个照抄——`LoopState` 每加一个字段都要改两处、漏一处就是
        "恢复出来的现场静默少一项"，因此收敛到这一处。`engine` / `context` 由调用方
        传进来（它俩已各自校验过非 None）。
        """
        return LoopState(
            id=uuid.uuid4().hex[:8],
            action_type=action_type,
            status="pending",
            user_message=user_message,
            reason=reason,
            tool_call=tool_call,
            context_snapshot=context.snapshot(),
            current_step=engine.pending_step or 0,
            repeat_seen=engine.repeat_seen,
            event_log_pos=engine.event_log_pos,
            config=self._config,
            allowed_tool_names=tuple(self._allowed_names),
            trace_id=trace_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def pending_state(
        self,
        *,
        user_message: str = "",
        trace_id: str | None = None,
        reason: str = "",
    ) -> LoopState:
        """导出当前权限暂停现场为可落盘的 LoopState（阶段 5）。

        要求 run() 已因权限确认暂停（pending_request 非空）。
        """
        engine = self._engine
        if engine is None or engine.pending_request is None or self._context is None:
            raise ValueError(
                "没有待审批的请求；请先调用 run() 得到 pending_confirmation。"
            )
        return self._export_state(
            engine=engine,
            context=self._context,
            action_type=ACTION_TYPE_APPROVAL,
            tool_call=engine.pending_request,
            user_message=user_message,
            reason=reason,
            trace_id=trace_id,
        )

    def pending_continuation_state(
        self,
        *,
        user_message: str = "",
        trace_id: str | None = None,
        reason: str = "工具调用达到步数上限，需要用户确认后继续。",
    ) -> LoopState:
        """导出步数上限挂起（continuation）现场为可落盘的 LoopState。"""
        engine = self._engine
        if engine is None or engine.pending_step is None or self._context is None:
            raise ValueError(
                "没有待继续的循环；请先通过 run() 得到 pending_more_steps。"
            )
        return self._export_state(
            engine=engine,
            context=self._context,
            action_type=ACTION_TYPE_CONTINUATION,
            tool_call=None,
            user_message=user_message,
            reason=reason,
            trace_id=trace_id,
        )

    def _resume_from_state(self, state: LoopState, *, continuation: bool) -> AgentRunResult:
        """从持久化 `LoopState` 恢复（两份 resume_*_from_state 的唯一实现）。

        用于进程重启后的 /confirm：llm/registry/permission 由当前会话重新注入，
        循环内部状态（pending_request/step/去重 seen）取自快照。

        名单与配置以**快照**为准（而不是当前 runner 的）：重启后注册表或配置可能
        已经变了，若改用当前值，门禁就会与当初已经上网的 schema 前缀不一致。

        两类挂起的差别全部体现在 `continuation` 上：approval 必须有快照里的
        tool_call（否则没有可执行的请求），并把它作为 `initial_pending_request`
        注入；continuation 只把 `pending_step` 灌回去，让下一轮接着决策。
        """
        if state.context_snapshot is None:
            raise ValueError("LoopState 缺少恢复所需的现场（context_snapshot）。")
        if not continuation and state.tool_call is None:
            raise ValueError("LoopState 缺少恢复所需的现场（context/tool_call）。")
        config = state.config or self._config
        allowed_names = list(state.allowed_tool_names or self._allowed_names)
        self._allowed_names = allowed_names
        self._specs.set_tool_names(allowed_names)
        self._context = HarnessContext.from_snapshot(state.context_snapshot)
        self._engine = self._new_engine(
            config=config,
            allowed_names=allowed_names,
            repeat_seen=state.repeat_seen,
            pending_request=None if continuation else state.tool_call,
            pending_step=state.current_step,
        )
        resume = (
            self._engine.resume_with_continuation
            if continuation
            else self._engine.resume_with_approval
        )
        loop_run = resume(
            self._context,
            tool_spec_provider=self._specs.tool_specs,
        )
        return loop_run_to_agent_run_result(
            loop_run,
            final_response=self._final_response(),
            selected_tools=allowed_names,
            trace_id=state.trace_id,
        )

    def resume_from_state(self, state: LoopState) -> AgentRunResult:
        """从持久化 LoopState 恢复（approval 类）：不重问模型直接执行挂起的请求。"""
        return self._resume_from_state(state, continuation=False)

    def resume_with_continuation(
        self,
        *,
        trace_id: str | None = None,
    ) -> AgentRunResult:
        """确认继续后恢复（同一 runner/进程内；落盘恢复走 resume_continuation_from_state）。"""
        engine = self._resolved_engine
        if engine.pending_step is None or self._context is None:
            raise ValueError(
                "没有待继续的循环；请先通过 run() 得到 pending_more_steps。"
            )
        loop_run = engine.resume_with_continuation(
            self._context,
            tool_spec_provider=self._specs.tool_specs,
        )
        return loop_run_to_agent_run_result(
            loop_run,
            final_response=self._final_response(),
            selected_tools=self._allowed_names,
            trace_id=trace_id,
        )

    def resume_continuation_from_state(self, state: LoopState) -> AgentRunResult:
        """从持久化 continuation LoopState 恢复：重建引擎/上下文并续跑。"""
        return self._resume_from_state(state, continuation=True)
