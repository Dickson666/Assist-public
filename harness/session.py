"""harness 会话门面：一次 turn 的 prepare → run → finalize。

为什么存在：trace / cost / progress / pending 接线原先在 chat.py、
web/server.py、webapp/backend/app/service.py 各写一遍。本模块把它收敛为
一个对象，产品层只注入端口与钩子。

边界：
- 不 import memory / persona / mediator / prompt / skills；
- 不读全局配置；开关全部经构造参数与 TurnRequest 传入；
- 钩子与后置处理的异常不得让 turn 崩溃，统一写 trace error 事件。

会话记录（`harness.conversation.ConversationLog`）也由本模块持有：run 前把历史注入
到当前轮输入之前；turn 结束时把**本轮新增的消息逐条落盘**再落一条轮标记。历史不再被
"折叠"成别的形状——记录就是模型看到的那条流。挂起轮不落盘（现场在 LoopState 里，
等 /confirm 续跑或拒绝时闭合）；取消轮与内部原因终止的轮照常落消息，但轮标记为
aborted，不写用户可见回答、不跑完成钩子。

turn 执行序列（固定，入口不得自创顺序）：
    取会话历史 → 组装 messages → 注入历史 → prefix_digest → new_trace →
    event_router → runner → cost scope 内 run → postprocess →
    trace 回填落盘 → pending/完成钩子 → 落盘本轮消息与轮标记 → ctx
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, Sequence

from agent.errors import AgentErrorEvent, AgentErrorType
from agent.progress import ProgressSink
from agent.trace import AgentTrace, AgentTraceLogger
from harness.context import (
    final_assistant_text,
    insert_history_before_current_turn,
    prefix_digest_for,
)
from harness.conversation import (
    TURN_STATUS_ABORTED,
    TURN_STATUS_COMPLETED,
    ConversationLog,
)
from harness.events import HarnessEventRouter
from harness.loop import STOP_CANCELLED, STOP_PENDING_MORE_STEPS, LoopConfig
from harness.pending import LoopState, LoopStateStore
from harness.protocol import ROLE_USER, ToolCall
from harness.runner import (
    AgentRunConfig,
    AgentRunResult,
    HarnessRunner,
    loop_config_from_agent_run_config,
)

# postprocess 结果写 trace 事件时的默认类型（入口可经 TurnRequest 覆盖）。
POSTPROCESS_EVENT_DEFAULT = "postprocess"

# 两个“挂起待确认”的 stop_reason：它们不做 output postprocess，而是走 pending 分支。
PENDING_STOP_REASONS = frozenset({"pending_confirmation", STOP_PENDING_MORE_STEPS})


# ---------- 端口（产品层实现，harness 只认识协议） ----------


class PersonaProvider(Protocol):
    """persona/profile.py:PersonaProfile 结构上已满足本协议。"""

    @property
    def full_persona(self) -> str: ...

    @property
    def safety_boundary(self) -> str: ...


class PrefixSnapshot(Protocol):
    """prompt/profile.py:PrefixProfile 结构上已满足本协议。"""

    @property
    def system_prompt(self) -> str: ...

    @property
    def safety_boundary(self) -> str: ...

    @property
    def tool_use_prompt(self) -> str: ...

    @property
    def tool_specs(self) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class PromptParts:
    """装配输入（结构化）。装配实现由 PromptAssembler 端口提供。"""

    user_message: str
    persona: PersonaProvider | None = None
    system_prompt: str = ""
    tool_use_prompt: str = ""
    important_memory_context: str = ""
    conversation_summary: str = ""
    active_constraints: Sequence[str] = ()
    recent_messages: Sequence[dict[str, Any]] = ()
    tool_specs: Sequence[dict[str, Any]] = ()
    mode: str = "tool_call"
    max_prompt_characters: int | None = None  # WP4：映射 PromptBudget


class PromptAssembler(Protocol):
    def assemble(self, parts: PromptParts) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class PostprocessOutput:
    final_response: str
    detail: dict[str, Any] = field(default_factory=dict)
    error: AgentErrorEvent | None = None


class ResponsePostprocessor(Protocol):
    def postprocess(
        self,
        *,
        agent_response: str,
        ctx: "TurnContext",
    ) -> PostprocessOutput: ...


@dataclass(frozen=True)
class TurnContext:
    """钩子可见的只读上下文。"""

    trace_id: str
    user_message: str
    agent_task: str
    agent_response: str
    final_response: str
    stop_reason: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    step: int | None = None
    pending_action_id: str | None = None
    prefix_digest: str = ""
    started_at: str = ""
    finished_at: str = ""
    history_injected: int = 0  # 本轮注入 prompt 的历史消息条数（会话内连续性证据）


@dataclass(frozen=True)
class TurnHooks:
    """产品层钩子；harness 不 import 任何产品模块，只按协议回调。"""

    on_turn_completed: Callable[[TurnContext], None] | None = None
    on_turn_pending: Callable[[TurnContext, LoopState], None] | None = None
    on_turn_failed: Callable[[TurnContext, Exception], None] | None = None


@dataclass(frozen=True)
class TurnRequest:
    message: str
    agent_task: str | None = None
    persona: PersonaProvider | None = None
    prefix: PrefixSnapshot | None = None
    # prefix 缺省时的回退：静态两段 + 工具 schema（与既有 chat.py 行为一致）。
    system_prompt: str = ""
    tool_use_prompt: str = ""
    tool_specs: Sequence[dict[str, Any]] = ()
    important_memory_context: str = ""
    conversation_summary: str = ""
    active_constraints: Sequence[str] = ()
    recent_messages: Sequence[dict[str, Any]] = ()
    max_prompt_characters: int | None = None  # WP4
    postprocess_event_type: str = POSTPROCESS_EVENT_DEFAULT
    cost_scope_kind: str = "agent_turn"
    cost_scope_labels: dict[str, str] = field(default_factory=dict)
    trace_config: dict[str, Any] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _current_turn_messages(
    turn_input: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """本轮输入里"新追加的那部分"：最后一条 user 消息及其之后的消息。

    `insert_history_before_current_turn` 把历史插在最后一条 user 消息之前，因此它
    就是本轮的新输入；取装配结果里的原始 dict（而不是重新拼一个）才能保证落盘字节
    与当初下发的完全一致。找不到 user 消息时返回空表。
    """
    messages = list(turn_input or ())
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and message.get("role") == ROLE_USER:
            return [dict(item) for item in messages[index:]]
    return []


def _current_user_message(
    turn_input: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """本轮输入里的当前轮 user 消息（见 `_current_turn_messages`）。"""
    found = _current_turn_messages(turn_input)
    return found[0] if found else None


def _write_turn_record(
    log: ConversationLog,
    messages: Sequence[dict[str, Any]],
    raws: Sequence[dict[str, Any] | None],
    *,
    status: str,
    stop_reason: str,
    trace_id: str,
) -> None:
    """把一轮的消息与轮标记追加进会话记录（**唯一**的写入实现）。

    完成轮与"被放弃的挂起轮"都要走这里：`append_messages` 必须在 `append_turn`
    之前——轮标记是把这轮**闭合**的最后一步，先写标记会在崩溃窗口里留下
    "有轮标记、没消息"的假闭合轮，直接破坏记录层不变量 I2（记录 = 流）。两处各
    写一份同构代码时，这条顺序只能靠各自记得。
    """
    turn = log.next_turn()
    log.append_messages(messages, turn=turn, raws=list(raws))
    log.append_turn(
        turn=turn,
        status=status,
        stop_reason=stop_reason,
        trace_id=trace_id,
    )


class HarnessSession:
    """一次会话内的 turn 门面：接线收敛 + 产品能力经端口/钩子注入。

    持有“最近一次 turn 的现场”（runner / 允许名单 / 前缀摘要 / LoopState），因此
    `resume_after_approval` / `resume_with_continuation` 只能恢复**本对象刚跑过**的
    那一轮；跨进程恢复必须走 `resume_from_state(state, request=...)`，它不依赖现场，
    只看快照。
    """

    def __init__(
        self,
        *,
        llm_client: Any,
        tool_registry: Any,
        prompt_assembler: PromptAssembler,
        permission_gate: Any | None = None,
        permission_policy: Any | None = None,
        agent_run_config: AgentRunConfig | None = None,
        loop_config: LoopConfig | None = None,
        trace_logger: AgentTraceLogger | None = None,
        cost_tracker: Any | None = None,
        progress_sink: ProgressSink | None = None,
        loop_state_store: LoopStateStore | None = None,
        response_postprocessor: ResponsePostprocessor | None = None,
        hooks: TurnHooks = TurnHooks(),
        user_message: str = "",
        verification_policy: Any | None = None,
        conversation_log: ConversationLog | None = None,
        # 装配模式（PromptBuildInput.mode 的取值）：当前唯一生产取值是默认的
        # "tool_call"；多模式机制下每个模式的会话固定一个值（见 agent_modes.py
        # 与 AGENTS.md），**不存在逐轮切换**——逐轮换前缀段序
        # 会击穿前缀缓存。
        prompt_mode: str = "tool_call",
        # 模式名（仅作 trace.config 的 "mode" 标记，用于按模式归因排查；
        # 不参与任何装配逻辑——装配输入一律来自 TurnRequest / prompt_mode）。
        mode_name: str = "",
        # 流式开关（P1）：透传给 HarnessRunner → LoopEngine。经构造参数链路
        # 注入而不进 LoopConfig，避免触碰 loop_config_from_dict 持久化契约。
        streaming_enabled: bool = False,
    ) -> None:
        self._llm_client = llm_client
        self._prompt_mode = str(prompt_mode or "tool_call")
        self._mode_name = str(mode_name or "")
        self._streaming_enabled = bool(streaming_enabled)
        self._tool_registry = tool_registry
        self._prompt_assembler = prompt_assembler
        self._permission_gate = permission_gate
        self._permission_policy = permission_policy
        self._agent_run_config = agent_run_config
        if loop_config is not None:
            self._loop_config = loop_config
        elif agent_run_config is not None:
            self._loop_config = loop_config_from_agent_run_config(agent_run_config)
        else:
            self._loop_config = LoopConfig()
        # 验证回路（WP5）：由产品侧注入策略，额度来自 LoopConfig。
        self._verification_policy = verification_policy
        # 会话记录：本会话的对话流（落盘、可重启复用、可直接进 prompt）。
        # 历史由记录层的翻译层派生（frontier/撤回，见 conversation.history_messages）。
        self._conversation_log = conversation_log
        self._trace_logger = trace_logger
        self._cost_tracker = cost_tracker
        self._progress_sink = progress_sink
        self._loop_state_store = loop_state_store
        self._response_postprocessor = response_postprocessor
        self._hooks = hooks
        self._user_message = user_message

        # 最近一次 turn 的现场：resume_* 需要同一 runner 与同一份记账信息。
        self._last_runner: HarnessRunner | None = None
        self._last_allowed_names: list[str] = []
        self._last_prefix_digest: str = ""
        self._last_turn_input: list[dict[str, Any]] = []
        self._pending_state: LoopState | None = None

    # ---------- 只读视图 ----------

    @property
    def loop_config(self) -> LoopConfig:
        return self._loop_config

    @property
    def pending_state(self) -> LoopState | None:
        """最近一次 turn 挂起产生的 LoopState（无挂起为 None）。"""
        return self._pending_state

    @property
    def conversation_log(self) -> ConversationLog | None:
        """本会话的记录层（未配置会话记录时为 None；只读视图）。

        存在理由：回滚这类**入口侧操作**（`rollback.py`）要拿记录层做校验与追加
        标记，而 `_conversation_log` 是私有属性。只读暴露不破坏“门面持有端口”
        的边界——写记录仍只应经 HarnessSession 的回合流程。
        """
        return self._conversation_log

    @property
    def pending_request(self) -> ToolCall | None:
        """当前 runner 上待审批的工具请求（无则 None）。"""
        if self._last_runner is None:
            return None
        return self._last_runner.pending_request

    @property
    def pending_step(self) -> int | None:
        """挂起时的步数（continuation 恢复从该步继续）。"""
        if self._last_runner is None:
            return None
        return self._last_runner.pending_step

    # ---------- 对外 API ----------

    def run_turn(
        self,
        request: TurnRequest,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> TurnContext:
        """执行一个完整 turn：历史 → 组装 → 循环 → 后置 → 记账 → 钩子。

        `cancel_check` 由入口按轮注入（GUI 的"停止生成"）：循环在步与步之间检查它，
        命中后以 `stop_reason="cancelled"` 结束。被取消的轮次**照常落盘消息**（模型
        已经看到过它们，不记就会出现"有改动却无记录"），但轮标记为 aborted、不写
        用户可见回答、不跑完成钩子。
        """
        # 上一轮若还挂起着（用户没确认也没拒绝，直接开了新轮），先把它的消息与
        # 闭合标记补进记录：那条流已经上网，不补就会让下一轮看不到"模型当时看到了
        # 什么"，而落盘的记录也不再等于流。
        self.close_abandoned_turn()
        history = self._history_messages()
        messages = insert_history_before_current_turn(
            self._prompt_assembler.assemble(self._build_parts(request)),
            history,
        )
        allowed_names = self._allowed_tool_names(request)
        prefix_digest = prefix_digest_for(messages)
        agent_task = request.agent_task or request.message

        trace, event_router = self._open_trace(
            request,
            agent_task=agent_task,
            initial_message_count=len(messages),
            allowed_names=allowed_names,
        )
        runner = self._build_runner(allowed_names, event_router)
        self._remember(runner, allowed_names, prefix_digest, turn_input=messages)
        result = self._run_in_scope(
            request,
            lambda: runner.run(
                messages,
                agent_task,
                trace_id=trace.trace_id,
                cancel_check=cancel_check,
            ),
        )
        return self._finalize(
            request=request,
            runner=runner,
            result=result,
            trace=trace,
            event_router=event_router,
            agent_task=agent_task,
            prefix_digest=prefix_digest,
            turn_input=messages,
            history_injected=len(history),
        )

    def resume_after_approval(self, *, request: TurnRequest) -> TurnContext:
        """进程内确认恢复：沿用同一 runner，补齐 trace/cost/postprocess/hooks。"""
        return self._resume_in_process(
            request,
            continuation=False,
        )

    def resume_with_continuation(self, *, request: TurnRequest) -> TurnContext:
        """进程内 continuation 恢复：沿用同一 runner 继续跑。"""
        return self._resume_in_process(
            request,
            continuation=True,
        )

    def resume_from_state(
        self,
        state: LoopState,
        *,
        request: TurnRequest,
    ) -> TurnContext:
        """重启级确认恢复：从 LoopState 重建 runner，不重问模型直接续跑。"""
        return self._resume_from_state(
            state,
            request=request,
            continuation=False,
        )

    def resume_continuation_from_state(
        self,
        state: LoopState,
        *,
        request: TurnRequest,
    ) -> TurnContext:
        """重启级 continuation 恢复：从 LoopState 重建 runner 并续跑。"""
        return self._resume_from_state(
            state,
            request=request,
            continuation=True,
        )

    # ---------- 内部：准备 ----------

    def _build_parts(self, request: TurnRequest) -> PromptParts:
        """把 TurnRequest 摊平成装配输入；prefix 快照优先于逐字段回退值。

        prefix（会话级 PrefixProfile 快照）与逐字段的 system_prompt / tool_use_prompt /
        tool_specs 语义相同，但快照更稳：会话开始后注册表与磁盘文件的变化不再影响
        已固化的前缀字节，前缀缓存因此不会被中途击穿。
        """
        prefix = request.prefix
        return PromptParts(
            user_message=request.agent_task or request.message,
            persona=request.persona,
            system_prompt=(
                prefix.system_prompt if prefix is not None else request.system_prompt
            ),
            tool_use_prompt=(
                prefix.tool_use_prompt
                if prefix is not None
                else request.tool_use_prompt
            ),
            important_memory_context=request.important_memory_context,
            conversation_summary=request.conversation_summary,
            active_constraints=tuple(request.active_constraints),
            # 历史由会话记录统一提供（见 _history_messages / run_turn 注入点）。
            # 配置了会话记录时不再透传入口的 recent_messages，避免同一份历史被
            # 两条通路各渲染一次；未配置时保持原有透传行为。
            recent_messages=(
                () if self._conversation_log is not None else tuple(request.recent_messages)
            ),
            tool_specs=self._tool_specs(request),
            mode=self._prompt_mode,
            max_prompt_characters=request.max_prompt_characters,
        )

    def _history_messages(self) -> list[dict[str, Any]]:
        """本会话翻译后的历史消息；未配置会话记录时为空（行为不变）。"""
        log = self._conversation_log
        if log is None:
            return []
        messages = self._guard(
            "conversation_history",
            log.history_messages,
        )
        return list(messages) if messages else []

    @staticmethod
    def _tool_specs(request: TurnRequest) -> list[dict[str, Any]]:
        """前缀快照优先；没有快照时用入口显式传入的工具 schema。"""
        if request.prefix is not None:
            return list(request.prefix.tool_specs)
        return list(request.tool_specs)

    @classmethod
    def _allowed_tool_names(cls, request: TurnRequest) -> list[str]:
        """全量 schema 进前缀，不逐轮选择工具（保持现状语义）。"""
        return [
            str(spec.get("name") or "")
            for spec in cls._tool_specs(request)
            if spec.get("name")
        ]

    def _open_trace(
        self,
        request: TurnRequest,
        *,
        agent_task: str,
        initial_message_count: int,
        allowed_names: Sequence[str],
    ) -> tuple[AgentTrace, HarnessEventRouter]:
        event_router = HarnessEventRouter(progress_sink=self._progress_sink)
        if self._trace_logger is None:
            # 无 logger 时仍返回可用 trace_id，保证 ctx 与 LoopState 有据可依。
            trace = AgentTrace(
                trace_id=uuid.uuid4().hex[:12],
                timestamp=_now(),
                user_message=agent_task,
                initial_message_count=initial_message_count,
                selected_tools=sorted(allowed_names),
                config=self._trace_config(request),
            )
            return trace, event_router
        trace = self._trace_logger.new_trace(
            user_message=agent_task,
            initial_message_count=initial_message_count,
            selected_tools=sorted(allowed_names),
            config=self._trace_config(request),
        )
        return trace, event_router

    def _trace_config(self, request: TurnRequest) -> dict[str, Any]:
        """trace.config：显式传入优先，否则落盘门面持有的运行配置。

        与改造前 `asdict(agent_run_config)` 等价：AgentRunConfig 即"被消费的
        运行配置集合"，新增字段会同步出现在 trace 里。会话带 `mode_name` 时
        额外合并一个 "mode" 键（多模式归因；显式传入的 trace_config 里已有
        "mode" 时以传入值为准）。
        """
        if request.trace_config:
            config = dict(request.trace_config)
        elif self._agent_run_config is None:
            config = {}
        else:
            config = asdict(self._agent_run_config)
        if self._mode_name and "mode" not in config:
            config["mode"] = self._mode_name
        return config

    def _build_runner(
        self,
        allowed_names: Sequence[str],
        event_router: HarnessEventRouter,
        *,
        config: LoopConfig | None = None,
    ) -> HarnessRunner:
        return HarnessRunner(
            llm_client=self._llm_client,
            tool_registry=self._tool_registry,
            permission_gate=self._permission_gate,
            permission_policy=self._permission_policy,
            allowed_tool_names=list(allowed_names),
            config=config or self._loop_config,
            event_sink=event_router,
            user_message=self._user_message,
            verification_policy=self._verification_policy,
            streaming_enabled=self._streaming_enabled,
        )

    def _remember(
        self,
        runner: HarnessRunner,
        allowed_names: Sequence[str],
        prefix_digest: str,
        *,
        turn_input: Sequence[dict[str, Any]] = (),
    ) -> None:
        self._last_runner = runner
        self._last_allowed_names = list(allowed_names)
        self._last_prefix_digest = prefix_digest
        # 本轮装配出的完整输入（含当前轮 user 消息）：恢复轮要把**同一个** user
        # 消息写进流，否则第 N 轮与第 N+1 轮的前缀就对不上了。
        self._last_turn_input = list(turn_input)

    def close_abandoned_turn(self, state: LoopState | None = None) -> None:
        """闭合一个被放弃的挂起轮（拒绝 / 用户直接开了新轮）。

        挂起轮不落盘，但它的消息**已经下发给模型**：放弃时把快照里的消息补进记录并落
        一条 aborted 轮标记，流才与"模型实际看到过什么"一致。无挂起现场时空操作。
        """
        state = state or self._pending_state
        self._pending_state = None
        log = self._conversation_log
        if log is None or state is None or state.context_snapshot is None:
            return
        snapshot = state.context_snapshot
        messages = [
            *_current_turn_messages(snapshot.stable_prefix),
            *snapshot.ephemeral_tail,
        ]
        if not messages:
            return
        raws: list[dict[str, Any] | None] = [None, *snapshot.ephemeral_raws]
        raws = (raws + [None] * len(messages))[: len(messages)]

        def write() -> None:
            _write_turn_record(
                log,
                messages,
                raws,
                status=TURN_STATUS_ABORTED,
                stop_reason="pending_abandoned",
                trace_id=state.trace_id or "",
            )

        self._guard("conversation_log", write)

    def _require_runner(self) -> HarnessRunner:
        if self._last_runner is None:
            raise ValueError(
                "本会话没有可恢复的运行；请先用 run_turn() 得到 pending 状态，"
                "或改用 resume_from_state(state, request=...)。"
            )
        return self._last_runner

    # ---------- 内部：执行与收尾 ----------

    def _run_in_scope(
        self,
        request: TurnRequest,
        action: Callable[[], AgentRunResult],
    ) -> AgentRunResult:
        """在 cost scope 内执行轮次；未配置 tracker 时直接执行。

        循环里的每次 LLM / 工具调用由各自底层记账，scope 负责把这些账归到本轮
        turn（kind / labels 来自 TurnRequest）。scope 必须包住整个 run，而不是只包
        一次调用：否则一轮内多步的成本会散落成互不关联的多条记录。
        """
        if self._cost_tracker is None:
            return action()
        with self._cost_tracker.scope(
            request.cost_scope_kind,
            labels=dict(request.cost_scope_labels),
        ):
            return action()

    def _resume_in_process(
        self,
        request: TurnRequest,
        *,
        continuation: bool,
    ) -> TurnContext:
        """进程内恢复：沿用上次 run 的 runner，只补一轮新的 trace 与收尾。

        恢复轮同样要写 trace、归集成本、走 postprocess 与钩子（改造前这条路径完全
        没有记账）；`prefix_digest` 复用上一次 run 的值——本轮并没有重新装配 prompt，
        上报一个新摘要只会伪造“前缀变了”的假象。
        """
        runner = self._require_runner()
        agent_task = request.agent_task or request.message
        trace, event_router = self._open_trace(
            request,
            agent_task=agent_task,
            initial_message_count=0,
            allowed_names=self._last_allowed_names,
        )
        if continuation:
            action = lambda: runner.resume_with_continuation(  # noqa: E731
                trace_id=trace.trace_id
            )
        else:
            action = lambda: runner.resume_after_approval(  # noqa: E731
                trace_id=trace.trace_id
            )
        result = self._run_in_scope(request, action)
        return self._finalize(
            request=request,
            runner=runner,
            result=result,
            trace=trace,
            event_router=event_router,
            agent_task=agent_task,
            prefix_digest=self._last_prefix_digest,
            turn_input=self._last_turn_input,
        )

    def _resume_from_state(
        self,
        state: LoopState,
        *,
        request: TurnRequest,
        continuation: bool,
    ) -> TurnContext:
        """重启级恢复：按快照里的配置与名单重建 runner，再让 runner 从快照续跑。

        与进程内恢复的区别：这里没有可复用的现场（`_last_runner` 可能压根没有），
        所以 `prefix_digest` 只能置空——本轮没装配过 prompt，报任何摘要都是虚假信息。
        名单与 LoopConfig 一律以快照为准（见 HarnessRunner.resume_from_state）。
        """
        allowed_names = list(state.allowed_tool_names or self._last_allowed_names)
        config = state.config or self._loop_config
        agent_task = request.agent_task or state.user_message or request.message
        trace, event_router = self._open_trace(
            request,
            agent_task=agent_task,
            initial_message_count=0,
            allowed_names=allowed_names,
        )
        runner = self._build_runner(allowed_names, event_router, config=config)
        # 本轮输入取自快照的稳定前缀（最后一条 user 消息即当前轮输入）——只有它
        # 与当初真正下发过的字节一致，重新拼一个 user 消息会让流对不上。
        self._remember(
            runner,
            allowed_names,
            "",
            turn_input=(
                list(state.context_snapshot.stable_prefix)
                if state.context_snapshot is not None
                else ()
            ),
        )
        # HarnessRunner.resume_*_from_state 自己从快照重建引擎与上下文。
        if continuation:
            action = lambda: runner.resume_continuation_from_state(state)  # noqa: E731
        else:
            action = lambda: runner.resume_from_state(state)  # noqa: E731
        result = self._run_in_scope(request, action)
        return self._finalize(
            request=request,
            runner=runner,
            result=result,
            trace=trace,
            event_router=event_router,
            agent_task=agent_task,
            prefix_digest="",
            turn_input=self._last_turn_input,
        )

    def _finalize(
        self,
        *,
        request: TurnRequest,
        runner: HarnessRunner,
        result: AgentRunResult,
        trace: AgentTrace,
        event_router: HarnessEventRouter,
        agent_task: str,
        prefix_digest: str,
        turn_input: Sequence[dict[str, Any]] = (),
        history_injected: int = 0,
    ) -> TurnContext:
        # 判挂起只看 stop_reason：harness 路径的 AgentRunResult.pending_action_id 恒为
        # None（挂起 id 由本方法稍后从 LoopState 导出），用它判断会永远判否。
        is_pending = result.stop_reason in PENDING_STOP_REASONS
        is_cancelled = result.stop_reason == STOP_CANCELLED
        # 终答**只存在于流里**：本轮 tail 中最后一条不带 tool_calls 的 assistant 消息
        # 就是回答；没有它就是"这一轮没产出终答"（取消 / 步数耗尽仍无终答 / 权限拒绝
        # 等），此时绝不拿 harness 自己的提示文本冒充回答——那既不诚实，也会被写进
        # 会话记录与产品记忆，污染后续所有轮次。
        answer = final_assistant_text(runner.tail_messages)
        ctx = TurnContext(
            trace_id=trace.trace_id,
            user_message=request.message,
            agent_task=agent_task,
            agent_response=answer,
            final_response=answer,
            stop_reason=result.stop_reason,
            tool_calls=tuple(result.tool_calls or ()),
            step=runner.pending_step if is_pending else None,
            prefix_digest=prefix_digest,
            started_at=trace.timestamp,
            finished_at=_now(),
            history_injected=int(history_injected),
        )

        # 8. 后置处理（挂起轮与取消轮不处理：前者等确认后再走完整路径，后者用户已
        #    要求停下；没有终答的轮次也没有可改写的输出）。
        postprocessor = self._response_postprocessor
        if not is_pending and not is_cancelled and answer and postprocessor is not None:
            output = self._guard(
                "postprocess",
                lambda: postprocessor.postprocess(
                    agent_response=answer,
                    ctx=ctx,
                ),
            )
            if output is not None:
                ctx = replace(ctx, final_response=output.final_response)
                # 事件与降级 error 可以同时存在（改造前 mediator 输出端在
                # fallback 情况下就是两者都写），所以这里不是二选一。
                if output.detail:
                    self._write_event(
                        request.postprocess_event_type,
                        output.detail,
                    )
                if output.error is not None:
                    self._write_error(output.error)

        # 9. trace 回填 + 落盘。trace 记录 Agent 的原始输出（postprocess 结果
        #    另见 postprocess_event_type 事件），与改造前行为一致。
        trace.final_response = answer
        trace.stop_reason = result.stop_reason
        trace.tool_calls = list(result.tool_calls or ())
        event_router.apply_to_trace(trace)
        if self._trace_logger is not None:
            self._trace_logger.write(trace)

        # 10. pending 分支：导出可落盘现场并回调产品钩子。
        if is_pending:
            state = self._guard(
                "pending_state",
                lambda: self._export_pending_state(
                    runner,
                    result=result,
                    agent_task=agent_task,
                ),
            )
            if state is None:
                return ctx
            self._pending_state = state
            if self._loop_state_store is not None:
                self._loop_state_store.save(state)
            ctx = replace(ctx, pending_action_id=state.id)
            self._call_hook("on_turn_pending", self._hooks.on_turn_pending, ctx, state)
        elif is_cancelled or not answer:
            # 未产出终答：不导出挂起现场，也不跑 on_turn_completed —— 该轮没有产出，
            # 不该触发记忆整理 / 人格更新这类长期状态写入。
            self._pending_state = None
        else:
            self._pending_state = None
            self._call_hook("on_turn_completed", self._hooks.on_turn_completed, ctx)

        # 11. 会话记录：把本轮新增的消息逐条落盘，再落一条轮标记（status 表达这一轮
        #     有没有产出终答）。取消轮与未产出轮**照常落盘**——那些消息已经上网、模型
        #     已经看到过，不记就会出现"有改动却无记录"，且下一轮的 prompt 不再包含
        #     上一轮真实下发过的字节。挂起轮是唯一例外：现场在 LoopState 里，等
        #     /confirm 续跑或拒绝时再闭合。
        self._record_turn(
            ctx,
            runner=runner,
            turn_input=turn_input,
            skip=is_pending,
        )
        return ctx

    def _record_turn(
        self,
        ctx: TurnContext,
        *,
        runner: HarnessRunner,
        turn_input: Sequence[dict[str, Any]],
        skip: bool,
    ) -> None:
        """把本轮的全部消息 + 轮标记追加进会话记录（落盘失败只写 trace）。

        记的就是**模型真实看到过的字节**：当前轮 user + 本轮 tail（助手正文 / 工具往返 /
        轮内控制消息）+ 被轮内压缩换出视图的消息（改用 retract 标记排除未来回放）。
        旁路原文（工具完整输出、reasoning、用户原话）随消息落盘，但永不回放。
        """
        log = self._conversation_log
        if log is None or skip:
            return
        user_message = _current_user_message(turn_input)
        # 落盘顺序：当前轮 user → 被轮内压缩换出的消息 → 本轮 tail。前两者之外
        # 全部是模型真实看到过的字节。
        messages = [*_current_turn_messages(turn_input), *runner.tail_messages]
        raws = [None, *runner.record_raws]
        if not messages:
            return
        if user_message is not None:
            display = ctx.user_message
            raws[0] = (
                {"display": display}
                if display and display != str(user_message.get("content") or "")
                else None
            )

        def write() -> None:
            _write_turn_record(
                log,
                messages,
                raws,
                status=(
                    TURN_STATUS_COMPLETED if ctx.final_response else TURN_STATUS_ABORTED
                ),
                stop_reason=ctx.stop_reason,
                trace_id=ctx.trace_id,
            )

        self._guard("conversation_log", write)

    @staticmethod
    def _export_pending_state(
        runner: HarnessRunner,
        *,
        result: AgentRunResult,
        agent_task: str,
    ) -> LoopState:
        if result.stop_reason == STOP_PENDING_MORE_STEPS:
            return runner.pending_continuation_state(
                user_message=agent_task,
                trace_id=result.trace_id,
            )
        return runner.pending_state(
            user_message=agent_task,
            trace_id=result.trace_id,
        )

    # ---------- 内部：错误隔离 ----------

    def _guard(self, phase: str, action: Callable[[], Any]) -> Any:
        """执行钩子/后置处理；异常一律降级为 trace error，不让 turn 崩溃。"""
        try:
            return action()
        except Exception as exc:  # noqa: BLE001 - 钩子失败不得影响 turn 结果
            self._write_error(
                AgentErrorEvent(
                    error_type=AgentErrorType.TURN_HOOK.value,
                    phase=phase,
                    message=str(exc),
                    retryable=False,
                    degraded=True,
                    fallback="keep_turn_result",
                    exception_type=type(exc).__name__,
                )
            )
            return None

    def _call_hook(
        self,
        phase: str,
        hook: Callable[..., None] | None,
        *args: Any,
    ) -> None:
        if hook is None:
            return
        self._guard(phase, lambda: hook(*args))

    def _write_error(self, error: AgentErrorEvent) -> None:
        if self._trace_logger is None:
            return
        self._trace_logger.write_error(error)

    def _write_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._trace_logger is None:
            return
        self._trace_logger.write_event(event_type, payload)
