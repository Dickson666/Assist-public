"""产品层 turn 收尾策略：由 harness 的 TurnHooks 回调触发。

为什么独立成文件：同时依赖 memory / persona / mediator 三个包，
放进任何一个包内都会形成包间反向依赖。

内容与改造前 `chat.py` 的收尾段逐行等价（保存对话 → 记忆整理 → 重要记忆候选
→ 人格更新；人格更新后经 2026-09 决策移至会话结束，见下），只是把
`message` / `final_response` 换成
`ctx.user_message` / `ctx.final_response`，并继续用 `emit_progress` 与
`trace_agent_error` 输出进度与降级错误。CLI 专属的 /confirm、/reject 提示由
入口通过 `on_pending_notice` 注入。

边界：harness 不认识本模块；本模块只依赖 harness 的协议类型（TurnContext /
TurnHooks / LoopState），不反向调用 harness 内部。

收尾顺序（固定，且每一步都"失败即降级、绝不抛出"）：
    保存本轮对话（memory.remember）
    → 记忆整理 / 压缩（按预算，未达预算则整段跳过）
    → 压缩成功时给记录层追加一条 `compact` 标记
    → 重要记忆候选写库（可能含待确认项）
【2026-09 更新】人格（交流偏好）更新已移出每轮收尾，改为**整个会话结束时**
执行一次（见 `update_persona_at_session_end`）：人格段已进入装配结果的静态头
（prompt/builder.py，工具 schema 之前），每轮更新会让静态头字节随演化人格
变化、破坏前缀缓存；会话级更新让人格段在会话内严格稳定。
`HarnessSession._guard` 会给钩子整体兜底：这里任意一步抛异常都只写成一条
turn_hook 的 trace error，不会让用户的这一轮失败。

两个"异步/降级"语义要分清（本模块**没有**真正的后台线程）：
- 这些收尾都在 turn 结束**之后、同一进程内同步**执行；因此它们会占用
  utility LLM 的时间和 token，用户会感到"回复打印完之后还卡一下"；
- 任何一步失败都只是"保持原状态 + 写 trace error"，下一轮会自然地重试
  （例如压缩失败则最近消息原样保留，下轮再判一次预算）。人格更新失败保留
  旧的补充人格文本；重要记忆写入失败不回溯、不影响本轮回复。

压缩的"未压缩语义"：压缩阈值看的是记录层里**还没被摘要替代**的原文 token 数
（`ConversationLog.kept_tokens()` 对 `DEFAULT_MAX_TOKENS`），而不是"每轮压一次"。
没有会话记录时退回 `memory.should_compact()` 的消息条数门槛。
"""

from __future__ import annotations

from typing import Callable

from agent import AgentErrorType, AgentTraceLogger, ProgressSink, emit_progress
from agent.trace import trace_agent_error
from harness.conversation import ConversationLog
from harness.pending import LoopState
from harness.session import TurnContext, TurnHooks
from harness.translation import (
    DEFAULT_MAX_TOKENS,
    effective_summary,
    select_messages,
)
from memory import ConversationMemory, ImportantMemoryStore
from memory.important_updater import ImportantMemoryUpdater
from persona import PersonaProfile


def restore_memory_from_log(
    memory: ConversationMemory,
    conversation_log: ConversationLog | None,
) -> None:
    """进程启动时用记录层回灌产品记忆（重启后 memory 与落盘记录保持一致）。

    为什么必须回灌：`ConversationMemory` 是进程内的，而压缩前沿与摘要落盘。不回灌
    时重启后 `conversation_summary` 为空、`recent_messages` 为空，等它自己攒够再压缩
    时，摘要只覆盖启动后新增的轮次，却会把前沿一路推到最新轮 —— 中间几轮被跳过而
    摘要并不包含它们（静默丢失）。回灌后：摘要取记录层当前生效的那条，最近消息取
    前沿之后最近 `max_recent_messages` 条，两边永远同步。
    """
    if conversation_log is None:
        # 没有配置会话记录（例如测试或未注入）时不回灌：产品记忆保持自身状态，
        # 行为与改造前一致。
        return
    records = conversation_log.records()
    # 摘要取记录层当前生效的那条（最大压缩前沿对应的摘要），而不是 memory 里
    # 残留的旧摘要——两边必须指向同一条历史，否则会重复注入或漏掉若干轮。
    memory.conversation_summary = effective_summary(records)
    keep = int(memory.max_recent_messages)
    # include_summary=False：摘要单独回灌，不进 recent_messages（避免同一份历史两处各一份）。
    messages = select_messages(records, include_summary=False).messages
    memory.recent_messages = messages[-keep:] if keep > 0 else []


def _needs_compaction(
    conversation_log: ConversationLog | None,
    memory: ConversationMemory,
    compaction_max_tokens: int = 0,
) -> bool:
    """压缩判据：有会话记录时看记录层未压缩原文的估算 token 是否达到预算。

    没有会话记录时退回 `memory.should_compact()`（消息条数）：那时 `recent_messages`
    会直接进 prompt，必须继续按条数压，否则会无限增长。

    预算来源：显式传入的 `compaction_max_tokens`（配置 `agent.compaction_max_tokens`）
    优先；0/缺省退回 `DEFAULT_MAX_TOKENS`（256k）。阈值与模型上下文窗口脱钩的问题
    见 `docs/`（2026-10 实测 deepseek-v4-flash 上下文 1M，256k 阈值偏保守）。

    注意判据落在"**尚未被摘要替代**的原文"上（`kept_tokens()`，2026-10 起含工具
    往返的估算），所以压缩成功后计数立刻回落、下一轮不会再压；而失败时计数不变，
    下一轮自然重试——不需要额外的"上次失败了"状态。
    """
    if conversation_log is None:
        return memory.should_compact()
    budget = int(compaction_max_tokens or 0)
    if budget <= 0:
        budget = DEFAULT_MAX_TOKENS
    return conversation_log.kept_tokens() > budget


def build_turn_hooks(
    *,
    memory: ConversationMemory,
    important_memory_store: ImportantMemoryStore,
    utility_llm_client,
    memory_consolidation_prompt: str,
    trace_logger: AgentTraceLogger,
    progress_sink: ProgressSink,
    memory_maintenance_enabled: bool = True,
    on_pending_notice: Callable[[TurnContext, LoopState], None] | None = None,
    conversation_log: ConversationLog | None = None,
    compaction_max_tokens: int = 0,
) -> TurnHooks:
    """返回 on_turn_completed / on_turn_pending 钩子。

    测试模式的隔离门控只在 `memory_maintenance_enabled` 上（调用方由
    `config.memory.maintenance_enabled` 算出来）：本函数不再收 test_mode 形参——
    它此前从不参与任何判断，留着只会让调用方以为这里还有第二道门。

    conversation_log 用于把"产品侧压缩成功"落成记录层的 `compact` 标记（见
    on_turn_completed）：传 None 时不做任何标记，行为与改造前一致。

    `compaction_max_tokens` 是压缩触发预算（配置 `agent.compaction_max_tokens`）；
    0/缺省 = `DEFAULT_MAX_TOKENS`。2026-10 起压缩判定与 `memory_maintenance_enabled`
    解耦（见 on_turn_completed 注释），因此该参数在 test_mode 下同样生效。

    两个钩子的分工：`on_turn_completed` 只对**完成轮**触发（挂起轮不触发，
    因此不会把"等待确认"的过程提示写进记忆）；`on_turn_pending` 只做提示，
    不动任何长期状态。
    """

    def on_turn_completed(ctx: TurnContext) -> None:
        # 先无条件记住这一轮：即使后面的整理全部失败，对话本身也不会丢。
        emit_progress(progress_sink, "memory", "正在保存本轮对话。")
        memory.remember(ctx.user_message, ctx.final_response)

        # 压缩（上下文预算管理）与记忆维护（重要记忆候选）**解耦**（2026-10）：
        # - **有记录层**（生产三入口都传 conversation_log）：压缩该不该发生看的是
        #   记录层未压缩原文的预算（kept_tokens 对 compaction_max_tokens /
        #   DEFAULT_MAX_TOKENS），**不受 memory_maintenance_enabled 影响**——工具
        #   往返进历史后，历史只会更快逼近预算，压缩若被 test_mode 的维护开关一起
        #   关掉，上下文将无界增长、迟早撞模型窗口；
        # - **没有记录层**（测试/未接线路径）：退回消息条数门槛，且随维护开关一起
        #   关（test_mode 隔离语义不变——那里不存在"跨轮历史增长"问题）。
        if conversation_log is not None:
            needs_compaction = _needs_compaction(
                conversation_log, memory, compaction_max_tokens
            )
        else:
            needs_compaction = memory_maintenance_enabled and memory.should_compact()
        if needs_compaction:
            emit_progress(progress_sink, "memory", "正在整理较早对话摘要。")
        # compact() 只在 recent_messages 超出保留窗口时才真正发起整理（见
        # memory.conversation.ConversationMemory.compact）。"压缩生效"必须以
        # **发起过整理且窗口回落**为准：仅 needs_compaction 不够——记录层预算到了
        # 而窗口未超限时，compact() 什么都没做，不能据此推进压缩前沿（否则会用
        # 旧摘要覆盖仍以原文存在的轮次）。
        should_compact_before = memory.should_compact()
        memory_candidates = (
            memory.compact(utility_llm_client, memory_consolidation_prompt)
            if needs_compaction
            else []
        )
        # compact() 成功会把 recent_messages 裁到保留条数（should_compact 转
        # False）；失败时原样保留 → 不写标记、下轮重试。
        compacted = (
            needs_compaction and should_compact_before and not memory.should_compact()
        )
        if needs_compaction and not compacted:
            trace_agent_error(
                trace_logger,
                error_type=AgentErrorType.MEMORY_COMPACT,
                phase="memory_compact",
                message="记忆整理失败，保留原始最近消息。",
                user_message=ctx.user_message,
                retryable=True,
                degraded=True,
                fallback="keep_recent_messages",
            )
        if compacted and conversation_log is not None:
            # 摘要覆盖的范围必须与标记声明的前沿一致：compact() 保留最近
            # `max_recent_messages` 条**消息**原文、其余压进摘要，因此前沿就是
            # "倒数第 keep+1 条消息"的序号。机制在 harness：只追加一条 compact
            # 标记（按 message seq），历史文件不改写、原文不消失。
            keep = max(0, int(memory.max_recent_messages))
            messages = conversation_log.messages()
            if len(messages) > keep:
                conversation_log.append_compaction(
                    up_to_seq=messages[-(keep + 1)].seq,
                    summary=memory.conversation_summary,
                    reason="auto",
                )
        # 重要记忆候选的**写入**仍在维护门控内（测试模式隔离语义）：压缩照常
        # 触发（见上方注释），但候选落库在 test_mode 下不执行。
        if memory_maintenance_enabled and memory_candidates:
            # 候选由 compact() 产出（整理时顺带抽取的重要记忆）；这里才真正
            # 落库，并且可能有一部分进入"待用户确认"状态而不是直接写入。
            emit_progress(progress_sink, "memory", "正在写入重要记忆候选。")
            report = ImportantMemoryUpdater(
                important_memory_store
            ).apply_candidates(memory_candidates)
            if report.saved_ids:
                emit_progress(
                    progress_sink,
                    "memory",
                    f"已保存 {len(report.saved_ids)} 条重要记忆。",
                )
            if report.pending_confirmation:
                emit_progress(
                    progress_sink,
                    "memory",
                    f"{len(report.pending_confirmation)} 条重要记忆等待确认。",
                )

    def on_turn_pending(ctx: TurnContext, state: LoopState) -> None:
        """挂起轮回调：只把提示转交给入口注入的 on_pending_notice。

        这里刻意不做任何记忆/人格写入，也不改 LoopState——挂起轮的"真实回复"
        还不存在，等 /confirm 续跑完成时才会走 on_turn_completed。
        """
        if on_pending_notice is not None:
            on_pending_notice(ctx, state)

    return TurnHooks(
        on_turn_completed=on_turn_completed,
        on_turn_pending=on_turn_pending,
    )


def update_persona_at_session_end(
    *,
    memory: ConversationMemory,
    persona_profile: PersonaProfile,
    utility_llm_client,
    persona_update_prompt: str,
    trace_logger: AgentTraceLogger,
    progress_sink: ProgressSink | None = None,
) -> bool:
    """会话结束时执行一次人格（交流偏好）更新（2026-09 从每轮收尾移来）。

    移动理由：人格段已进入装配结果的静态头（prompt/builder.py，工具 schema 之前），
    每轮更新会让静态头字节随演化人格变化、破坏前缀缓存；会话级更新让人格段在
    会话内严格稳定。是否执行由调用方按 `memory.persona_update_enabled` 门控
    （测试模式的隔离开关），本函数不做二次判断。

    交流记忆按模式线隔离而人格全局共享：调用方（如 CLI 退出路径）对每个有
    交流记录的模式线各调用一次；多次调用的演化文本按顺序复合（前一次的产出
    会作为后一次的"当前补充人格"进入整篇重写 prompt）。

    失败语义与原每轮版一致：更新失败保留原补充人格文本、写降级 trace error，
    返回 False；成功返回 True。会话结束时通常没有下一次机会，失败即保持旧
    人格（无害降级）。
    """
    if progress_sink is not None:
        emit_progress(progress_sink, "persona", "正在更新交流偏好。")
    persona_updated = persona_profile.update(
        utility_llm_client,
        persona_update_prompt,
        memory.messages_for_persona_update(),
    )
    if not persona_updated:
        trace_agent_error(
            trace_logger,
            error_type=AgentErrorType.PERSONA_UPDATE,
            phase="persona_update",
            message="人格更新失败，保留原补充人格文本。",
            user_message="",
            retryable=True,
            degraded=True,
            fallback="keep_existing_persona",
        )
    if progress_sink is not None:
        emit_progress(progress_sink, "persona", "交流偏好更新完成。")
    return persona_updated
