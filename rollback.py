"""对话记录回滚（v1）：把会话消息流撤回到第 N 轮，**不动任何文件**。

动机：agent 犯下的低级错误会累积在对话记录里，既占上下文又污染下文。与其让
模型带着一段错误轨迹继续跑，不如把它从**未来的注入**里除掉——就像代码的
`git revert`，但撤的是"模型看到过的历史"。

为什么不需要新机制（这也是它便宜的原因）：
- 记录层本来就是一条 append-only 消息流，回滚 = 追加一条 `retract` 标记点名
  第 N+1..末轮的消息与轮标记（`ConversationLog.append_retract`，与 regenerate
  的 `retract_last_turn` 同一原语）；
- 每个 turn 都由 `HarnessSession.run_turn` 从记录层**翻译后的历史全新重建**
  context 与 runner，因此标记在**下一轮自动生效**，没有任何内存态要修；
- 产品记忆用 `post_turn.restore_memory_from_log` 从同一份记录重建即可重同步。

边界（v1 刻意不做，写进 CLI 输出与文档）：
- **不动文件**：工具已经落盘的内容不受影响（v2 的 `--files`）；
- **不减少已落盘的字节**：retract 是流外标记，原文一行不改（I2）——减少的是
  **未来注入 prompt 的历史**，不是存储；
- **撤回不可"反撤回"**：再加一条 retract 也不能让被撤的消息回来（要恢复请从
  原始字节里人工重建，或用 `fork(at_seq)` 在新会话里切到那个点）。

为什么必须拒绝"有未确认挂起时回滚"：挂起轮的消息**尚未落盘**，而
`run_turn` 下一轮开头会先 `close_abandoned_turn()` 把它补写进流——若目标区间
含有那个轮，刚撤掉的消息会被原样补回。因此调用方必须先确认/拒绝完所有待确认
项（`LoopStateStore.pending()` 为空）再回滚。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from harness.conversation import (
    ConversationLog,
    MessageRecord,
    RetractMarker,
    TurnRecord,
)


@dataclass(frozen=True)
class RollbackPlan:
    """一次回滚的计划与结果（追加标记后失效区间即生效）。"""

    keep_turns: int
    total_turns: int
    # 被撤回的轮号与 seq（消息 + 轮标记，口径同 retract_last_turn）。
    retract_turns: tuple[int, ...]
    retract_seqs: tuple[int, ...]
    retracted_messages: int
    # 实际写下的标记（无事可做时为 None：不写空标记）。
    marker: RetractMarker | None = None


def plan_rollback(log: ConversationLog, keep_turns: int) -> RollbackPlan:
    """算出“保留前 keep_turns 轮”要撤什么；**不写盘**（供确认前预览）。

    校验（全部抛 ValueError，消息可直接展示给用户）：
    - `keep_turns` 必须是非负整数（0 = 撤掉全部轮，下一轮没有历史可注入）；
    - 不能超过记录层轮数（撤回不存在的轮没有意义）。

    已在既有 retract 标记里点名过的 seq 不会重复点名——连撤两次是增量的
    （第二次只撤“还没撤过”的轮），目标就是当前尾部时计划为空（`marker=None`）。
    """
    turns = int(keep_turns)
    total = log.turn_count()
    if turns < 0:
        raise ValueError(f"保留轮数不能为负（收到 {keep_turns}）。")
    if turns > total:
        raise ValueError(
            f"保留轮数 {turns} 超过当前轮数 {total}（会话只有 {total} 轮）。"
        )
    records = log.records()
    # 已被既有 retract 标记点名过的 seq 不再重复点名：二次回滚因此是增量的
    # （只撤"还没撤过"的轮），标记保持最小，报告也如实。
    already: set[int] = set()
    for record in records:
        if isinstance(record, RetractMarker):
            already.update(record.seqs)
    retract_turns = tuple(
        sorted(
            {
                record.turn
                for record in records
                if isinstance(record, TurnRecord)
                and record.turn > turns
                and record.seq not in already
            }
        )
    )
    seqs: list[int] = []
    for record in records:
        if record.seq in already:
            continue
        if isinstance(record, MessageRecord) and record.turn > turns:
            seqs.append(record.seq)
        elif isinstance(record, TurnRecord) and record.turn > turns:
            seqs.append(record.seq)
    messages = len(
        [
            record
            for record in records
            if isinstance(record, MessageRecord)
            and record.turn > turns
            and record.seq not in already
        ]
    )
    return RollbackPlan(
        keep_turns=turns,
        total_turns=total,
        retract_turns=retract_turns,
        retract_seqs=tuple(seqs),
        retracted_messages=messages,
    )


def rollback_conversation(log: ConversationLog, keep_turns: int) -> RollbackPlan:
    """执行回滚：校验 → 追加 retract 标记（只有真有事可做时才写）。

    返回携带 `marker` 的计划；`marker is None` 表示无事可做（目标就是当前尾部），
    此时不写盘——重复回滚是幂等的。
    """
    plan = plan_rollback(log, keep_turns)
    if not plan.retract_seqs:
        return plan
    marker = log.append_retract(seqs=plan.retract_seqs, reason="rollback")
    return RollbackPlan(
        keep_turns=plan.keep_turns,
        total_turns=plan.total_turns,
        retract_turns=plan.retract_turns,
        retract_seqs=plan.retract_seqs,
        retracted_messages=plan.retracted_messages,
        marker=marker,
    )


def describe_plan(plan: RollbackPlan) -> str:
    """给人看的一行摘要（CLI / 将来 GUI 共用）。"""
    if plan.marker is None:
        return (
            f"无需回滚：当前流正好停在第 {plan.keep_turns} 轮"
            f"（共 {plan.total_turns} 轮），没有可撤回的轮。"
        )
    if plan.retract_turns:
        if len(plan.retract_turns) == 1:
            span = f"第 {plan.retract_turns[0]} 轮"
        else:
            span = f"第 {plan.retract_turns[0]}~{plan.retract_turns[-1]} 轮"
    else:
        span = "无轮"
    return (
        f"已回滚：撤回 {span}（{plan.retracted_messages} 条消息 + "
        f"{len(plan.retract_turns)} 个轮标记），保留前 {plan.keep_turns} 轮"
        f"（记录层总轮数不变，仍为 {plan.total_turns}）。"
    )


def rollback_keep_turns_from_args(total_turns: int, argument: str) -> tuple[int, bool]:
    """解析 `/rollback` 的参数 → (keep_turns, requested_explicit)。

    - 裸命令：保留 `total_turns - 1` 轮（撤最后一轮）——最常见的用法；
    - `--to-turn N`：保留前 N 轮（精确形态）。
    非法参数抛 ValueError（消息可直接展示）。
    """
    text = str(argument or "").strip()
    if not text:
        if total_turns < 1:
            raise ValueError("当前会话没有可回滚的轮。")
        return total_turns - 1, False
    parts = text.split()
    if len(parts) == 1 and parts[0] == "--to-turn":
        raise ValueError("用法：/rollback --to-turn <N>（N = 保留前 N 轮）。")
    if len(parts) == 2 and parts[0] == "--to-turn":
        try:
            keep = int(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"保留轮数必须是整数（收到 {parts[1]!r}）。"
            ) from exc
        return keep, True
    raise ValueError(
        "用法：/rollback 或 /rollback --to-turn <N>（N = 保留前 N 轮）。"
    )


def pending_states_block_rollback(store) -> Sequence:
    """仍在等待确认的挂起现场（非空 = 必须先 /confirm 或 /reject 再回滚）。

    入参是 `LoopStateStore`（这里不 import 它，避免模块间耦合：调用方传递）。
    """
    try:
        return list(store.pending())
    except Exception:  # noqa: BLE001 - 读不出 pending 不影响回滚本身
        return []
