"""harness 记录翻译层：把落盘的会话记录翻译成进 loop 的消息。

为什么独立成一层：记录层（`harness/conversation.py`）是**忠实、只增不改的审计流**
（含压缩 / 撤回标记），而进 loop 的消息必须是**被标记裁剪过的视图**。翻译是确定性
的纯函数：同输入必得同输出，不读磁盘、不看时间、不用随机数。

语义（可判定，逐条对应 `tests/test_harness_translation.py`）：

1. `frontier = max(up_to_seq)`（无标记为 0，按 **message seq** 计）；
2. `summary` = 取得 frontier 的那条 `compact` 的摘要（并列取文件中靠后者）；
3. `retracted` = 所有 `retract` 记录的 `seqs` 并集；
4. `kept` = 本分支内 `seq > frontier` 且未被撤回的**消息**；
5. 输出 = `[system(摘要)?]` + `kept` 的 wire dict **原样**（不重新渲染、不截断）。

**两条硬规则**：

- **不重写**：消息一律逐字节回放。曾经在这里"重新渲染"工具往返（重造
  `tool_call_id`、重新截断工具输出），代价是第 N 轮的 prompt 永远不可能是
  第 N+1 轮 prompt 的前缀——前缀缓存跨轮必然失效，且工具调用与观测的时序失真。
- **无窗口**：`kept` 全量进历史块，绝不按轮数 / 字符 / token 从最早处裁。滑动窗口
  会让历史区第一行逐轮变化，从那里起前缀缓存全失；控制上下文规模的手段是**压缩**
  （写 `compact` 标记推进前沿），不是裁剪注入视图。

分支：消息记录带 `branch` 标签，本层按标签选取。指针式分支（`branch` 记录给出
分叉点 `at_seq`、血缘由父分支前缀拼接而成）是同一处的扩展位——见
`docs/development-progress.md`。

边界：不 import 任何产品模块；不写文件；不认识 prompt 模板（只产出标准 role/content
消息，由 `harness/context.py:insert_history_before_current_turn` 插到当前轮输入之前）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cost.estimator import estimate_text_tokens
from harness.conversation import (
    DEFAULT_SUMMARY_PREFIX,
    ROOT_BRANCH,
    CompactionMarker,
    MessageRecord,
    Record,
    RetractMarker,
    canonical_message,
)
from harness.protocol import ROLE_SYSTEM

# 记录层"还没被摘要替代的原文"的估算 token 上限：达到它就该压一次（见 post_turn）。
# 估算口径与 PromptBudget 一致（cost.estimator：约 len/3），暂按 256k 上下文设定。
DEFAULT_MAX_TOKENS = 256 * 1024


@dataclass(frozen=True)
class TranslationResult:
    """一次翻译的结果（消息 + 便于观测/断言的计数）。"""

    messages: list[dict[str, Any]]
    frontier: int  # 生效的压缩前沿（message seq；0 = 无压缩）
    skipped_messages: int  # 因压缩被跳过的消息数
    retracted_messages: int  # 因撤回被排除的消息数（不含已被前沿跳过的）
    kept_messages: int  # 实际进入消息的消息数


def effective_frontier(records: Sequence[Record]) -> int:
    """有效压缩前沿 = max(up_to_seq)（无标记为 0）。"""
    return max(
        (
            record.up_to_seq
            for record in records
            if isinstance(record, CompactionMarker)
        ),
        default=0,
    )


def effective_summary(records: Sequence[Record]) -> str:
    """取得 frontier 的那条 `compact` 的摘要（并列取文件中靠后者）。

    "靠后" = **最后写入**的那条：同一前沿可能被写多次（后写的摘要覆盖更全），而记录
    顺序就是写入顺序；不比较时间戳，因为时间戳可能被人工编辑或跨时区污染。
    """
    frontier = effective_frontier(records)
    if frontier <= 0:
        return ""
    summary = ""
    for record in records:
        if isinstance(record, CompactionMarker) and record.up_to_seq == frontier:
            summary = record.summary
    return summary


def select_messages(
    records: Sequence[Record],
    *,
    branch: str = ROOT_BRANCH,
    include_summary: bool = True,
) -> TranslationResult:
    """记录 → 进 loop 的消息（应用压缩前沿与撤回集合；**不重写、不做窗口裁剪**）。

    `include_summary=False` 用于只要"纯对话序列"的场合（例如产品记忆回灌、预览）：
    摘要不是用户可见的对话内容，而是压缩产物。返回值里的计数只服务观测与断言。
    """
    frontier = effective_frontier(records)
    retracted = _effective_retracted(records)
    kept = [
        record
        for record in records
        if isinstance(record, MessageRecord)
        and record.branch == branch
        and record.seq > frontier
        and record.seq not in retracted
    ]
    messages: list[dict[str, Any]] = []
    if include_summary:
        summary = effective_summary(records)
        if summary:
            messages.append(
                {"role": ROLE_SYSTEM, "content": DEFAULT_SUMMARY_PREFIX + summary}
            )
    messages.extend(canonical_message(record.message) for record in kept)
    in_branch = [
        record
        for record in records
        if isinstance(record, MessageRecord) and record.branch == branch
    ]
    return TranslationResult(
        messages=messages,
        frontier=frontier,
        skipped_messages=sum(1 for record in in_branch if record.seq <= frontier),
        retracted_messages=sum(
            1
            for record in in_branch
            if record.seq > frontier and record.seq in retracted
        ),
        kept_messages=len(kept),
    )


def kept_tokens(records: Sequence[Record], *, branch: str = ROOT_BRANCH) -> int:
    """`kept`（前沿之后、未被撤回的消息）的估算 token 数——**压缩判据**。

    这就是"记录里还没被摘要替代、因而会全量进 prompt 的原文"的体量：达到
    `DEFAULT_MAX_TOKENS` 就该压一次。摘要不计入（它不是被压缩的对象）。
    """
    total = 0
    for message in select_messages(
        records, branch=branch, include_summary=False
    ).messages:
        total += estimate_text_tokens(str(message.get("content") or ""))
        for call in message.get("tool_calls") or ():
            if isinstance(call, dict):
                total += estimate_text_tokens(
                    str((call.get("function") or {}).get("arguments") or "")
                )
    return total


def _effective_retracted(records: Sequence[Record]) -> set[int]:
    """所有撤回标记点名的消息序号并集。"""
    return {
        seq
        for record in records
        if isinstance(record, RetractMarker)
        for seq in record.seqs
    }
