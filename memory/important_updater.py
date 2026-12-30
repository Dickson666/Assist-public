"""重要记忆候选的落库策略：保守写入（conservative policy）。

职责：把 `memory/consolidation.py` 从模型输出解析出的 `ImportantMemoryCandidate`
列表逐条判定归宿，并把该写的真正写进 SQLite。每条候选只有三种结局：

- **auto_write**：满足全部严格条件，直接落库；
- **confirm**：看起来可信但不足以自动写，进入"待用户确认"（怎么问由调用方决定）；
- **skip**：明确不该记，连同原因一起丢弃。

关键设计不变量：

1. **默认不写**：`_decide` 的条件是"全部通过才 auto_write"，任何一条不满足都升级为
   `confirm` 而不是放行——误记一条错误事实的代价，远高于多问用户一句。
2. **secret 一律 skip**：不是"要确认"，而是根本不进入候选流程。敏感内容连"要不要
   记"都不该由模型提议（`memory/important.py` 也不会把它注入 prompt）。
3. **只有 `user_explicit` 能自动写**：模型推断出的（`inferred`）一律走 confirm。
4. **只做新增**：不实现更新 / 覆盖 / 合并已有记忆，`action` 不是 `add` 的候选直接 skip。

相关文档：README.md 的「记忆」一节、docs/development-progress.md（记忆压缩把
`active_constraints` 拆出并与重要记忆去重）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from memory.consolidation import ImportantMemoryCandidate
from memory.important import MEMORY_TYPES, SENSITIVITY_LEVELS, ImportantMemoryStore


# 允许"自动写库"的类型白名单——`memory.important.MEMORY_TYPES` 的真子集。
# 排除 user_fact 与 assistant_note：前者容易把模型的推测当既成事实记下，后者是助手
# 自述、价值低且噪音大；这两类都留给用户确认（它们仍可被写入，只是必须走 confirm）。
AUTO_WRITE_TYPES = {
    "preference",
    "hard_boundary",
    "project_context",
}

# 允许进入流程的来源取值：user_explicit = 用户明确说过，inferred = 模型从上下文推断。
# 注意这里只是"允许被考虑"，能否自动写还额外要求 source == "user_explicit"。
VALID_SOURCES = {
    "user_explicit",
    "inferred",
}


@dataclass(frozen=True)
class ImportantMemoryUpdateReport:
    """一次批量落库的结果报告（供入口打印进度 / 写 trace）。

    三个字段互斥地描述每条候选的归宿：
    - `saved_ids`：已写库的记忆 id；
    - `skipped`：被丢弃的**原因文本**（不是 id——没落库就没有 id）；
    - `pending_confirmation`：保留候选**原对象**而非 id，因为调用方还要拿它去问用户。

    注意本报告不持久化：待确认项若进程退出就丢了（当前没有待确认队列的落盘）。
    """

    saved_ids: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    pending_confirmation: list[ImportantMemoryCandidate] = field(default_factory=list)


class ImportantMemoryUpdater:
    """把记忆候选按保守策略写入 `ImportantMemoryStore`。

    无状态壳：构造只持有 store，全部判定逻辑在纯函数式的 `_decide` 里，
    因此判定规则可以被穷举测试，也不需要担心跨批次的状态泄漏。
    """

    def __init__(self, store: ImportantMemoryStore) -> None:
        self.store = store

    def apply_candidates(
        self,
        candidates: list[ImportantMemoryCandidate],
    ) -> ImportantMemoryUpdateReport:
        """逐条判定并落库，返回"已保存 / 已跳过 / 待确认"三类结果。

        隔离性：单条候选的失败不影响其余候选——`store.add` 抛出的 `ValueError`（类型或
        敏感度非法）被就地转成一条 skip 原因，而不是中断整批。批量落库时"一条坏数据
        搞垮全部"是最糟的失败形态，这里刻意避免。
        """
        saved_ids: list[str] = []
        skipped: list[str] = []
        pending_confirmation: list[ImportantMemoryCandidate] = []

        for candidate in candidates:
            decision = self._decide(candidate)
            if decision == "auto_write":
                # 去重放在写之前：同一次整理里重复出现的同内容候选只报一次"已存在"，
                # 也避免跨轮重复落库。
                if self._already_saved(candidate):
                    skipped.append(f"重要记忆已存在：{candidate.content}")
                    continue
                try:
                    memory = self.store.add(
                        memory_type=candidate.type,
                        content=candidate.content,
                        source=candidate.source,
                        sensitivity=candidate.sensitivity,
                        confidence=candidate.confidence,
                    )
                    saved_ids.append(memory.id)
                except ValueError as exc:
                    skipped.append(str(exc))
            elif decision == "confirm":
                pending_confirmation.append(candidate)
            else:
                skipped.append(candidate.reason or candidate.content)

        return ImportantMemoryUpdateReport(
            saved_ids=saved_ids,
            skipped=skipped,
            pending_confirmation=pending_confirmation,
        )

    def _decide(self, candidate: ImportantMemoryCandidate) -> str:
        """判定单条候选的归宿：`"auto_write"` / `"confirm"` / `"skip"`。

        检查顺序是从严到宽的短路链，前四条是**硬性拒绝**（连问用户都不必问）：
        1. `action` 必须是 `add`——本模块不支持修改 / 删除已有记忆；
        2. type / sensitivity / source 必须在白名单内（模型可能编出任意取值）；
        3. `secret` 直接拒绝。

        其余条件只把归宿降级为 `confirm`：它们的语义是"我倾向相信，但需要用户点头"，
        而不是"明显有问题"。排在最后的 `confidence >= 0.85` 是唯一的数值门槛，取值
        偏保守——宁可让模型多报几次候选，也不要写进一条它自己都不确定的记忆。
        """
        if candidate.action != "add":
            return "skip"
        if candidate.type not in MEMORY_TYPES:
            return "skip"
        if candidate.sensitivity not in SENSITIVITY_LEVELS:
            return "skip"
        if candidate.source not in VALID_SOURCES:
            return "skip"
        if candidate.sensitivity == "secret":
            return "skip"
        # 以下全部是"降级为待确认"而非拒绝：候选本身没错，只是证据不足以自动落库。
        if candidate.requires_confirmation:
            return "confirm"
        if candidate.sensitivity != "low":
            return "confirm"
        # 来源必须是用户明说：模型推断出的内容永远先问再记。
        if candidate.source != "user_explicit":
            return "confirm"
        # 类型必须在自动写白名单内，且置信度够高，四者齐备才允许直接落库。
        if candidate.type not in AUTO_WRITE_TYPES:
            return "confirm"
        if candidate.confidence < 0.85:
            return "confirm"
        return "auto_write"

    def _already_saved(self, candidate: ImportantMemoryCandidate) -> bool:
        """判断同类型下是否已存在内容完全相同的记忆（写库前的去重）。

        刻意只做"同类型 + 去空白后完全相等"的**精确**比较：
        - 不做模糊 / 语义去重——一旦误判，会把用户真正想追加的相近事实静默吃掉，
          宁可有少量重复；
        - 只查同类型——不同类型下的同一段文本语义未必相同（如 preference 与
          project_context 可能恰好同字面）。
        """
        existing_memories = self.store.list(memory_type=candidate.type)
        normalized_content = candidate.content.strip()
        return any(
            memory.content.strip() == normalized_content
            for memory in existing_memories
        )
