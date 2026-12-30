"""记忆层的公开出口（package facade）。

职责：把"入口真正会用到的三个类型"收敛成一处再导出，让 `chat.py` /
`web/server.py` / `webapp` 只 import `memory`，而不依赖子模块的文件布局——
将来拆分或重命名子模块时只需要改这里。

成员分工（详见 README.md 的「记忆」一节）：
- `ConversationMemory`（conversation.py）：**进程内**的短期记忆，持有对话摘要、
  当前约束与最近若干条消息；
- `ImportantMemoryStore`（important.py）：SQLite 落盘的**跨会话**重要记忆；
- `ImportantMemoryUpdater`（important_updater.py）：把记忆整理产出的候选按保守
  策略写库（多数候选会先落到"待用户确认"而不是直接写）；
- `NoteStore`（notes.py）：备忘 / 清单的独立 SQLite 存储（`note_add` / `note_list`
  的唯一落盘出口，工具面不暴露路径）。

不导出的部分是有意为之：`memory.consolidation` 的 `consolidate_memory` /
`ImportantMemoryCandidate` 属于 `ConversationMemory.compact()` 的内部细节，
调用方应当只消费 `compact()` 的返回值，不需要认识候选的构造方式。
"""

from memory.conversation import ConversationMemory
from memory.important_updater import ImportantMemoryUpdater
from memory.important import ImportantMemory, ImportantMemoryStore
from memory.notes import Note, NoteStore


__all__ = [
    "ConversationMemory",
    "ImportantMemory",
    "ImportantMemoryStore",
    "ImportantMemoryUpdater",
    "Note",
    "NoteStore",
]
