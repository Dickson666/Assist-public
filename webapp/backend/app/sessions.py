"""GUI 会话清单：会话元数据 + 展示用消息流，落成单个 JSON 文件。

职责边界（容易与其它两层混淆，务必分清）：
- 本模块只服务 **GUI 的会话列表/标题/消息回显**，是「界面状态」而不是
  Agent 的上下文来源：真正进 prompt 的历史由 `harness.conversation.ConversationLog`
  （按会话 id 一份 jsonl）提供，两者各写各的、互不翻译；
- `Conversation.messages` 存的是**最终问答对**（用户原文 + 最终回复），
  中间的工具调用明细在 trace 里，不在这里；
- 时间戳统一用 UTC ISO 字符串，`list()` 直接按它做字符串倒序 —— ISO 8601
  的字典序等于时间序，因此不需要解析成 datetime 再排序。

存储格式：`{"version": 1, "conversations": [...]}`，全量读入内存、写时全量
重写（会话数量天然极少）。`state_path` 为 None 时退化成纯内存存储，供测试用。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Conversation:
    """一个 GUI 会话的元数据与消息流（可变 dataclass，就地更新后落盘）。"""

    id: str
    created_at: str
    updated_at: str
    message_count: int = 0
    title: str = "新会话"
    messages: list[dict] = field(default_factory=list)


class ConversationStore:
    """会话集合的读写门面；构造即载盘，之后读走内存、写做全量重写。"""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path else None
        self._conversations: dict[str, Conversation] = {}
        self._load()

    def get_or_create(self, conversation_id: str) -> Conversation:
        """取会话，没有就建一个空会话。

        用「取或建」而不是先查后建，是因为几乎所有调用方（收发消息、读消息、
        重命名、导出）都需要一个**一定存在**的会话，缺了就报错只会让路由层
        多一层分支。副作用是：任何未知 id 的读取都会把该 id 持久化成空会话。
        """
        conversation = self._conversations.get(conversation_id)
        if conversation is not None:
            return conversation

        now = _now()
        conversation = Conversation(
            id=conversation_id,
            created_at=now,
            updated_at=now,
        )
        self._conversations[conversation_id] = conversation
        # 立即落盘：否则进程重启后「前端已持有 id、后端不认识」会造成会话丢失。
        self._save()
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        """只读查询，**不**创建（导出/删除等要区分「不存在」的路径用它）。"""
        return self._conversations.get(conversation_id)

    def list(self) -> list[Conversation]:
        """按 updated_at 倒序（最近活跃在前），供左侧会话列表渲染。"""
        return sorted(
            self._conversations.values(),
            key=lambda item: item.updated_at,
            reverse=True,
        )

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        """追加一条展示消息，并在首条用户消息到达时自动起标题。"""
        conversation = self.get_or_create(conversation_id)
        conversation.updated_at = _now()
        conversation.message_count += 1
        conversation.messages.append(
            {
                "role": role,
                "content": content,
                "created_at": _now(),
            }
        )
        # 自动标题只在标题仍是初始值、且本条是用户消息时生效：
        # 一旦用户手动重命名过，就不再被下一条消息覆盖。
        if role == "user" and conversation.title == "新会话":
            conversation.title = content[:24]
        self._save()

    def messages(self, conversation_id: str) -> list[dict]:
        """消息流的**浅拷贝**：调用方是 FastAPI 响应序列化，不能拿到可改的内部列表。"""
        conv = self._conversations.get(conversation_id)
        if conv is None:
            return []
        return list(conv.messages)

    def remove_last_exchange(
        self,
        conversation_id: str,
        user_content: str | None = None,
    ) -> None:
        """撤掉最后一组「用户 + 助手」，供「重新生成」使用。

        必须校验 `messages[-2]` 的内容与本次用户输入**完全一致**才撤：重新生成
        请求和原始请求之间可能夹着别的轮次（用户改了输入重发），不加这条校验
        就会删错一轮。校验不过就静默不动——撤不掉只是多一条重复问答，
        删错则会破坏用户看到的对话。
        """
        conversation = self._conversations.get(conversation_id)
        if conversation is None or not user_content:
            return

        messages = conversation.messages
        is_matching_exchange = (
            len(messages) >= 2
            and messages[-1].get("role") == "assistant"
            and messages[-2].get("role") == "user"
            and messages[-2].get("content") == user_content
        )
        if not is_matching_exchange:
            return

        messages.pop()
        messages.pop()
        # 计数兜底不为负：若历史文件被外部改成 count < 2，这里也不会写出负数。
        conversation.message_count = max(0, conversation.message_count - 2)
        conversation.updated_at = _now()
        self._save()

    def rename(self, conversation_id: str, title: str) -> Conversation:
        """重命名（空标题抛 ValueError 交路由层转 400，标题上限 40 字符）。"""
        title = title.strip()
        if not title:
            raise ValueError("会话标题不能为空。")
        conversation = self.get_or_create(conversation_id)
        conversation.title = title[:40]
        conversation.updated_at = _now()
        self._save()
        return conversation

    def delete(self, conversation_id: str) -> bool:
        """删除会话，返回是否真的删掉了（路由层据此回 404 或 200）。"""
        conversation = self._conversations.pop(conversation_id, None)
        if conversation is None:
            return False
        self._save()
        return True

    def _load(self) -> None:
        """载盘；逐条宽容解析。

        刻意不抛异常：`data/gui_conversations.json` 是运行期产物，损坏/半写
        （进程被强杀）时宁可从零开始，也不能让整个后端起不来。所有字段都做了
        类型兜底，坏的条目跳过即可。
        """
        if self.state_path is None or not self.state_path.exists():
            return

        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        raw_conversations = (
            payload.get("conversations", [])
            if isinstance(payload, dict)
            else []
        )
        for raw in raw_conversations:
            # 无 id 的条目无法被寻址，只能丢；其余字段一律给默认值重建。
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            self._conversations[str(raw["id"])] = Conversation(
                id=str(raw["id"]),
                created_at=str(raw.get("created_at") or _now()),
                updated_at=str(raw.get("updated_at") or _now()),
                message_count=int(raw.get("message_count") or 0),
                title=str(raw.get("title") or "新会话"),
                messages=[
                    dict(item)
                    for item in raw.get("messages") or []
                    if isinstance(item, dict)
                ],
            )

    def _save(self) -> None:
        """全量重写；`state_path` 为 None 时是纯内存模式（测试用）。"""
        if self.state_path is None:
            return

        # 目录可能还不存在（首次运行、data/ 被清空），写入前先建。
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # 带 version 是为了以后能区分格式；当前 `_load` 不读它，只认列表结构。
        payload = {
            "version": 1,
            "conversations": [
                {
                    "id": conversation.id,
                    "created_at": conversation.created_at,
                    "updated_at": conversation.updated_at,
                    "message_count": conversation.message_count,
                    "title": conversation.title,
                    "messages": conversation.messages,
                }
                for conversation in self._conversations.values()
            ],
        }
        self.state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _now() -> str:
    """UTC ISO 8601 时间戳（带时区偏移）。

    必须是 UTC 且格式固定：`list()` 依赖它的字典序排序，混入本地时间戳会让
    排序在时区切换后错乱。
    """
    return datetime.now(timezone.utc).isoformat()
