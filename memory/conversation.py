"""进程内的短期会话记忆（`ConversationMemory`）。

职责：持有"当前会话"的三样状态，并在预算超限时把它们压缩：

- `conversation_summary`：较早历史的摘要（由整理用的 LLM 产出）；
- `active_constraints`：当前会话仍需遵守的约束（与摘要同批产出，之后被**单独**注入
  prompt 的 active_constraints 段，见 prompt/builder.py）；
- `recent_messages`：最近若干条完整消息，不压缩、原样进 prompt。

关键设计不变量：

1. **本对象是进程内状态**，进程退出即消失。落盘历史属于 harness 的记录层
   （`harness/conversation.py`），两者靠 `post_turn.restore_memory_from_log()` 在启动
   时对齐——不对齐时摘要覆盖的范围与最近消息窗口会指向历史的不同段，中间几轮会被
   静默丢掉。
2. `max_recent_messages` 数的是**消息条数**而不是轮数（一轮 = user + assistant 两条），
   调用方要自己按 `// 2` 换算轮数（见 post_turn.py 的 kept_turns）。
3. **压缩失败保持原状**：`compact()` 只在整理成功时同时替换摘要、约束与消息窗口；
   任何一步失败就整段保留，让下一轮自然重试（不需要额外的"上次失败了"状态）。
4. 摘要与约束**分开存放**：摘要会被渲染成散文段落，约束要逐条注入并与重要记忆去重，
   因此整理结果里的两类信息在这里就分开了。

相关文档：README.md 的「记忆」「会话记录」两节、docs/development-progress.md。
"""

from llm import BaseLLM, LLMError, Message
from memory.consolidation import ImportantMemoryCandidate, consolidate_memory
from persona import PersonaProfile
from prompt.builder import PromptBuildInput, PromptContextBuilder


class ConversationMemory:
    """当前 chat 会话的短期记忆：摘要 + 当前约束 + 最近消息。

    `max_recent_messages` 是"保留多少条原始消息"的窗口宽度：超出部分会在 `compact()`
    时交给整理 LLM 压进 `conversation_summary`。
    """

    def __init__(self, max_recent_messages: int = 8) -> None:
        # 默认 8 条 = 4 轮往返：一个"够模型理解上下文、又不让 prompt 膨胀"的经验值。
        # CLI / Web / GUI 三个入口都按这个默认构造，改默认值等于同时改三处行为。
        self.max_recent_messages = max_recent_messages
        self.conversation_summary = ""
        self.active_constraints: list[str] = []
        self.recent_messages: list[Message] = []

    def build_messages(
        self,
        persona_profile: PersonaProfile,
        system_prompt: str,
        user_message: str,
        important_memory_context: str = "",
    ) -> list[Message]:
        """把当前记忆状态交给 `PromptContextBuilder` 组装成完整 messages。

        每次调用都新建 builder：builder 无状态、只做段装配与预算裁剪，复用实例省不下
        任何东西，反而多一处共享状态。

        注意这里只覆盖"记忆 + 本轮输入"这一段。会话历史由 harness 的翻译层另行注入
        （`harness/context.py::insert_history_before_current_turn`）；配置了会话记录时
        入口会把 `recent_messages` 置空，避免同一份历史被两条通路各渲染一次。
        """
        return PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=persona_profile,
                system_prompt=system_prompt,
                user_message=user_message,
                important_memory_context=important_memory_context,
                conversation_summary=self.conversation_summary,
                active_constraints=self.active_constraints,
                recent_messages=self.recent_messages,
            )
        ).messages

    def remember(self, user_message: str, assistant_message: str) -> None:
        """把一轮往返追加进最近消息（**永远成对**追加）。

        成对追加是刻意的：`forget_last_exchange`、`compact` 的切片，以及调用方
        `kept_turns = max_recent_messages // 2` 的换算，都依赖"列表长度是偶数、相邻两条
        一条 user 一条 assistant"这一形态。
        """
        self.recent_messages.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        )

    def forget_last_exchange(self) -> None:
        """丢弃最近一轮 user/assistant 往返，用于"重新生成"。

        分别判断两条消息的角色再弹栈，而不是无脑丢掉尾部两条：重新生成可能发生在
        "助手回复尚未写入"的时间点（此时只应弹掉 user 一条），也可能发生在回复已写入
        之后（弹两条）。按角色判断让两种情况都不会弹错消息。
        """
        if self.recent_messages and self.recent_messages[-1].get("role") == "assistant":
            self.recent_messages.pop()
        if self.recent_messages and self.recent_messages[-1].get("role") == "user":
            self.recent_messages.pop()

    def should_compact(self) -> bool:
        """最近消息是否已超出保留窗口；调用方据此决定"要不要发起一次整理"。"""
        return len(self.recent_messages) > self.max_recent_messages

    def compact(
        self,
        llm_client: BaseLLM,
        consolidation_prompt: str,
    ) -> list[ImportantMemoryCandidate]:
        """达到窗口上限时整理较早消息；返回本轮抽取出的重要记忆候选。

        切片语义：把"超出保留窗口的前缀"送去整理，保留窗口内的尾部原样留在内存。这保证
        最近几轮**永远以原文**进 prompt，压缩不会吃掉最近的细节。

        失败语义（两处降级都是刻意的）：
        - 未达上限直接返回空列表，不发起 LLM 调用；
        - 整理抛 `LLMError` / `ValueError`（含 JSON 解析失败，`JSONDecodeError` 是
          `ValueError` 的子类）时整段保持原状并返回空列表。摘要更新是"全有或全无"的：
          只换摘要却保留旧窗口，会让摘要覆盖的范围与原文互相重叠或漏掉。

        边界：`max_recent_messages` 为 0 时 `[:-0]` / `[-0:]` 会退化为"待整理为空、
        保留全部"，于是该取值下压缩实际不生效（`should_compact` 仍恒为真）。生产默认是
        8，只有测试才会传 0，且传 0 的意图是"不保留最近消息"，不是"每次都压"。
        """
        if not self.should_compact():
            return []

        messages_to_consolidate = self.recent_messages[:-self.max_recent_messages]
        kept_messages = self.recent_messages[-self.max_recent_messages :]

        try:
            result = consolidate_memory(
                llm_client,
                consolidation_prompt,
                existing_summary=self.conversation_summary,
                messages_to_consolidate=messages_to_consolidate,
            )
            self.conversation_summary = result.conversation_summary
            self.active_constraints = result.active_constraints
            self.recent_messages = kept_messages
            return result.important_memory_candidates
        except (LLMError, ValueError):
            return []

    def messages_for_persona_update(self) -> list[Message]:
        """返回给人格更新用的最近消息窗口（口径同样是**消息条数**）。

        刻意与 `recent_messages` 共用同一窗口：人格更新看的应当是"模型最近实际看到的
        对话"，换别的切片会让人格漂移与实际上下文脱节。注意 `max_recent_messages` 为 0
        时 `[-0:]` 退化成整个列表（同 `compact` 的边界说明）。
        """
        return self.recent_messages[-self.max_recent_messages :]

    def _format_messages(self, messages: list[Message]) -> str:
        """把消息拍平成 `role: content` 行文本。

        目前仓库内**没有调用方**：它原本服务于"在本地内联拼接整理 prompt"，那份拼接已经
        迁到 `memory/consolidation.py::format_messages`。保留是为了不破坏历史 / 外部调用
        点；新代码请直接用 `consolidation.format_messages`。
        """
        lines = []
        for message in messages:
            lines.append(f"{message['role']}: {message['content']}")
        return "\n".join(lines)
