"""Prompt 装配的最小单位：`PromptSection`。

职责：承载"一段要进 messages 的内容"及其元信息，并提供度量与转换。

为什么需要这一层（而不是直接拼 dict）：

1. **预算裁剪需要身份**：`prompt/builder.py` 的超预算裁剪按"段名"决定丢谁（先丢历史，再丢
   摘要 / 重要记忆 / 技能）；没有段名就只能靠位置猜。
2. **可观测性**：`name` / `source` / 字符数 / 估算 token 会进 `PromptBuildResult`，
   `tools/preview_prompt.py` 据此打印每段的来源与体积——排查"prompt 为什么这么长"全靠它。
3. **度量口径收在一处**：字符数用 `len(content)`、token 用 `cost.estimator` 的粗估；口径
   统一后，预算判断与展示才不会互相打架。

注意 `to_message()` **只导出 role 与 content**：段名与来源是本地诊断信息，不进模型上下文。

相关文档：README.md（Prompt 一节）。
"""

from __future__ import annotations

from dataclasses import dataclass

from cost.estimator import estimate_text_tokens
from llm import Message


@dataclass(frozen=True)
class PromptSection:
    """一段 prompt 内容：名字 + role + 内容 + 来源。

    字段语义：
    - `name`：段的身份。`prompt/builder.py` 的裁剪逻辑按字面引用它，另外还有
      `recent_message_{i}` 这类**前缀命名**约定——改名必须同步改 builder；
    - `role`：进 messages 时的 role（system / user / assistant）；
    - `content`：正文，原样进 messages，builder 不做二次包装；
    - `source`：来源标记（如 `prompt/system.prompt`、`memory/important.py`），仅供诊断。
    """

    name: str
    role: str
    content: str
    source: str = ""

    @property
    def characters(self) -> int:
        """正文字符数（Python 字符，**不是字节**）。

        中文一个字算 1，所以这是"预算口径"而不是"传输体积"；它必须与
        `PromptBudget.max_characters` 用同一口径，否则预算判断会偏。
        """
        return len(self.content)

    @property
    def estimated_tokens(self) -> int:
        """单段 token 粗估（走 `cost.estimator`，不调用真实 tokenizer）。"""
        return estimate_text_tokens(self.content)

    def to_message(self) -> Message:
        """转成一条 message：**只保留 role 与 content**。

        段名与来源刻意不导出：它们是本地诊断字段，混进 messages 既会被模型看到，也会污染
        前缀字节（进而影响缓存命中）。
        """
        return {"role": self.role, "content": self.content}
