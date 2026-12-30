"""本地 token 估算（无网络、无 tokenizer 依赖的粗略计数）。

职责：在拿不到供应方 usage 时给出"量级参考"——主要用于成本事件里的
`estimated_*` 字段，以及任何需要"这段文本大概多少 token"的本地判断。

关键设计不变量：
- **估算值不可用于报账**：真金白银的金额只按供应方 usage 计算（cost/calculator.py）；
  这里的数字与真实 tokenizer 的偏差可能达到数十个百分点，字段名里的 estimated
  就是提醒。
- **只用标准库且不加载分词表**：估算会被频繁调用（每次调用都要算输入与输出），
  引入真 tokenizer 会让每次请求多出可观的本地开销；CLI 只用标准库也是硬约束。
- 经验系数 `len(text) / 3`：对中英混排的粗略折中（英文约 4 字符/token，
  中文接近 1 字符/token，本项目 prompt 以中文为主）。
- 非空文本至少记 1 token：`max(1, ...)` 保证短文本不会被算成 0
  （"0 token 的请求"在统计上毫无意义）。
"""

from __future__ import annotations

from llm import Message


def estimate_text_tokens(text: str) -> int:
    """按字符数估算 token 数；空文本为 0，非空文本至少 1。"""
    if not text:
        return 0
    return max(1, round(len(text) / 3))


def estimate_messages_tokens(messages: list[Message]) -> int:
    """估算一组消息的总 token 数（role + content 逐条累加）。

    已知局限（按需理解，不要当成 bug）：只统计 role 与 content 两个字段，
    **不计入** tool_calls 参数、工具 schema、图片部件；多模态消息的 content 是
    部件列表时，`len()` 得到的是"部件个数"而非文本长度，因此图文请求的估算值
    明显偏低。需要精确值时以供应方 usage 为准。
    """
    total = 0
    for message in messages:
        total += estimate_text_tokens(message.get("role", ""))
        total += estimate_text_tokens(message.get("content", ""))
    return total
