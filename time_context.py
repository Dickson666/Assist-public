"""把"当前本地时间"追加进用户消息（**只给模型看**，不动会话记录与稳定前缀）。

背景（2026-09 实测）：prompt 里此前没有任何时间来源——system / safety / 工具 schema /
历史全是静态或历史字节，模型因此不知道"今天几号、现在几点"。实测 voice 模式问
"现在几点了"，它只能回答"我拿不到本地时间，请看手机"；default 模式下它则去跑
`command`（当年叫 `command_read`，2026-11 已合并为单一命令工具，按命令内容分级）
+ `python_run` 三四步查表，白花几次调用。

做法：入口在把用户消息交给 `HarnessSession` 之前，把时间戳**追加**到
`TurnRequest.agent_task`（模型真正读到的那份），而 `TurnRequest.message`（用户原话：
会话记录、cost 标签、前端展示）保持逐字节不变。两条不变量：

1. **只进 tail，不进稳定前缀**：时间戳每轮都在变，若放进 system / safety / 工具
   schema 或历史区，每轮都会改变前缀字节、击穿 DeepSeek 前缀缓存——这与 2026-09
   技能选择下线的教训是同一条（见 `skills/__init__.py` 与 `内部复盘记录`）。
   追加在**当轮 user 消息末尾**天然满足"静态前缀在前、易变在后"。
2. **不进"用户可见"的历史**：`ConversationLog` 每轮记两个字段——`user`（用户原话：
   历史注入 `to_messages` 与会话记忆 `ctx.user_message` 都取它）与 `agent_task`
   （模型当轮实际看到的文本）。时间戳只落在后者，因此历史注入、`recent_messages`、
   压缩摘要与前端展示都保持无戳；记录里仍能审计"模型当轮到底读到了什么"。

追加格式（单行、带方括号标记，模型好认、人排查也好 grep）：

    现在几点了？
    [当前时间 2026-09-30 02:15:33 周三 · UTC+08:00（本机本地时间）]

接入点（2026-09，三入口同步，与 `AGENTS.md` 的"避免三入口字节漂移"
同一取向）：`chat.py` / `web/server.py` / `webapp/backend/app/service.py` 在构造
`TurnRequest` 时对 `agent_task` 调用 `attach_time_stamp`。语音入口（`/voice`）与
GUI 都走同一条 `handle_message` / `run_turn`，因此自动生效。

**挂起与恢复**：挂起现场（`LoopState.user_message`）存的是带回戳的 `agent_task`，
所以恢复轮沿用的是**挂起那一刻的戳**，不会变成"恢复时刻"——同一轮的口径保持一致；
入口不需要在恢复路径上重新打戳（CLI 的 `/confirm`、continuation、webapp 的 approve
都按 `LoopState.user_message` 原样重建请求）。

相关文档：`docs/development-progress.md`（现状基线）。
"""

from __future__ import annotations

from datetime import datetime, timedelta

# 标记串：既是"已加过时间戳"的幂等判据，也是排查时一眼能认出的锚点。
MARKER = "[当前时间 "

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _format_offset(offset: timedelta | None) -> str:
    """时区偏移 → `UTC+08:00` / `UTC-05:00` 形式（分钟级，兼容 +05:30 这类）。"""
    total = int((offset or timedelta(0)).total_seconds())
    sign = "-" if total < 0 else "+"
    total = abs(total)
    hours, minutes = divmod(total // 60, 60)
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def format_time_stamp(now: datetime | None = None) -> str:
    """`2026-09-30 02:15:33 周三 · UTC+08:00（本机本地时间）`。

    `now` 只服务测试注入：naive 时间按本机时区解释，aware 时间换算到本机时区
    （都是 `astimezone()` 的既有语义，不额外做时区推断）。
    """
    moment = (now if now is not None else datetime.now()).astimezone()
    return (
        f"{moment:%Y-%m-%d %H:%M:%S} {_WEEKDAYS[moment.weekday()]}"
        f" · {_format_offset(moment.utcoffset())}（本机本地时间）"
    )


def time_stamp_line(now: datetime | None = None) -> str:
    """带方括号的一整行（含 `MARKER`），供需要单独拼接的调用方使用。"""
    return f"{MARKER}{format_time_stamp(now)}]"


def attach_time_stamp(text: str, now: datetime | None = None) -> str:
    """把时间戳**追加**到文本末尾并返回新串。

    - 空文本（含 `None`、纯空白）原样返回：空轮次不该凭空多出一行时间；
    - 已带 `MARKER` 的文本原样返回：入口与子路径都调用时不会重复追加；
    - 选后缀而不是前缀：用户原话保持在开头，成本标签/记录的可读性都不受影响
      （本地关键词分类器 `classify_user_message` 也按整句匹配，追加后缀不会破坏它；
      但注意该分类器当前在生产路径**不可达**，见 `旧版实现` 的模块
      docstring），
      时间戳作为"本轮环境事实"跟在后面同样显眼。
    """
    message = str(text or "")
    if not message.strip() or MARKER in message:
        return message
    return f"{message}\n{time_stamp_line(now)}"
