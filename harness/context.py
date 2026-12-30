"""harness 上下文层：受控消息序列 HarnessContext（重构阶段 2）。

- 消息序列分两区域：``stable_prefix``（系统提示、安全边界、工具 schema、记忆摘要等
  低频内容，字节不可变）与 ``ephemeral_tail``（当前轮次新增的消息）；
- 合法操作只有三种：``append``、``replace_tail_after``（只在锚点之后整段滚动，不回改
  锚点之前字节）、``snapshot / restore``（pending 恢复用纯数据快照，不含开放引用）；
- 每条消息可带一份**旁路原文**（``raw``：被预算截掉的完整内容 / reasoning），只落盘
  审计、永不回放。

跨轮上下文规模由**记录层**的 `compact` 标记控制（`harness/conversation.py` +
`harness/translation.py`）；轮内不再有第二套压缩机制。
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from harness.protocol import (
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL,
    ROLE_USER,
    canonical_message,
)

MessageDict = dict[str, Any]

# wire 格式的消息 dict（OpenAI 兼容的 role / content / tool_call_id…）。协议对象
# （UserMessage 等）经 to_message() 落到同一形状，两种表示在上下文层混用。
# `canonical_message` 定义在 `harness/protocol.py`（唯一一份实现，conversation.py
# 也用它），此处 import 进来供既有引用 `harness.context.canonical_message` 继续可用。


def user_message(content: str) -> MessageDict:
    # 直接产出 wire 格式 dict（而非协议对象）：这些工厂用于把消息塞进
    # HarnessContext / 请求列表，多一层 to_message() 只会多一次拷贝。
    return {"role": ROLE_USER, "content": str(content)}


def prefix_payload_bytes(messages: Sequence[MessageDict]) -> bytes:
    """稳定前缀的规范字节：顺序固定、键排序、紧凑分隔。"""
    return json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def prefix_digest_for(messages: Sequence[Any]) -> str:
    """对一份消息序列直接取稳定前缀摘要，**不复制消息**。

    ``HarnessContext(stable_prefix=messages).prefix_digest()`` 会为每条消息做一次
    深拷贝；只想记录本轮前缀摘要时（例如会话门面）用本函数，避免为取摘要复制
    整份 prompt。两者对同一份输入产出相同摘要（dict 无需规整、字节相同）。
    """
    payload = [
        message if isinstance(message, dict) else canonical_message(message)
        for message in messages
    ]
    return hashlib.sha256(prefix_payload_bytes(payload)).hexdigest()


def system_message(content: str) -> MessageDict:
    # 循环内的控制信号统一走 system 角色（JSON 协议修复提示、验证失败提示、tail
    # 压缩纪要）：既不占据 user/assistant 的对话位置，也不会被当成用户输入回放。
    return {"role": ROLE_SYSTEM, "content": str(content)}


def assistant_message(content: str = "") -> MessageDict:
    # 纯文本助手消息。带 tool_calls 的助手消息不能用它构造——那种消息必须携带与
    # 观测一一对应的 tool_calls 数组，由 LoopEngine 按 wire 格式手工拼装。
    return {"role": ROLE_ASSISTANT, "content": str(content)}


def tool_observation_message(
    tool_call_id: str,
    content: str = "",
    *,
    status: str = "success",
    error: str = "",
) -> MessageDict:
    """工具观测消息（tool 角色），与 harness.protocol.ToolObservation 对齐。

    `content` 为空时回落到 `error`：服务端要求每条 role=tool 消息回应一个
    tool_call，空内容既可能被拒，也让模型看不出失败原因。
    """
    return {
        "role": ROLE_TOOL,
        "tool_call_id": str(tool_call_id),
        "content": str(content or error),
        "status": str(status),
    }


def final_assistant_text(messages: Sequence[Any]) -> str:
    """流尾的**终答**文本：最后一条不带 tool_calls 的 assistant 消息的 content。

    终答只存在于消息流里，"这一轮有没有产出回答"完全由流判定：末尾是终答 assistant
    就返回它的正文；末尾是"请求工具的 assistant + 它的观测"（取消 / 步数耗尽仍无终答
    / 权限拒绝等）返回空串。
    """
    for message in reversed(list(messages or ())):
        if not isinstance(message, dict) or message.get("role") != ROLE_ASSISTANT:
            continue
        if message.get("tool_calls"):
            return ""
        return str(message.get("content") or "")
    return ""


def insert_history_before_current_turn(
    messages: Sequence[Any],
    history: Sequence[Any],
) -> list[MessageDict]:
    """把会话历史插到"最后一条 user 消息"之前（即当前轮输入之前）。

    位置理由（会话内连续性与前缀缓存同时满足）：
    - 静态头（system / safety / tool schema）与半静态段（约束 / 技能）保持在最前，
      逐轮字节不变；
    - 历史紧邻当前输入。对话记录是 append-only 的，于是第 N 轮的提示词字节是第
      N+1 轮提示词的前缀，前缀缓存能一路命中；若把历史放在半静态段之前，任何
      一次历史增长都会让约束 / 技能段落失去命中。

    ``history`` 为空时逐字节返回原消息（保持改动前行为）。找不到 user 消息时把
    历史追加到末尾（异常形态下不猜测插入点）。
    """
    base = [canonical_message(message) for message in messages]
    if not history:
        return base
    inserted = [canonical_message(message) for message in history]

    position = None
    for index in range(len(base) - 1, -1, -1):
        if base[index].get("role") == ROLE_USER:
            position = index
            break
    if position is None:
        return [*base, *inserted]
    return [*base[:position], *inserted, *base[position:]]


# 截断提示：既告诉模型"这是被截断的观测"，**也给出可行的后续动作**（2026-10）。
# 为什么必须带动作：`unittest` / 命令的输出把**失败明细放在最后**，而截断只保留头部，
# 于是模型拿到的是"进度点 + 开头"，看不到为什么失败，只能盲改重跑。真跑实测：
# player 任务 40 次 file_edit / 21 次 python_run 未收敛、70 步预算耗尽，同一批 19 条
# 观测里 3 条恰好 4000 字符被切，其中 2 条**一条失败明细都没有**。
# 提示只指向真实存在的能力（`file_read` 的 start_line、command_write 过滤）。
# **必须保持简短**：预算塞不下提示时会退化为纯头部截断（模型就不知道被截断了），
# 见 `truncate_observation` 的 keep<=0 分支——写长了等于在小预算下把提示弄丢。
OBSERVATION_TRUNCATION_NOTICE = (
    "\n...[工具输出已截断：原文 {total} 字符，上面只是开头。"
    "文件用 file_read 的 start_line 续读；"
    "命令输出改为过滤 FAIL/Error 或落盘后分页读。]"
)


def truncate_observation(content: str, max_chars: int) -> tuple[str, bool]:
    """把工具观测内容按预算截断；返回 (内容, 是否截断)。max_chars<=0 表示不限制。

    这是进入上下文的最后一道预算闸门：工具自身可以（也应该）按自己的参数先做
    一次面向模型的截断；本函数保证单条观测不会无限膨胀 prompt/缓存前缀之后的
    tail。截断只作用于观测文本，不改写工具返回的 data。

    返回内容长度保证 <= max_chars：截断提示本身占预算；预算小到放不下提示时
    退化为纯头部截断（宁可丢掉提示也不突破预算）。
    """
    text = str(content or "")
    limit = int(max_chars or 0)
    if limit <= 0 or len(text) <= limit:
        return text, False
    notice = OBSERVATION_TRUNCATION_NOTICE.format(total=len(text))
    keep = limit - len(notice)
    if keep <= 0:
        return text[:limit], True
    return text[:keep] + notice, True


def _copied_messages(items) -> tuple[MessageDict, ...]:
    return tuple(copy.deepcopy(item) for item in items if isinstance(item, dict))


def _copied_raws(items) -> tuple[dict[str, Any] | None, ...]:
    """旁路原文序列：非 dict 位置一律补 None（保持与消息逐位对应）。"""
    return tuple(
        copy.deepcopy(item) if isinstance(item, dict) else None for item in items
    )


@dataclass(frozen=True)
class HarnessContextSnapshot:
    """HarnessContext 的纯数据快照：可 JSON 化、无开放引用。

    `ephemeral_raws` 与 `ephemeral_tail` 逐位对应；旧快照没有该键时取空表，由
    `HarnessContext.restore` 补齐长度。
    """

    stable_prefix: tuple[MessageDict, ...] = ()
    ephemeral_tail: tuple[MessageDict, ...] = ()
    # frozen dataclass 不能写可变默认值 {}（会被所有实例共享），故用 None +
    # __post_init__ 规整；类型标注因此需要一个 type: ignore。
    anchors: dict[str, int] = None  # type: ignore[assignment]
    ephemeral_raws: tuple[dict[str, Any] | None, ...] = ()

    def __post_init__(self) -> None:
        # frozen dataclass 下做防御性拷贝，避免调用方保留引用后再改动。
        object.__setattr__(self, "stable_prefix", _copied_messages(self.stable_prefix))
        object.__setattr__(self, "ephemeral_tail", _copied_messages(self.ephemeral_tail))
        object.__setattr__(self, "anchors", dict(self.anchors or {}))
        object.__setattr__(self, "ephemeral_raws", _copied_raws(self.ephemeral_raws))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_prefix": list(self.stable_prefix),
            "ephemeral_tail": list(self.ephemeral_tail),
            "anchors": dict(self.anchors),
            "ephemeral_raws": list(self.ephemeral_raws),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HarnessContextSnapshot":
        data = dict(payload or {})
        return cls(
            stable_prefix=_copied_messages(data.get("stable_prefix") or ()),
            ephemeral_tail=_copied_messages(data.get("ephemeral_tail") or ()),
            ephemeral_raws=_copied_raws(data.get("ephemeral_raws") or ()),
            anchors={
                str(name): int(position)
                for name, position in dict(data.get("anchors") or {}).items()
            },
        )


class HarnessContext:
    """受控消息序列：stable_prefix 字节不可变 + ephemeral_tail 合法操作。

    锚点（anchor）指完整消息序列中的绝对下标，必须落在 stable_prefix 之后；
    ``replace_tail_after`` 只允许整段替换锚点之后的消息，永不回改锚点之前的
    字节（含整个 stable_prefix）。
    """

    def __init__(
        self,
        stable_prefix: Sequence[Any] = (),
        *,
        anchors: Mapping[str, int] | None = None,
    ) -> None:
        self._stable: list[MessageDict] = [
            canonical_message(message) for message in stable_prefix
        ]
        self._tail: list[MessageDict] = []
        # 旁路原文：与 `_tail` 逐位对应（None = 该消息没有旁路信息）。存的是
        # "下发时被预算截掉的完整内容 / reasoning"这类**永不回放**的审计信息，
        # 落盘时随消息一起写进记录层的 `raw` 字段。
        self._tail_raws: list[dict[str, Any] | None] = []
        # 锚点：完整序列（stable + tail）中的绝对下标。
        self._anchors: dict[str, int] = {}
        for name, position in (anchors or {}).items():
            self.register_anchor(str(name), at=int(position))

    # ---------- 只读视图 ----------

    def __len__(self) -> int:
        return len(self._stable) + len(self._tail)

    @property
    def tail_start(self) -> int:
        """stable_prefix 与 ephemeral_tail 的分界下标。"""
        return len(self._stable)

    @property
    def stable_prefix(self) -> list[MessageDict]:
        """稳定区消息（深拷贝，只读视图）。"""
        return copy.deepcopy(list(self._stable))

    @property
    def ephemeral_tail(self) -> list[MessageDict]:
        """易变区消息（深拷贝，只读视图）。"""
        return copy.deepcopy(list(self._tail))

    @property
    def tail_raws(self) -> list[dict[str, Any] | None]:
        """与 `ephemeral_tail` 逐位对应的旁路原文（深拷贝，只读视图）。"""
        return list(_copied_raws(self._tail_raws))

    def messages(self) -> list[MessageDict]:
        """完整请求消息（深拷贝，不暴露内部引用）。"""
        return copy.deepcopy([*self._stable, *self._tail])

    def prefix_bytes(self) -> bytes:
        """stable_prefix 的规范字节表示（顺序固定、键排序、紧凑分隔）。"""
        return prefix_payload_bytes(self._stable)

    def prefix_digest(self) -> str:
        """stable_prefix 的 sha256 摘要，供缓存命中诊断与测试断言。

        只需要摘要、不需要受控上下文时改用模块级 `prefix_digest_for`：它免掉
        每条消息一次深拷贝的开销。
        """
        return hashlib.sha256(self.prefix_bytes()).hexdigest()

    # ---------- 锚点 ----------

    def register_anchor(self, name: str, at: int | None = None) -> int:
        position = len(self) if at is None else int(at)
        if not self.tail_start <= position <= len(self):
            raise ValueError(
                f"锚点必须位于 stable_prefix 之后（tail_start={self.tail_start}，"
                f"序列长={len(self)}），收到 {position}。"
            )
        self._anchors[str(name)] = position
        return position

    def resolve_anchor(self, anchor: int | str) -> int:
        if isinstance(anchor, str):
            try:
                position = self._anchors[anchor]
            except KeyError as exc:
                raise KeyError(
                    f"锚点不存在（可能已被 replace_tail_after 移除）：{anchor!r}"
                ) from exc
        else:
            position = int(anchor)
        if not self.tail_start <= position <= len(self):
            raise ValueError(
                f"锚点必须位于 stable_prefix 之后（tail_start={self.tail_start}，"
                f"序列长={len(self)}），收到 {position}。"
            )
        return position

    # ---------- 三种合法操作 ----------

    def append(self, message: Any, raw: dict[str, Any] | None = None) -> None:
        """追加一条消息到 ephemeral_tail 末尾（`raw` 是永不回放的旁路原文）。

        stable_prefix 一经构造就再没有写入接口（本类不提供 set/append 到稳定区的
        方法），"前缀字节不变"由此成为 API 层面的保证，而不是靠调用方自觉。
        """
        self._tail.append(canonical_message(message))
        self._tail_raws.append(dict(raw) if raw else None)

    def replace_tail_after(
        self,
        anchor: int | str,
        messages: Sequence[Any],
        raws: Sequence[dict[str, Any] | None] | None = None,
    ) -> None:
        """从锚点起整段替换：删除锚点之后的消息并追加新消息。

        只影响锚点之后的字节；锚点之前（含整个 stable_prefix）不变。
        """
        position = self.resolve_anchor(anchor)
        keep_count = position - self.tail_start
        self._tail = self._tail[:keep_count]
        self._tail_raws = self._tail_raws[:keep_count]
        for index, message in enumerate(messages):
            self.append(
                message,
                raw=(
                    raws[index]
                    if raws is not None and index < len(raws)
                    else None
                ),
            )
        # 落在被替换区域内的锚点一并失效。
        self._anchors = {
            name: anchor_position
            for name, anchor_position in self._anchors.items()
            if anchor_position < position
        }

    def snapshot(self) -> HarnessContextSnapshot:
        """结构化快照：纯数据、深拷贝、不含开放引用。"""
        return HarnessContextSnapshot(
            stable_prefix=tuple(self._stable),
            ephemeral_tail=tuple(self._tail),
            anchors=dict(self._anchors),
            ephemeral_raws=tuple(self._tail_raws),
        )

    def restore(self, snapshot: HarnessContextSnapshot) -> None:
        """从快照整体恢复消息与锚点（等价于断点重放起点）。"""
        self._stable = list(_copied_messages(snapshot.stable_prefix))
        self._tail = list(_copied_messages(snapshot.ephemeral_tail))
        self._anchors = dict(snapshot.anchors)
        # 旧快照可能缺旁路键：补齐长度，保证两条序列始终逐位对应。
        self._tail_raws = list(_copied_raws(snapshot.ephemeral_raws))[: len(self._tail)]
        self._tail_raws.extend([None] * (len(self._tail) - len(self._tail_raws)))

    @classmethod
    def from_snapshot(
        cls,
        snapshot: HarnessContextSnapshot,
    ) -> "HarnessContext":
        context = cls()
        context.restore(snapshot)
        return context

