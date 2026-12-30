"""harness 会话记录（ConversationLog）：一条 append-only 的**消息流**（记录层）。

不变量（改本文件前必读）：
- **I1 流一致**：同一分支内，任何一次 LLM 调用的 messages 都是这条流的**字节前缀**。
  因此"步间"与"轮间"没有任何结构差别，唯一的 append 动作就是"把模型真实看到过的
  一条消息写进流"。
- **I2 记录 = 流**：流里的每条消息都逐字节来自一条 `message` 记录，**永不被改写**；
  翻译层只允许"整条跳过（retract）"与"区间替换为摘要（compact）"。
  非消息记录（`turn` / `compact` / `retract` / `session`）是**流外**标记，永不渲染成消息。
- **I3 闭合**：流在允许追加新的 user 消息之前必须闭合（每个 tool_call 恰好一条
  tool 响应）；未闭合的轮以 `turn` 记录（`status=aborted`）收尾。

为什么是消息而不是"轮"：轮是记账单位（trace / 成本 / 记忆 / UI 生命周期），不是传输
单位。曾用"一轮一条记录（user + assistant + tools）"的容器，代价是轮末必须把轮内所有
步**折叠**成一条 assistant 发言——步边界、工具调用与观测的先后、终答的位置全部失真，
而且重新渲染永远造不出与当初下发的 wire 逐字节相同的字节，前缀缓存跨轮必然失效。

分层：本模块是**记录层**（忠实、只增不改）；进 loop 的消息由**翻译层**
（`harness/translation.py`，纯函数）按标记选取，`history_messages()` 只是薄封装。

旁路原文：`message` 存的是**下发给模型的 wire 原样**（可能已被预算截断）；
`raw` 是**永不回放**的旁路（工具完整输出、reasoning、用户原话），只服务审计，
以及将来调整注入策略时不必重写历史。

边界：不 import 任何产品模块；只存消息与标记；不读全局配置。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from harness.protocol import (
    ROLE_ASSISTANT,
    ROLE_TOOL,
    ROLE_USER,
    canonical_message,
)

DEFAULT_LOG_DIR = "data/sessions"
DEFAULT_SESSION_ID = "default"

# 记录类型（jsonl 的 `type` 字段）。
RECORD_TYPE_SESSION = "session"
RECORD_TYPE_MESSAGE = "message"
RECORD_TYPE_TURN = "turn"
RECORD_TYPE_COMPACT = "compact"
RECORD_TYPE_RETRACT = "retract"
# 存储 schema 版本：v3 = 消息流（v2 及更早是"一轮一条记录"，解析时就地展开为消息）。
STORAGE_VERSION = 3
# 压缩摘要在 prompt 里的前缀。落盘摘要保持原文，前缀由翻译层拼接。
DEFAULT_SUMMARY_PREFIX = "更早的对话摘要：\n"

# 分支：消息记录上的分支标签。指针式分支（`branch` 记录 + 分叉点）是本字段的
# 扩展位——见 `docs/development-progress.md`；当前所有消息都在 ROOT_BRANCH。
ROOT_BRANCH = "main"

# 轮状态：completed = 产出了终答；aborted = 未产出（取消 / 步数耗尽仍无终答 /
# 权限拒绝等）。`turn` 记录同时就是"这一轮到这里结束"的**闭合标记**。
TURN_STATUS_COMPLETED = "completed"
TURN_STATUS_ABORTED = "aborted"

# 会话 id 只允许这些字符：文件名直接由 id 派生，必须挡住 "/" 与 ".." 造成的路径穿越。
_SESSION_ID_SAFE = re.compile(r"[^0-9A-Za-z_.\-]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_int(value: Any, default: int = 0) -> int:
    """宽松取整：解析落盘字段用，坏值退化为 `default`（不抛异常）。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_session_id(session_id: str) -> str:
    """把会话 id 规整为安全文件名（防路径穿越；空值退化为 default）。"""
    text = _SESSION_ID_SAFE.sub("_", str(session_id or "").strip())
    return text[:80] or DEFAULT_SESSION_ID


# ---------- 记录类型 ----------


@dataclass(frozen=True)
class MessageRecord:
    """一条消息（一行 jsonl）：wire 原样 + 可选旁路原文。

    `message` 必须与当初下发给模型的 dict **逐字段、逐键序一致**：翻译层直接回放它，
    绝不重新渲染（重渲染是前缀一致性失效的根源）。`raw` 只作审计，不进 prompt。
    """

    seq: int
    message: dict[str, Any]
    ts: str = ""
    turn: int = 0
    branch: str = ROOT_BRANCH
    session_id: str = ""
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": RECORD_TYPE_MESSAGE,
            "seq": self.seq,
            "ts": self.ts,
            "session_id": self.session_id,
            "turn": self.turn,
            "branch": self.branch,
            "message": dict(self.message),
        }
        if self.raw:
            data["raw"] = dict(self.raw)
        return data

    @classmethod
    def from_dict(cls, payload: Any) -> "MessageRecord | None":
        data = dict(payload or {})
        message = data.get("message")
        if not isinstance(message, dict) or not message.get("role"):
            return None
        raw = data.get("raw")
        return cls(
            seq=_as_int(data.get("seq")),
            message=dict(message),
            ts=str(data.get("ts") or ""),
            turn=_as_int(data.get("turn")),
            branch=str(data.get("branch") or ROOT_BRANCH),
            session_id=str(data.get("session_id") or ""),
            raw=dict(raw) if isinstance(raw, dict) and raw else None,
        )


@dataclass(frozen=True)
class TurnRecord:
    """一轮的收尾标记（流外）：轮元数据 + **闭合**语义。

    `status=aborted` 表示这一轮没有产出终答（取消 / 内部原因终止）。上层据此判断
    该轮不该写用户可见回答、也不该触发记忆与人格这类长期状态写入。
    """

    seq: int
    turn: int
    status: str = TURN_STATUS_COMPLETED
    stop_reason: str = ""
    trace_id: str = ""
    ts: str = ""
    branch: str = ROOT_BRANCH
    session_id: str = ""

    @property
    def completed(self) -> bool:
        return self.status == TURN_STATUS_COMPLETED

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": RECORD_TYPE_TURN,
            "seq": self.seq,
            "ts": self.ts,
            "session_id": self.session_id,
            "turn": self.turn,
            "branch": self.branch,
            "status": self.status,
            "stop_reason": self.stop_reason,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "TurnRecord | None":
        data = dict(payload or {})
        turn = _as_int(data.get("turn"))
        if turn <= 0:
            return None
        return cls(
            seq=_as_int(data.get("seq")),
            turn=turn,
            status=str(data.get("status") or TURN_STATUS_COMPLETED),
            stop_reason=str(data.get("stop_reason") or ""),
            trace_id=str(data.get("trace_id") or ""),
            ts=str(data.get("ts") or ""),
            branch=str(data.get("branch") or ROOT_BRANCH),
            session_id=str(data.get("session_id") or ""),
        )


@dataclass(frozen=True)
class CompactionMarker:
    """压缩标记（流外）：序号 `<= up_to_seq` 的**消息**已被 `summary` 替代。

    标记按 message seq 计数（不是按轮）：长轮（十几步）才能被真正压小。
    标记之间互不覆盖：有效前沿取最大 `up_to_seq`。
    """

    seq: int
    up_to_seq: int
    summary: str
    ts: str = ""
    reason: str = ""  # auto（产品压缩触发）/ manual（CLI /compact）

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": RECORD_TYPE_COMPACT,
            "seq": self.seq,
            "ts": self.ts,
            "up_to_seq": self.up_to_seq,
            "summary": self.summary,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "CompactionMarker | None":
        data = dict(payload or {})
        up_to_seq = _as_int(data.get("up_to_seq"))
        if up_to_seq <= 0:
            return None
        return cls(
            seq=_as_int(data.get("seq")),
            up_to_seq=up_to_seq,
            summary=str(data.get("summary") or ""),
            ts=str(data.get("ts") or ""),
            reason=str(data.get("reason") or ""),
        )


@dataclass(frozen=True)
class RetractMarker:
    """撤回标记（流外）：排除被点名的消息序号（服务 regenerate 的尾部一轮）。"""

    seq: int
    seqs: tuple[int, ...]
    ts: str = ""
    reason: str = ""  # regenerate

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": RECORD_TYPE_RETRACT,
            "seq": self.seq,
            "ts": self.ts,
            "seqs": list(self.seqs),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "RetractMarker | None":
        data = dict(payload or {})
        raw = data.get("seqs")
        if not isinstance(raw, (list, tuple)):
            return None
        seqs = tuple(value for value in (_as_int(item) for item in raw) if value > 0)
        if not seqs:
            return None
        return cls(
            seq=_as_int(data.get("seq")),
            seqs=seqs,
            ts=str(data.get("ts") or ""),
            reason=str(data.get("reason") or ""),
        )


@dataclass(frozen=True)
class SessionHeader:
    """文件头元数据（可缺失；旧文件没有它也能读）。"""

    session_id: str
    v: int = STORAGE_VERSION
    created_at: str = ""
    parent: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": RECORD_TYPE_SESSION,
            "v": self.v,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "parent": self.parent,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "SessionHeader | None":
        data = dict(payload or {})
        session_id = str(data.get("session_id") or "")
        if not session_id:
            return None
        parent = data.get("parent")
        return cls(
            session_id=session_id,
            v=_as_int(data.get("v"), STORAGE_VERSION),
            created_at=str(data.get("created_at") or ""),
            parent=dict(parent) if isinstance(parent, dict) else None,
        )


Record = MessageRecord | TurnRecord | CompactionMarker | RetractMarker | SessionHeader


# ---------- v2 及更早：一轮一条记录 → 就地展开为消息 ----------


def _legacy_turn_to_messages(payload: dict[str, Any], seq: int) -> list[dict[str, Any]]:
    """把 v2 的 `turn` 记录（user + assistant + tools）展开成当时的消息序列。

    还原口径与 v2 翻译层逐字一致（工具轮的 tool_call_id 仍按 `seq + 序号` 生成），
    因此老会话继续可读，且**不重写历史文件**——迁移只发生在解析时。
    """
    user = str(payload.get("user") or "")
    assistant = str(payload.get("assistant") or "")
    raw_tools = payload.get("tools")
    tools = [item for item in raw_tools or [] if isinstance(item, dict)] if isinstance(
        raw_tools, (list, tuple)
    ) else []
    messages: list[dict[str, Any]] = []
    if user:
        messages.append({"role": ROLE_USER, "content": user})
    if tools:
        messages.append(
            {
                "role": ROLE_ASSISTANT,
                "content": assistant,
                "tool_calls": [
                    {
                        "id": f"call_{seq}_{index}",
                        "type": "function",
                        "function": {
                            "name": str(item.get("tool_name") or ""),
                            "arguments": str(item.get("arguments") or ""),
                        },
                    }
                    for index, item in enumerate(tools)
                ],
            }
        )
        for index, item in enumerate(tools):
            messages.append(
                {
                    "role": ROLE_TOOL,
                    "tool_call_id": f"call_{seq}_{index}",
                    "content": str(item.get("content") or item.get("error") or ""),
                }
            )
    elif assistant:
        messages.append({"role": ROLE_ASSISTANT, "content": assistant})
    return messages


def parse_records(lines: Iterable[str]) -> list[Record]:
    """逐行解析记录；坏行/未知 type 跳过；无 seq 按读入顺序补齐。

    v2 的 `turn` 记录（无 `message` 字段）就展开成同 `seq`/`turn` 的多条
    `message` 记录 + 一条 `turn` 记录，对上层呈现为同一种流。
    """
    records: list[Record] = []
    next_seq = 1
    for line in lines:
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        for record in _parse_record(payload):
            if isinstance(record, SessionHeader):
                records.append(record)
                continue
            if record.seq <= 0:
                record = replace(record, seq=next_seq)
            next_seq = max(next_seq, record.seq) + 1
            records.append(record)
    return records


def _parse_record(payload: Any) -> list[Record]:
    """一条 jsonl → 0..N 条记录（v2 的 turn 会展开成多条）。"""
    if not isinstance(payload, dict):
        return []
    kind = str(payload.get("type") or RECORD_TYPE_MESSAGE)
    if kind == RECORD_TYPE_MESSAGE:
        record = MessageRecord.from_dict(payload)
        return [record] if record is not None else []
    if kind == RECORD_TYPE_TURN:
        return _parse_turn_record(payload)
    if kind == RECORD_TYPE_COMPACT:
        record = CompactionMarker.from_dict(payload)
        return [record] if record is not None else []
    if kind == RECORD_TYPE_RETRACT:
        record = RetractMarker.from_dict(payload)
        return [record] if record is not None else []
    if kind == RECORD_TYPE_SESSION:
        record = SessionHeader.from_dict(payload)
        return [record] if record is not None else []
    return []  # 未知 type：跳过，但不影响同文件里的其他记录


def _parse_turn_record(payload: dict[str, Any]) -> list[Record]:
    """`turn` 记录：v3 是纯标记；v2 及更早（带 user/assistant）就地展开为消息。"""
    if "user" not in payload and "assistant" not in payload:
        record = TurnRecord.from_dict(payload)
        return [record] if record is not None else []
    seq = _as_int(payload.get("seq"))
    turn = seq or 1
    messages = _legacy_turn_to_messages(payload, seq)
    if not messages:
        return []
    records: list[Record] = [
        MessageRecord(
            seq=seq,
            message=message,
            ts=str(payload.get("ts") or ""),
            turn=turn,
            session_id=str(payload.get("session_id") or ""),
        )
        for message in messages
    ]
    records.append(
        TurnRecord(
            seq=seq,
            turn=turn,
            status=TURN_STATUS_COMPLETED,
            stop_reason=str(payload.get("stop_reason") or ""),
            trace_id=str(payload.get("trace_id") or ""),
            ts=str(payload.get("ts") or ""),
            session_id=str(payload.get("session_id") or ""),
        )
    )
    return records


def _belongs_to(record: Record, session_id: str) -> bool:
    """会话归属过滤：带 `session_id` 的记录（消息 / 轮 / 文件头）必须与本会话一致。"""
    owner = getattr(record, "session_id", "")
    return not owner or owner == session_id


class ConversationLog:
    """按会话落盘的消息流（append-only jsonl）。

    ``enabled=False`` 时所有读写都是 no-op，用于显式关闭（默认开启）。
    """

    def __init__(
        self,
        *,
        directory: str | Path = DEFAULT_LOG_DIR,
        session_id: str = DEFAULT_SESSION_ID,
        branch: str = ROOT_BRANCH,
        enabled: bool = True,
    ) -> None:
        # directory 不在此处创建：首次写入（_append_records）时才 mkdir，避免只读
        # 会话凭空留下一个空目录。
        self.directory = Path(directory)
        self.session_id = safe_session_id(session_id)
        self.branch = str(branch or ROOT_BRANCH)
        self.enabled = bool(enabled)

    @property
    def path(self) -> Path:
        """本会话的记录文件路径。"""
        return self.directory / f"{self.session_id}.jsonl"

    # ---------- 写 ----------

    def append_messages(
        self,
        messages: Sequence[Any],
        *,
        turn: int,
        branch: str | None = None,
        raws: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[MessageRecord]:
        """追加一轮新增的全部消息（**一次写入**：一轮要么完整落盘、要么完全不落盘）。

        `raws` 与 `messages` 逐位对应（缺位 / 空值表示无旁路原文）。
        """
        if not self.enabled or not messages:
            return []
        branch_name = str(branch or self.branch)
        seq = self.next_seq()
        records = [
            MessageRecord(
                seq=seq + index,
                message=canonical_message(message),
                ts=_now(),
                turn=int(turn),
                branch=branch_name,
                session_id=self.session_id,
                raw=(
                    dict(raws[index])
                    if raws is not None
                    and index < len(raws)
                    and raws[index]
                    else None
                ),
            )
            for index, message in enumerate(messages)
        ]
        self._append_records(records)
        return records

    def append_turn(
        self,
        *,
        turn: int,
        status: str = TURN_STATUS_COMPLETED,
        stop_reason: str = "",
        trace_id: str = "",
        branch: str | None = None,
    ) -> TurnRecord | None:
        """追加一条轮标记（同时就是该轮的**闭合标记**）。"""
        if not self.enabled:
            return None
        record = TurnRecord(
            seq=self.next_seq(),
            turn=int(turn),
            status=str(status or TURN_STATUS_COMPLETED),
            stop_reason=str(stop_reason or ""),
            trace_id=str(trace_id or ""),
            ts=_now(),
            branch=str(branch or self.branch),
            session_id=self.session_id,
        )
        self._append_records([record])
        return record

    def append_compaction(
        self,
        *,
        up_to_seq: int,
        summary: str,
        reason: str = "auto",
    ) -> CompactionMarker | None:
        """追加一条压缩标记（增量、只增不改）。幂等：不推进前沿或摘要为空时不写。"""
        if not self.enabled:
            return None
        text = str(summary or "")
        frontier, _ = self.compaction_state()
        if not text or int(up_to_seq) <= frontier:
            return None
        marker = CompactionMarker(
            seq=self.next_seq(),
            up_to_seq=int(up_to_seq),
            summary=text,
            ts=_now(),
            reason=str(reason or ""),
        )
        self._append_records([marker])
        return marker

    def append_retract(
        self,
        *,
        seqs: Sequence[int],
        reason: str = "regenerate",
    ) -> RetractMarker | None:
        """追加一条撤回标记（只影响被点名的消息，不回收 `seq`、不改写文件）。"""
        if not self.enabled:
            return None
        wanted = tuple(
            value for value in (_as_int(item) for item in seqs or ()) if value > 0
        )
        if not wanted:
            return None
        marker = RetractMarker(
            seq=self.next_seq(),
            seqs=wanted,
            ts=_now(),
            reason=str(reason or ""),
        )
        self._append_records([marker])
        return marker

    def retract_last_turn(self, *, reason: str = "regenerate") -> bool:
        """撤回最后一轮（供"重新生成"用）：追加 retract 标记，记录层原文保留。

        返回是否真的撤回了一轮。这是 regenerate 的唯一入口——不再有整份重写路径。
        """
        if not self.enabled:
            return False
        records = self.records()
        last_turn = max(
            (record.turn for record in records if isinstance(record, TurnRecord)),
            default=0,
        )
        if last_turn <= 0:
            return False
        seqs = [
            record.seq
            for record in records
            if isinstance(record, MessageRecord) and record.turn == last_turn
        ]
        turn_seqs = [
            record.seq
            for record in records
            if isinstance(record, TurnRecord) and record.turn == last_turn
        ]
        if not seqs:
            return False
        self.append_retract(seqs=[*seqs, *turn_seqs], reason=reason)
        return True

    def _append_records(self, records: Sequence[Record]) -> None:
        """单次写入多条记录：记录层唯一的写入路径（只增不改）。"""
        if not records:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
            for record in records
        )
        with self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(payload)

    def clear(self) -> None:
        """清空本会话记录（供 /new 之类的入口使用）。

        这是记录层**唯一**会删除文件的路径（其余一律追加），因此只应由显式入口调用；
        `enabled=False` 时为空操作。
        """
        if not self.enabled:
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            return

    # ---------- 读 ----------

    def records(self) -> list[Record]:
        """本会话的全部记录（按写入顺序；坏行跳过；文件不存在返回空表）。

        每次调用都重读整个文件，不做缓存：记录层是事实源，缓存会引入"文件被外部
        追加后视图过期"的隐蔽 bug。因此上层需要多个量时应先取一次 `records()`。
        """
        if not self.enabled or not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        # 文件名已隔离会话；再按字段过滤一次，防止文件被人工拼接/误用。
        return [
            record
            for record in parse_records(lines)
            if _belongs_to(record, self.session_id)
        ]

    def messages(self, *, branch: str | None = None) -> list[MessageRecord]:
        """本分支的全部消息记录（未应用压缩前沿与撤回标记）。"""
        name = str(branch or self.branch)
        return [
            record
            for record in self.records()
            if isinstance(record, MessageRecord) and record.branch == name
        ]

    def turns(self) -> list[TurnRecord]:
        """本会话的全部轮标记（供产品侧算压缩前沿、判断未闭合轮）。"""
        return [
            record for record in self.records() if isinstance(record, TurnRecord)
        ]

    def next_seq(self) -> int:
        """下一条记录的 `seq`（空文件为 1）。删除/撤回都不回收 `seq`。"""
        return (
            max(
                (
                    record.seq
                    for record in self.records()
                    if not isinstance(record, SessionHeader)
                ),
                default=0,
            )
            + 1
        )

    def next_turn(self) -> int:
        """下一轮的轮号（1-based）。"""
        return max((turn.turn for turn in self.turns()), default=0) + 1

    def turn_count(self) -> int:
        """记录层里的轮数（含已被压缩覆盖、已被撤回的轮次）。"""
        return len(self.turns())

    def turn_end_seq(self, turn: int) -> int:
        """第 `turn` 轮最后一条消息的 `seq`——**轮间位置**的规范表示。

        分叉点 / 压缩前沿这类"轮间"操作都必须落在轮边界上（落在轮中间会让
        回放的流停在半个工具往返上）。`turn` 超过末轮时返回末尾消息的 seq。
        """
        seqs = [
            record.seq
            for record in self.messages()
            if record.turn <= int(turn)
        ]
        return max(seqs, default=0)

    def compaction_state(self) -> tuple[int, str]:
        """(frontier, summary)：生效的压缩前沿（message seq）与摘要。"""
        records = self.records()
        translation = self._translation()
        return (
            translation.effective_frontier(records),
            translation.effective_summary(records),
        )

    def kept_tokens(self, *, branch: str | None = None) -> int:
        """前沿之后（未被撤回）消息的估算 token 数——压缩触发判据。"""
        return self._translation().kept_tokens(
            self.records(), branch=str(branch or self.branch)
        )

    def history_messages(self, *, branch: str | None = None) -> list[dict[str, Any]]:
        """本会话进 loop 的历史消息（应用压缩前沿与撤回；**逐字节原样**）。

        签名与返回类型保持不变，`HarnessSession` 与各入口不需要感知翻译层。
        """
        if not self.enabled:
            return []
        return self._translation().select_messages(
            self.records(), branch=str(branch or self.branch)
        ).messages

    def _translation(self):
        """延迟导入翻译层：翻译层反向依赖本模块的记录类型，避免循环导入。"""
        from harness import translation

        return translation

    # ---------- 分叉 ----------

    def fork(
        self,
        *,
        at_seq: int,
        new_session_id: str,
        directory: str | Path | None = None,
    ) -> "ConversationLog":
        """把 `seq <= at_seq` 的流切片成新会话（只读父文件，绝不修改父文件）。

        `at_seq` 应当是**轮间位置**（用 `turn_end_seq(turn)` 取），落在轮中间会让
        切片停在一个半截的工具往返上。新文件第一行写 `SessionHeader`
        （`parent = {"session_id": 父, "seq": at_seq}`），其后是被复制的记录（保持
        原 `seq`）。压缩标记只在 `up_to_seq <= at_seq` 时保留——否则分叉后会把
        "分叉点之后才被压掉"的内容重新注入。
        """
        child = ConversationLog(
            directory=self.directory if directory is None else directory,
            session_id=new_session_id,
            enabled=self.enabled,
        )
        if not self.enabled:
            return child
        header = SessionHeader(
            session_id=child.session_id,
            created_at=_now(),
            parent={"session_id": self.session_id, "seq": int(at_seq)},
        )
        sliced: list[Record] = []
        for record in self.records():
            if isinstance(record, (MessageRecord, TurnRecord)):
                if record.seq <= at_seq:
                    sliced.append(replace(record, session_id=child.session_id))
            elif isinstance(record, CompactionMarker):
                if record.up_to_seq <= at_seq:
                    sliced.append(record)
        child._append_records([header, *sliced])
        return child

