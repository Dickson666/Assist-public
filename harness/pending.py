"""harness 阶段 5：重启级 pending 持久化（LoopState + LoopStateStore）。

背景：LoopEngine 的权限确认现场目前只在进程内（_pending_request /
_pending_step / RepeatGuard._seen），进程重启即丢。本模块把「最小恢复集」
落盘——HarnessContext 快照 + 被暂停的 ToolCall + 步数 + 去重状态 + 策略
配置 + 审批元数据（内部重构记录 阶段 5）。

约束：
- 只保存可序列化值，不落 LLM 客户端 / ToolRegistry / PermissionGate 等
  可重建对象（恢复时由上层重新注入）；
- 序列化独立于 harness.loop（loop.py 只暴露最小状态接口），本模块可
  独立编译与测试；
- 存储路径独立于旧 PendingActionStore（data/pending_actions.json），避免
  格式冲突；遇到非本格式文件一律忽略，不做旧数据迁移。

状态机：`pending` →（用户确认）`approved`（记 approved_at）→ `completed`；
`pending` →（用户拒绝）`rejected`。`action_type` 区分两类挂起：`approval` 挂具体
工具（恢复时直接执行该请求），`continuation` 不挂工具（恢复时只临时提高步数上限，
让模型接着决策）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.context import HarnessContextSnapshot
from harness.loop import LoopConfig
# `ToolCall` 的落盘/还原只有一份实现（`harness.protocol`），本模块直接复用——此前
# 两处各写一份同构实现、靠注释约定"新增字段时两处必须同步"。原名在本模块继续可用
# （`from harness.pending import tool_call_to_dict` 的既有引用不受影响）。
from harness.protocol import ToolCall, tool_call_from_dict, tool_call_to_dict

DEFAULT_LOOP_STATE_PATH = "data/pending_loop.json"
STORAGE_FORMAT = "harness_loop_state"
STORAGE_VERSION = 1
DEFAULT_EXPIRE_HOURS = 168  # 7 天

ACTION_TYPE_APPROVAL = "approval"
ACTION_TYPE_CONTINUATION = "continuation"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def loop_config_to_dict(config: LoopConfig) -> dict[str, Any]:
    """全字段导出（与 `loop_config_from_dict` 的逐字段读取并不对称，见其 docstring）。"""
    return asdict(config)


def loop_config_from_dict(payload: Any) -> LoopConfig:
    """从落盘 dict 还原 LoopConfig；缺字段取默认值（旧快照向前兼容）。

    这里刻意逐字段手写映射（而不是 `LoopConfig(**data)`）：旧快照可能缺键、也可能
    带已被删除的键，逐字段读取只挑认识的键即可。代价是**新增 LoopConfig 字段时
    必须在此显式补一行**，否则重启恢复会静默退回默认值。
    """
    data = dict(payload or {})
    return LoopConfig(
        max_steps=int(data.get("max_steps") or 10),
        max_same_tool_calls=int(data.get("max_same_tool_calls") or 1),
        max_json_repair_retries=int(data.get("max_json_repair_retries") or 1),
        fail_fast_on_tool_error=bool(data.get("fail_fast_on_tool_error") or False),
        continuation_steps=int(data.get("continuation_steps") or 0),
        # 追加字段：旧快照没有该键时取 0（不限制），保持向后兼容。
        max_tool_result_chars=int(data.get("max_tool_result_chars") or 0),
        # WP5 验证回路的额度：旧快照没有该键时取 0（等于关闭回路），与 LoopConfig 默认一致。
        # 2026-09 修复：此前漏了这一行，导致重启级恢复后验证额度静默退回 0
        # （重启前开启的验证回路失效）—— 正是本函数 docstring 警告过的那种漏改。
        max_verification_retries=int(data.get("max_verification_retries") or 0),
    )


@dataclass(frozen=True)
class LoopState:
    """重启恢复所需的最小现场：消息快照 + 循环内部状态 + 审批元数据。

    “最小”的含义是只放**无法重建**的东西：LLM 客户端、ToolRegistry、
    PermissionGate、prompt 装配结果都能由入口重新提供，故不落盘；而
    `context_snapshot`（模型已经看到过的历史）、`repeat_seen`（去重计数）、
    `current_step`、`allowed_tool_names` 一旦丢失就无法无副作用地重放。
    `continuation` 类挂起没有具体工具，因此 `tool_call` 为 None。
    """

    id: str
    action_type: str = ACTION_TYPE_APPROVAL
    status: str = "pending"
    user_message: str = ""
    reason: str = ""
    tool_call: ToolCall | None = None
    context_snapshot: HarnessContextSnapshot | None = None
    current_step: int = 0
    repeat_seen: dict[str, int] = field(default_factory=dict)
    event_log_pos: int = 0
    config: LoopConfig | None = None
    allowed_tool_names: tuple[str, ...] = ()
    trace_id: str | None = None
    created_at: str = field(default_factory=_now)
    approved_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "action_type": self.action_type,
            "status": self.status,
            "user_message": self.user_message,
            "reason": self.reason,
            "tool_call": (
                tool_call_to_dict(self.tool_call) if self.tool_call is not None else None
            ),
            "context_snapshot": (
                self.context_snapshot.to_dict()
                if self.context_snapshot is not None
                else None
            ),
            "current_step": self.current_step,
            "repeat_seen": dict(self.repeat_seen),
            "event_log_pos": self.event_log_pos,
            "config": (
                loop_config_to_dict(self.config) if self.config is not None else None
            ),
            "allowed_tool_names": list(self.allowed_tool_names),
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "approved_at": self.approved_at,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "LoopState":
        data = dict(payload or {})
        snapshot_payload = data.get("context_snapshot")
        config_payload = data.get("config")
        tool_call_payload = data.get("tool_call")
        return cls(
            id=str(data.get("id") or ""),
            action_type=str(data.get("action_type") or ACTION_TYPE_APPROVAL),
            status=str(data.get("status") or "pending"),
            user_message=str(data.get("user_message") or ""),
            reason=str(data.get("reason") or ""),
            tool_call=(
                tool_call_from_dict(tool_call_payload)
                if tool_call_payload is not None
                else None
            ),
            context_snapshot=(
                HarnessContextSnapshot.from_dict(snapshot_payload)
                if snapshot_payload is not None
                else None
            ),
            current_step=int(data.get("current_step") or 0),
            repeat_seen={
                str(name): int(count)
                for name, count in dict(data.get("repeat_seen") or {}).items()
            },
            event_log_pos=int(data.get("event_log_pos") or 0),
            config=(
                loop_config_from_dict(config_payload)
                if config_payload is not None
                else None
            ),
            allowed_tool_names=tuple(
                str(name) for name in (data.get("allowed_tool_names") or ())
            ),
            trace_id=data.get("trace_id"),
            created_at=str(data.get("created_at") or _now()),
            approved_at=data.get("approved_at"),
        )


class LoopStateStore:
    """LoopState 落盘存储：JSON 文件，独立于旧 PendingActionStore 格式。

    构造时全量读入内存，之后读走内存、写做全量重写——挂起项数量天然极少（同一
    会话同一时刻至多一个），不值得做增量写；全量重写还顺带把过期项物理清掉。
    文件带 `format`/`version` 标记：不是本格式的文件（包括旧的
    pending_actions.json）一律当空存储忽略，不做迁移。
    """

    def __init__(
        self,
        state_path: str | Path | None = None,
        expire_hours: int | None = None,
    ) -> None:
        self.state_path = (
            Path(state_path) if state_path else Path(DEFAULT_LOOP_STATE_PATH)
        )
        # 过期时长（小时）；None 表示不过期；加载/列出时清除过期项。
        self.expire_hours = (
            DEFAULT_EXPIRE_HOURS if expire_hours is None else int(expire_hours)
        )
        self._states: dict[str, LoopState] = {}
        self._load()

    def save(self, state: LoopState) -> LoopState:
        self._states[state.id] = state
        self._save()
        return state

    def get(self, action_id: str) -> LoopState:
        """取一条挂起现场；不存在或已过期都抛 KeyError（过期项顺手剔除）。"""
        try:
            state = self._states[action_id]
        except KeyError as exc:
            raise KeyError(f"找不到待确认操作：{action_id}") from exc
        if self._is_expired(state):
            self._states.pop(action_id, None)
            raise KeyError(f"待确认操作 {action_id} 已过期。")
        return state

    def pending(self) -> list[LoopState]:
        """全部未过期且仍为 pending 的现场，按创建时间升序（供 /pending 展示）。"""
        return [
            state
            for state in sorted(
                self._states.values(), key=lambda item: item.created_at
            )
            if state.status == "pending" and not self._is_expired(state)
        ]

    def _is_expired(self, state: LoopState) -> bool:
        if not self.expire_hours or self.expire_hours <= 0:
            return False
        try:
            created = datetime.fromisoformat(state.created_at)
        except ValueError:
            # 时间戳坏掉时宁可判为不过期：误删一条用户还没确认的请求，比多留它几天更糟。
            return False
        delta = datetime.now(timezone.utc) - created
        return delta.total_seconds() > self.expire_hours * 3600

    def mark_approved(self, action_id: str) -> LoopState:
        state = self.get(action_id)
        if state.status != "pending":
            raise ValueError(f"待确认操作状态不是 pending：{state.status}")
        updated = replace(state, status="approved", approved_at=_now())
        return self.save(updated)

    def reject(self, action_id: str) -> LoopState:
        state = self.get(action_id)
        if state.status != "pending":
            raise ValueError(f"待确认操作状态不是 pending：{state.status}")
        return self.save(replace(state, status="rejected"))

    def complete(self, action_id: str) -> LoopState:
        state = self.get(action_id)
        if state.status != "approved":
            raise ValueError(f"待确认操作状态不是 approved：{state.status}")
        return self.save(replace(state, status="completed"))

    def remove(self, action_id: str) -> None:
        self._states.pop(action_id, None)
        self._save()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict) or payload.get("format") != STORAGE_FORMAT:
            return
        pruned = False
        for raw_state in payload.get("states") or []:
            if not isinstance(raw_state, dict):
                continue
            try:
                state = LoopState.from_dict(raw_state)
            except (KeyError, TypeError, ValueError):
                continue
            if self._is_expired(state):
                pruned = True
                continue
            self._states[state.id] = state
        if pruned:
            # 物理清理：有过期项时整体重写文件，去掉过期记录。
            self._save()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": STORAGE_FORMAT,
            "version": STORAGE_VERSION,
            "states": [
                state.to_dict()
                for state in sorted(
                    self._states.values(), key=lambda item: item.created_at
                )
            ],
        }
        self.state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
