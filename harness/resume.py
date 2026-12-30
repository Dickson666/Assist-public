"""挂起项的确认恢复：`pending → approved → completed` 的**唯一**实现。

**为什么存在**：同一个状态机此前在两个入口各写了一遍 —— CLI 的
`/confirm <id>`（`chat.py::handle_confirm_command`）与 FastAPI 后端的
`POST /api/pending/{id}/confirm`（`webapp/backend/app/service.py::confirm_pending`）。
它是个**四象限**：

|               | approval（执行被挂起的工具） | continuation（只加步数） |
| ------------- | ---------------------------- | ------------------------ |
| 进程内命中     | `resume_after_approval`       | `resume_with_continuation` |
| 快照重建       | `resume_from_state`           | `resume_continuation_from_state` |

两份实现各自手写这棵树，任何象限的语义变化都要改两处，而**分叉已经发生**：
CLI 在两条 resume 分支**之后**才把进程内现场摘掉，webapp 在**调用 resume 之前**
就 pop 了（异常路径下清理时机不同）。现在四象限与"何时摘现场"都收在这里，两个
入口只剩"展示什么 / 怎么登记新现场"。

三个必须保持的语义（都在下面的函数里，改之前先读）：
1. **`mark_approved` 在续跑之前**：续跑前落盘状态就已推进到 approved，续跑期间
   进程崩掉也不会回到 pending；
2. **恢复不重问模型**：审批类挂起直接执行被暂停的那个工具请求，continuation
   类只临时抬高步数上限（见 `harness/loop.py` 的 `_drive`）；
3. **"确认一次只放行一个请求"**：恢复后又挂起时**不**把原 action 标成 completed
   —— 要再确认一轮（见 `complete_pending`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from harness.pending import ACTION_TYPE_CONTINUATION, LoopState, LoopStateStore
from harness.session import TurnRequest

__all__ = [
    "PendingResumeResult",
    "build_resume_request",
    "complete_pending",
    "resume_pending",
]


@dataclass(frozen=True)
class PendingResumeResult:
    """一次确认恢复的结果。

    `session` 是**真正跑出这一轮**的门面：续跑后若又挂起，调用方要拿它登记新的
    进程内现场（CLI 进 `_PAUSED_SESSIONS`、webapp 进 `_paused_runs`），所以两者
    一起返回。`context` 的类型是 `TurnContext`（测试里可以是同属性的替身）。
    """

    context: Any
    session: Any


def build_resume_request(state: LoopState) -> TurnRequest:
    """恢复轮的 `TurnRequest`：只带原始用户消息。

    恢复轮**不重新装配 prompt**（现场在 `LoopState` 的快照里），`message` 与
    `agent_task` 这两项只用于 trace 与成本标签，因此直接取 `user_message`。
    """
    return TurnRequest(
        message=state.user_message or "",
        agent_task=state.user_message or None,
    )


def resume_pending(
    store: LoopStateStore,
    action_id: str,
    *,
    paused_session: Any = None,
    fresh_session_factory: Callable[[], Any] | None = None,
) -> PendingResumeResult:
    """确认一个挂起项并续跑（四象限的唯一实现）。

    `paused_session`：进程内现场（**调用方已经把它从自己的表里摘掉了**）。
    为 None 时走重启恢复：用 `fresh_session_factory()` 拿一个门面，从 `LoopState`
    快照重建 runner（llm / registry / permission 由当前会话重新注入）。

    异常语义照旧：`store.get` 找不到 → `KeyError`；门面没有可恢复的现场 →
    `ValueError`。两个入口各自把这两种情况翻译成自己的提示 / HTTP 响应。
    """
    state = store.get(action_id)
    # 续跑**之前**推进状态：崩在续跑里也不会回到 pending（语义 1）。
    store.mark_approved(action_id)
    request = build_resume_request(state)
    continuation = state.action_type == ACTION_TYPE_CONTINUATION

    if paused_session is not None:
        # 进程内恢复：沿用同一个 runner，模型不必重看历史，最省 token。
        session = paused_session
        if continuation:
            context = session.resume_with_continuation(request=request)
        else:
            context = session.resume_after_approval(request=request)
    else:
        if fresh_session_factory is None:
            raise ValueError("没有可恢复的现场，也没有可用于重建的门面。")
        session = fresh_session_factory()
        if continuation:
            context = session.resume_continuation_from_state(state, request=request)
        else:
            context = session.resume_from_state(state, request=request)
    return PendingResumeResult(context=context, session=session)


def complete_pending(
    store: LoopStateStore,
    action_id: str,
    result: PendingResumeResult,
) -> bool:
    """续跑结束后的收尾：跑完才算 completed。

    返回 True 表示这一轮真正跑完、原 action 已标成 `completed`；返回 False 表示
    **恢复后又挂起了**（还有别的请求要确认）——此时原 action 保持 approved，
    调用方必须把 `result.session` 登记成新的进程内现场并让用户再确认一轮
    （语义 3："确认一次只放行一个请求"）。

    标 completed 失败（KeyError / ValueError）不算错误：状态可能已被前面某步推到
    终态，视同已完成。
    """
    if result.context.pending_action_id:
        return False
    try:
        store.complete(action_id)
    except (KeyError, ValueError):
        pass
    return True
