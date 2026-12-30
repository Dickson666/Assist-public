"""任务会话嵌套深度（ContextVar）：任务工具的递归护栏的唯一状态源。

**为什么需要它**：`task` 工具对模型可见（主对话层要用它发起编排），而实践层
（`TaskSession`）执行时用的是**同一个工具注册表**——`TaskSession._registered_tool_names`
取 `registry.list()` 全量，schema 与门禁都来自那一份名单。于是"任务里的 agent
再派发子任务"在机制上是通的，必须有一条显式的上限。

**为什么是 ContextVar**：工具实例是启动期构造的**无状态单例**（`registry.register`
重名即报错、跨会话共享），把计数挂在实例上会把"某次嵌套"泄漏成全局状态；
`BaseTool.run(arguments)` 也拿不到任何 per-call 上下文。ContextVar 是唯一既能
"随调用栈走"又不污染实例的载体（仓内先例：`cost/tracker.py` 的 `_CURRENT_CONTEXT`，
注释明确写了"调用语义靠 ContextVar 传递，不靠参数"）。

**深度的语义**：`0` = 主对话层；`n≥1` = 正处在第 n 层任务会话内部。
递增点只有一个——`TaskSession.run()` / `resume()`（见 `agent/task_session.py`），
因为它是**所有入口共用的那一个边界**：`/task` / `/run-file` 命令行路径、`task` 工具
路径、测试注入的 `session_factory` 替身，都经过它。若把递增放进工具里，
`/task` 派出的会话深度仍是 0，"上限"在不同入口就含义不同了。

**不复用 `harness/pending.py::LoopState`** 的理由同编排进度（见 `agent/task_state.py`）：
那套机制只服务"工具确认挂起"的单条现场，与"当前调用栈有多深"的生命周期完全不同。

硬边界：仅标准库。本模块**刻意不 import 任何 agent/task_* 模块**，否则会被
`task_session` 的 import 链拉成环。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

__all__ = ["current_task_depth", "task_depth_scope"]

# 当前任务会话嵌套深度。默认 0 让"没进任何 scope"也能安全取值，无需到处判 None。
_DEPTH: ContextVar[int] = ContextVar("task_session_depth", default=0)


def current_task_depth() -> int:
    """当前嵌套深度：0 = 主对话层，≥1 = 处于某个实践层任务会话内部。"""
    return _DEPTH.get()


@contextmanager
def task_depth_scope() -> Iterator[None]:
    """进入任务会话时把深度 +1，退出时复位（含异常路径）。

    用 token + `reset` 而不是 `set(depth - 1)`：后者在"嵌套作用域乱序退出"或
    "中间有人改过"时会算错，而 `reset` 恢复的是进入前的确切值。`finally` 保证
    任务会话抛异常（含 `HandshakeGenerationError` 之外的各种意外）时深度不会
    永久抬高——那会让整条会话之后的 task 工具调用全部被误拒。
    """
    token = _DEPTH.set(_DEPTH.get() + 1)
    try:
        yield
    finally:
        _DEPTH.reset(token)
