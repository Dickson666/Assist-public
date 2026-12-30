"""单编排不变量的机制层：进程内 busy 标志 + 三把跨进程文件锁。

2026-10 从 ``agent/task_service.py`` 按职责拆出（纯移动、行为不变）：
"同一时刻只允许一次编排（含后台）"的三层拦截里，机制部分归本模块——
①进程内 ``_busy_reason`` + ``RLock``；②``ProcessFileLock``（跨进程 /
同进程多实例，原语见 ``agent/process_lock.py``）。**"锁哪些文件"**（槽位 /
本次编排 / 工作区租约的路径与开关派生）是服务层的配置知识，经 ``targets``
回调注入；``busy_error``（服务层异常类）与 ``note_compact``（锁文件里
"是谁"的紧凑视图）同为注入——本模块不 import task_service（那会成环：
服务装配本模块）。

**锁序固定**：进度索引槽位 → 本次编排 id → 工作区租约；三把锁全部**非阻塞**
获取（抢不到立刻抛），顺序只决定"先报哪种冲突"，不构成死锁条件。

刻意保留的语义（与拆分前逐行为一致）：

- 部分获取失败时把**已拿到的那部分**放掉再抛——一次冲突不能把槽位永久漏在
  自己手里；
- 冲突文案分**索引侧 / 工作区侧**两套（后者要额外说清三件事：占用者不在本
  会话的进度里、不要去 status 里等它、冲突的代价是**双向的验收失真**——
  详见两个文案构造器）；
- 工作区租约的锁文件里留下"是谁在占"（note）——被挡的一方可能属于另一个
  会话 / 另一份 ``state_path``，那边的进度本会话查不到，只能靠这里的信息。

硬边界：仅标准库 + ``agent.process_lock``；无 task_* 依赖、无 LLM、无编排知识。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from agent.process_lock import LockBusyError, ProcessFileLock

__all__ = ["TaskSlotManager"]


class TaskSlotManager:
    """编排槽位的获取 / 释放 / 冲突呈现（单编排不变量的机制层）。"""

    def __init__(
        self,
        *,
        targets: Callable[[str], list[tuple[str, Path, str]]],
        busy_error: Callable[[str], Exception],
        note_compact: Callable[[str, int], str],
    ) -> None:
        """``targets(orchestration_id)`` 返回要占用的锁：``(种类, 路径, 人读说明)``。

        ``busy_error(text)`` 构造冲突异常（服务层注入自己的异常类型）；
        ``note_compact(text, limit)`` 把"是谁"压成锁文件里的单行紧凑视图。
        """
        self._targets = targets
        self._busy_error = busy_error
        self._note_compact = note_compact
        # 进程内那一层：`_busy_reason` 非空即"本实例有编排在跑"（前台阻塞中
        # 或后台线程活跃）。跨进程那一层见 `acquire`。
        self._lock = threading.RLock()
        self._busy_reason = ""

    # ---- 进程内那一层 -----------------------------------------------------

    def raise_if_busy(self) -> None:
        """进程内单编排不变量（调用方需持锁）。"""
        if self._busy_reason:
            raise self._busy_error(
                f"已有编排正在运行（{self._busy_reason}）：同一时刻只允许一次任务编排"
                "（索引文件是所有编排共享的，并发写会互相覆盖；进度与成本也需要可归因）。"
                "请先用 task action=status 查看进度，等它结束后再启动。"
            )

    def reserve(self, reason: str) -> None:
        """占用编排槽位（进程内那一层；跨进程那一层见 ``acquire``）。"""
        with self._lock:
            self.raise_if_busy()
            self._busy_reason = reason

    def update_reason(self, reason: str) -> None:
        """改写 busy 描述（先占位"准备中"、拿到 job 号后换成可读的现场描述）。"""
        with self._lock:
            self._busy_reason = reason

    def release(self) -> None:
        """释放编排槽位（``finally`` 里调用，异常路径也必须放）。"""
        with self._lock:
            self._busy_reason = ""

    # ---- 跨进程那一层 ------------------------------------------------------

    def acquire(self, orchestration_id: str, reason: str) -> list[ProcessFileLock]:
        """占用编排槽位（进程内标志 + 跨进程文件锁），返回已持有的锁（按获取顺序）。

        失败时把**已拿到的那部分**放掉再抛——否则一次冲突会把槽位永久漏在
        自己手里。调用方负责在结束时 ``release_slot(locks)``；异常路径由
        本方法自己兜住。
        """
        self.reserve(reason)
        held: list[ProcessFileLock] = []
        try:
            for kind, path, what in self._targets(orchestration_id):
                lock = ProcessFileLock(path)
                try:
                    # 租约里留下"是谁在占"，让被挡的一方拿到可行动的信息：
                    # 工作区租约的占用者可能属于**另一个会话**，那边的进度本会话查不到。
                    lock.acquire(
                        note=self._note_compact(reason, 100) if kind == "workspace" else ""
                    )
                except LockBusyError as error:
                    owner = lock.owner_description()
                    if kind == "workspace":
                        raise self._busy_error(
                            self._workspace_busy_text(path, owner)
                        ) from error
                    raise self._busy_error(self._index_busy_text(what, owner)) from error
                held.append(lock)
        except BaseException:
            self.release_slot(held)
            raise
        return held

    def release_slot(
        self, locks: list[ProcessFileLock] | tuple[ProcessFileLock, ...]
    ) -> None:
        """释放 ``acquire`` 拿到的锁（逆序），并清掉进程内标志。"""
        for lock in reversed(list(locks)):
            lock.release()
        self.release()

    @contextmanager
    def orchestration_slot(
        self, orchestration_id: str, reason: str
    ) -> Iterator[None]:
        """同步路径用的槽位上下文（前台阻塞到结束，``with`` 出来即释放）。"""
        locks = self.acquire(orchestration_id, reason)
        try:
            yield
        finally:
            self.release_slot(locks)

    # ---- 冲突文案 -----------------------------------------------------------

    def _index_busy_text(self, what: str, owner: str) -> str:
        """进度索引侧的冲突（槽位 / 同一次编排）。

        文案要点（都是"防止模型据此做错决策"的）：**本次没有启动任何东西**、这不是编排
        失败、重试无效（非阻塞失败）但等对方结束后直接重试即可。`task action=status`
        在这里**确实**看得到占用者（同一份索引），所以可以照旧让它去查。
        """
        detail = f"（占用者：{owner}）" if owner else ""
        return (
            f"已有编排正在运行：{what} 正被占用{detail}。同一时刻只允许一次任务编排"
            "（进度索引是共享文件，并发写会互相覆盖；进度行与成本也需要可归因）。"
            "本次并未启动任何编排，也没有改动进度或工作区；现在立刻重试同样会被拒"
            "（本调用不排队等待）。请先用 task action=status 查看那一次的进度与结局，"
            "等它结束后再调用一次即可——这是「本次没跑起来」，不是编排失败，"
            "不要因此判定目标不可行，也不要改写或放弃目标。"
        )

    def _workspace_busy_text(self, lease_path: Path, owner: str) -> str:
        """工作区侧的冲突：账本可能不是同一个，工作区是同一个。

        文案比索引侧多交代三件事，因为**说错会让模型走错方向**：

        1. 占用者**不在本会话的进度里**（不同 `state_path` / 另一个会话），
           `task action=status` 看不到它——绝不能像索引侧那样让模型去 status 里等它；
        2. 别把"绕过去"理解成"那我改在主会话里直接编辑这批文件"——那正是会互相踩的事；
        3. 冲突的代价要说清是**双向的验收失真**，而不是"文件锁被占了"这种工程细节。
        """
        workspace = lease_path.parent.parent
        detail = f"（占用者：{owner}）" if owner else ""
        return (
            f"已有编排正在运行：另一个会话的编排正占用工作区 {workspace}{detail}。"
            "同一个工作区同一时刻只允许一次编排——两次编排会同时改同一批文件，"
            "双方的验收都会失真（别人的改动可能让本次验收侥幸通过，并被写进可续跑的安全点；"
            "别人的半成品也可能让本次误判成「验收条件不可满足」）。"
            "本次并未启动任何编排，也没有改动工作区；现在立刻重试同样会被拒"
            "（本调用不排队等待）。注意：这次的占用者不在本会话的进度里——"
            "task action=status 只列出本会话 state_path 下的编排，看不到它，"
            "所以不要靠 status 判断「没有编排在跑」，也不要为了绕过它而在主会话里直接改"
            "同一批文件（那正是会互相踩的那件事）。等对方结束后再调用一次即可；"
            "只读操作不受影响。"
        )
