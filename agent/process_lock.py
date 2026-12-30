"""跨进程文件锁原语：``ProcessFileLock`` + ``LockBusyError``。

2026-10 从 ``agent/task_state.py`` 按职责拆出（纯移动、行为不变）：OS 级文件
锁是**通用原语**（零 task 依赖），真正的"锁哪些文件"（编排槽位 / 本次编排 /
工作区租约——即三层锁）由 ``agent/task_slots.py`` 的策略层决定、
``agent/task_service.py`` 装配。原共同归属的论据是"锁文件路径由 state_path
派生"，但那套推导在服务层，不在状态存储层——拆开后层次反而成立
（原语 → 槽位策略 → 服务装配）。

**为什么不自己写"锁文件 + pid + 时间戳"的陈旧判定**：一次编排要跑几分钟
到几十分钟，时间戳阈值小会把**正常在跑**的编排误判成陈旧（放第二个进来，
重新引入冲突），阈值大又会让崩溃后的另一个会话干等；而"持有者进程还在不在"
这件事内核本来就知道，文件锁不需要心跳、也不需要任何阈值。

**同进程不同实例也会互斥**（POSIX 的 flock 按 open file description 计，
Windows 的字节范围锁按句柄计）——这一点正是需要的：``/task`` 入口与
``task`` 工具**各自 new 一个** ``TaskOrchestrationService``，服务层那把
``_busy_reason`` 标志拦不住它们。

语义：

- 同一实例重复 ``acquire()`` 视为**重入**（计数），但**另一个线程**持有时
  算冲突；
- 无锁原语（``LOCK_PRIMITIVE_AVAILABLE`` 为假）、或锁文件根本建不出来
  （目录只读 / 权限不足）时**降级为"不互斥"**（``degraded=True``），只保留
  调用方自己的进程内互斥。口径与"落盘失败不打断编排"一致：不能因为锁文件
  写不了，就让用户连编排都跑不起来；
- ``owner_description()`` 读的是锁文件里记录的持有者（采集失败返回空串，
  不抛异常）；
- 锁文件与被保护的账本同目录（分片列目录只 glob ``*.json``，``.lock``
  后缀不会被误当分片）；**释放后保留**，不删除——删掉别人正持有的锁文件
  会静默破坏互斥。

锁文件布局：**0 偏移的那 1 字节是锁字节**，持有者信息从 ``_OWNER_INFO_OFFSET``
往后写。两个区域必须分开，原因是 Windows 的字节范围锁是**强制**的（别的进程
读写被锁字节会 EACCES）：把信息写在被锁的那一字节上，"谁占着槽位"就永远读
不出来。**也不能锁到 EOF 之外**（``msvcrt.locking`` 会直接 EACCES），所以锁
字节取 0 偏移、并保证文件在加锁前至少 1 字节长。

硬边界：仅标准库（os / socket / threading / json / fcntl 或 msvcrt）；无
``agent.*`` 依赖。
"""

from __future__ import annotations

import json
import os
import socket
import threading
from datetime import datetime, timezone
from pathlib import Path

try:  # POSIX 文件锁（进程退出 / 崩溃由内核自动释放）
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:  # Windows 字节范围锁（同上，句柄关闭即释放）
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

__all__ = [
    "LOCK_PRIMITIVE_AVAILABLE",
    "LockBusyError",
    "ProcessFileLock",
]

# 是否有可用的跨进程锁原语。两者皆无时 `ProcessFileLock` 降级为"不互斥"
# （`degraded=True`）——不能因为文件系统不支持加锁就让编排彻底不可用。
LOCK_PRIMITIVE_AVAILABLE = fcntl is not None or msvcrt is not None

# 锁字节与持有者信息区各占其位（理由见模块 docstring 的布局段）。
_LOCK_BYTE_OFFSET = 0
_OWNER_INFO_OFFSET = 8


def _now() -> str:
    """当前 UTC 时间（ISO 8601，人读 + 可比较 + 字典序即时间序）。"""
    return datetime.now(timezone.utc).isoformat()


class LockBusyError(RuntimeError):
    """锁已被占用（另一进程 / 同进程的另一实例正在持有）。"""


class ProcessFileLock:
    """跨进程互斥锁：OS 级文件锁，持锁进程退出（含崩溃 / 被 kill）由内核自动释放。

    语义总览见模块 docstring；这里只保留接口与实现细节。
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.degraded = False
        self._fd: int | None = None
        self._depth = 0
        self._owner_thread: int | None = None

    # ---- 加锁 / 解锁 -----------------------------------------------------

    def acquire(self, *, note: str = "") -> None:
        """非阻塞加锁；被占用时抛 `LockBusyError`（不等待——编排要跑很久，干等没有意义）。

        ``note`` 是**给被挡住那一方看的**补充说明（写进锁文件，由 `owner_description()`
        读出）。它的用途是让"已有编排正在运行"这句失败文案能说清**是谁、在做什么**——
        尤其是工作区租约：占用者可能属于另一个会话 / 另一份 `state_path`，那边的进度
        本会话根本查不到，只能靠这里留下的信息，否则被挡的一方只能看到"有人在跑"。
        """
        current = threading.get_ident()
        if self._depth:
            if self._owner_thread == current:
                self._depth += 1
                return
            raise LockBusyError(f"锁 {self.path} 已被本进程的另一个线程持有。")
        if not LOCK_PRIMITIVE_AVAILABLE:  # 降级：只留调用方的进程内互斥
            self.degraded = True
            self._depth = 1
            self._owner_thread = current
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR)
        except OSError:
            # 锁文件建不出来：同样降级（见模块 docstring——不因锁坏掉就阻断编排）。
            self.degraded = True
            self._depth = 1
            self._owner_thread = current
            return
        try:
            self._ensure_lock_byte(fd)
            self._lock_fd(fd)
        except OSError as error:
            os.close(fd)
            raise LockBusyError(f"锁 {self.path} 已被占用：{error}") from error
        self._fd = fd
        self._depth = 1
        self._owner_thread = current
        self._write_owner_info(fd, note)

    def release(self) -> None:
        """释放（可重入计数递减）。**不校验线程**：后台编排由工作线程负责释放。"""
        if not self._depth:
            return
        self._depth -= 1
        if self._depth:
            return
        fd, self._fd = self._fd, None
        self._owner_thread = None
        if fd is None:  # 降级路径：没真加过锁
            return
        try:
            self._unlock_fd(fd)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "ProcessFileLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> bool:
        self.release()
        return False

    # ---- 诊断 -----------------------------------------------------------

    def owner_description(self) -> str:
        """持有者描述（"另一个会话在跑"的文案要能说清是谁占着）。读不到返回空串。"""
        try:
            with open(self.path, "rb") as handle:
                # 从信息偏移读起：0 偏移是（可能被别人强制锁住的）锁字节，不能碰它。
                handle.seek(_OWNER_INFO_OFFSET)
                raw = handle.read()
            payload = json.loads(raw.decode("utf-8", "replace"))
        except (OSError, ValueError):
            return ""
        if not isinstance(payload, dict) or not payload.get("pid"):
            return ""
        host = str(payload.get("host") or "")
        since = str(payload.get("since") or "")
        parts = [f"{host} 进程 {payload['pid']}" if host else f"进程 {payload['pid']}"]
        if since:
            parts.append(f"自 {since} 起")
        text = "，".join(parts)
        note = str(payload.get("note") or "")
        return f"{text}；{note}" if note else text

    # ---- 平台差异 -------------------------------------------------------

    def _ensure_lock_byte(self, fd: int) -> None:
        """保证文件至少有 1 字节（0 字节文件无法在 0 偏移加锁）。

        只有文件为空时才写这 1 个字节；而"有人在锁它"就意味着文件已经非空，所以这一步
        不会去写别人锁住的范围。
        """
        if os.fstat(fd).st_size == 0:
            os.lseek(fd, _LOCK_BYTE_OFFSET, os.SEEK_SET)
            os.write(fd, b" ")

    def _lock_fd(self, fd: int) -> None:
        os.lseek(fd, _LOCK_BYTE_OFFSET, os.SEEK_SET)
        if msvcrt is not None:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_fd(self, fd: int) -> None:
        os.lseek(fd, _LOCK_BYTE_OFFSET, os.SEEK_SET)
        if msvcrt is not None:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            return
        fcntl.flock(fd, fcntl.LOCK_UN)

    def _write_owner_info(self, fd: int, note: str = "") -> None:
        """把持有者信息写进锁文件（纯诊断，两步各自尽力而为，失败不影响互斥本身）。"""
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "thread": self._owner_thread,
                "since": _now(),
                "note": note,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        try:  # 先截到信息区起点，避免上一次持有者更长的信息留下尾巴
            os.lseek(fd, _OWNER_INFO_OFFSET, os.SEEK_SET)
            os.ftruncate(fd, _OWNER_INFO_OFFSET)
        except OSError:
            pass
        try:
            os.lseek(fd, _OWNER_INFO_OFFSET, os.SEEK_SET)
            os.write(fd, payload)
        except OSError:
            pass
