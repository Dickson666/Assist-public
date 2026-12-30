"""日志接口：注入式 sink + 内存环形缓冲 + JSONL 落盘。

宿主有三种接入方式，可任选或叠加：
1. `ServiceLogger(sink=callable)` —— 传入回调，实时收结构化记录；
2. `logger.recent(n)` —— 主动拉取最近的记录（不接回调也能用）；
3. JSONL 落盘 —— 事后分析 / 审计，格式对齐仓库既有 trace 日志。

记录里不存全文文本，只存长度与前缀，避免日志被长文本撑爆。
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40}

TEXT_PREVIEW_CHARS = 60

Sink = Callable[["LogRecord"], None]


@dataclass
class LogRecord:
    """一条结构化日志。宿主可依赖这些字段名做埋点。"""

    ts: float
    level: str
    event: str
    message: str
    job_id: str | None = None
    speaker: str | None = None
    language: str | None = None
    text_length: int | None = None
    text_preview: str | None = None
    duration_s: float | None = None
    audio_duration_s: float | None = None
    rtf: float | None = None
    queue_depth: int | None = None
    wait_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # 空字段不落盘，保持 JSONL 紧凑
        return {k: v for k, v in data.items() if v is not None and v != {}}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def preview_text(text: str, limit: int = TEXT_PREVIEW_CHARS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit] + "…"


class ServiceLogger:
    """线程安全的日志门面。"""

    def __init__(
        self,
        *,
        level: str = "INFO",
        jsonl_path: str | Path | None = None,
        ring_size: int = 500,
        echo_stderr: bool = True,
        sink: Sink | None = None,
    ) -> None:
        self.level = level.upper()
        self._threshold = LEVELS.get(self.level, 20)
        self._ring: deque[LogRecord] = deque(maxlen=ring_size)
        self._lock = threading.Lock()
        self._sink = sink
        self._echo = echo_stderr
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._handle: Any = None
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            # 追加模式，进程重启不覆盖历史
            self._handle = self._jsonl_path.open("a", encoding="utf-8")

    # ------------------------------------------------------------ 注入接口
    def set_sink(self, sink: Sink | None) -> None:
        """替换（或清除）宿主的回调 sink。"""
        with self._lock:
            self._sink = sink

    @property
    def jsonl_path(self) -> Path | None:
        return self._jsonl_path

    # ------------------------------------------------------------ 查询接口
    def recent(self, limit: int = 50, *, level: str | None = None, event: str | None = None) -> list[dict[str, Any]]:
        """最近日志（新→旧）。可按最低级别 / 事件名过滤。"""
        floor = LEVELS.get((level or "DEBUG").upper(), 0)
        with self._lock:
            items = list(self._ring)
        out = [
            r.to_dict()
            for r in reversed(items)
            if LEVELS.get(r.level, 0) >= floor and (event is None or r.event == event)
        ]
        return out[: max(0, limit)]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._ring)
        counts: dict[str, int] = {}
        for r in items:
            counts[r.level] = counts.get(r.level, 0) + 1
        return {
            "level": self.level,
            "jsonl_path": str(self._jsonl_path) if self._jsonl_path else None,
            "buffered": len(items),
            "capacity": self._ring.maxlen,
            "by_level": counts,
        }

    # ------------------------------------------------------------ 写入接口
    def log(self, level: str, event: str, message: str, **fields: Any) -> LogRecord:
        lvl = level.upper()
        record = LogRecord(ts=time.time(), level=lvl, event=event, message=message, **fields)
        if LEVELS.get(lvl, 20) < self._threshold:
            return record  # 低于阈值：既不落盘也不计入环形缓冲
        with self._lock:
            self._ring.append(record)
            handle = self._handle
            sink = self._sink
            if handle is not None:
                try:
                    handle.write(record.to_json() + "\n")
                    handle.flush()
                except OSError:
                    pass  # 日志写失败不能影响主流程
            if self._echo:
                stream = sys.stderr
                try:
                    stream.write(f"[tts:{lvl}] {event} {message}\n")
                    stream.flush()
                except (OSError, ValueError):
                    pass
        if sink is not None:
            try:
                sink(record)
            except Exception:  # noqa: BLE001  宿主回调异常不能影响服务
                pass
        return record

    def debug(self, event: str, message: str, **fields: Any) -> LogRecord:
        return self.log("DEBUG", event, message, **fields)

    def info(self, event: str, message: str, **fields: Any) -> LogRecord:
        return self.log("INFO", event, message, **fields)

    def warning(self, event: str, message: str, **fields: Any) -> LogRecord:
        return self.log("WARNING", event, message, **fields)

    def error(self, event: str, message: str, **fields: Any) -> LogRecord:
        return self.log("ERROR", event, message, **fields)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.close()
                finally:
                    self._handle = None


def null_logger() -> ServiceLogger:
    """静默 logger，用于测试。"""
    return ServiceLogger(level="ERROR", jsonl_path=None, echo_stderr=False, ring_size=10)
