"""可被任意宿主集成的 TTS 插件。

对外只暴露四类接口（宿主只需认识这四个）：

1. **配置文件**   —— `TtsPlugin.from_config_file() / from_env()` 构造，
                   `plugin.describe()` 查询当前生效配置与能力。
2. **启动接口**   —— `start()` / `stop()` / `warmup()` / `is_ready()` / `status()`，
                   管的是模型加载与释放，不是起进程。
3. **输入输出接口** —— 同步 `synthesize()` / `synthesize_bytes()`，
                   异步 `submit()` → `JobHandle`（返回 job id，宿主自己控制等待）。
4. **日志接口**   —— 构造时注入 `sink` 回调，或 `logs()/log_stats()` 主动拉取；
                   同时 JSONL 落盘。

并发模型：单卡串行队列。worker 线程一次只跑一个作业，队列有界，
超出上限立刻抛 `BusyError`（快速失败），不无限等待。
"""
from __future__ import annotations

import io
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .config import ServiceConfig, load_config
from .engine import TtsEngine
from .errors import (
    BusyError,
    JobCancelledError,
    JobTimeoutError,
    NotReadyError,
    SynthesisError,
    TtsError,
)
from .logging import ServiceLogger, Sink, preview_text

VERSION = "1.0.0"
PLUGIN_NAME = "qwen3-tts"

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._\-]+")

JobSink = Callable[["JobRecord"], None]


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class JobRecord:
    """一个生成作业的可查询记录。宿主可持久化这些字段做审计。"""

    job_id: str
    state: JobState
    speaker: str
    language: str
    text_length: int
    text_preview: str
    submitted_at: float
    started_at: float | None = None
    finished_at: float | None = None
    wait_s: float | None = None
    generate_s: float | None = None
    audio_path: str | None = None
    audio_paths: list[str] | None = None
    audio_seconds: float | None = None
    sample_rate: int | None = None
    rtf: float | None = None
    error: str | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state.value,
            "speaker": self.speaker,
            "language": self.language,
            "text_length": self.text_length,
            "text_preview": self.text_preview,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "wait_s": self.wait_s,
            "generate_s": self.generate_s,
            "audio_path": self.audio_path,
            "audio_paths": self.audio_paths,
            "audio_seconds": self.audio_seconds,
            "sample_rate": self.sample_rate,
            "rtf": self.rtf,
            "error": self.error,
            "error_type": self.error_type,
        }


@dataclass
class _Pending:
    """队列内部条目。"""

    record: JobRecord
    text: str
    speaker: str
    language: str
    instruct: str | None
    max_new_tokens: int | None
    out_path: Path | None
    want_bytes: bool
    texts: tuple[str, ...] = ()
    event: threading.Event = field(default_factory=threading.Event)
    audio: bytes | None = None
    audios: list[bytes] | None = None

    @property
    def is_batch(self) -> bool:
        return len(self.texts) > 1


class JobHandle:
    """异步提交的句柄。`wait()` 阻塞等待，`poll()` 不阻塞。"""

    def __init__(self, plugin: "TtsPlugin", pending: _Pending) -> None:
        self._plugin = plugin
        self._pending = pending

    @property
    def job_id(self) -> str:
        return self._pending.record.job_id

    @property
    def state(self) -> JobState:
        return self._pending.record.state

    def poll(self) -> JobRecord | None:
        """已完成返回记录，未完成返回 None（不阻塞）。"""
        if not self._pending.event.is_set():
            return None
        return self._pending.record

    def wait(self, timeout: float | None = None) -> JobRecord:
        """阻塞等待完成。失败/取消/超时都会抛对应异常。"""
        deadline = timeout
        if deadline is None:
            deadline = self._plugin.config.queue.wait_timeout_s or None
        ok = self._pending.event.wait(deadline) if deadline else self._pending.event.wait()
        if not ok:
            raise JobTimeoutError(
                f"作业 {self.job_id} 等待超时（>{deadline}s），当前状态 {self.state.value}"
            )
        rec = self._pending.record
        if rec.state is JobState.FAILED:
            raise self._plugin.error_for(rec)
        if rec.state is JobState.CANCELLED:
            raise JobCancelledError(f"作业 {self.job_id} 已取消")
        return rec

    def result(self, timeout: float | None = None) -> dict[str, Any]:
        rec = self.wait(timeout)
        out: dict[str, Any] = {"job": rec.to_dict()}
        audio = self.audio_bytes()
        if audio is not None:
            out["audio_bytes"] = audio
        return out

    def audio_bytes(self) -> bytes | None:
        """仅当提交时用 synthesize_bytes 语义（不落盘）才有值。"""
        return self._pending.audio

    def audio_bytes_list(self) -> list[bytes] | None:
        """批量提交（`submit_batch`）时的音频字节列表。"""
        return self._pending.audios

    @property
    def batch_size(self) -> int:
        return len(self._pending.texts)

    def cancel(self) -> bool:
        return self._plugin.cancel(self.job_id)


class TtsPlugin:
    """TTS 插件主体。

    最小用法::

        plugin = TtsPlugin.from_config_file("config/service.json")
        plugin.start()
        path = plugin.synthesize("你好，世界")
        plugin.stop()

    宿主注入日志回调::

        plugin = TtsPlugin(log_sink=lambda rec: my_logger.info(rec.to_dict()))
    """

    name = PLUGIN_NAME
    version = VERSION

    def __init__(
        self,
        config: ServiceConfig | None = None,
        *,
        base_dir: str | Path | None = None,
        log_sink: Sink | None = None,
        job_sink: JobSink | None = None,
        logger: ServiceLogger | None = None,
    ) -> None:
        if config is None:
            config, detected_base = load_config(base_dir=base_dir)
            base = detected_base
        else:
            base = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
        self.config = config
        self.base_dir = Path(base).resolve()

        self.logger = logger or ServiceLogger(
            level=config.logging.level,
            jsonl_path=config.jsonl_path(self.base_dir),
            ring_size=config.logging.ring_size,
            echo_stderr=config.logging.echo_stderr,
            sink=log_sink,
        )
        if logger is not None and log_sink is not None:
            self.logger.set_sink(log_sink)

        self.engine = TtsEngine(config, self.base_dir, self.logger)
        self._job_sink = job_sink

        self._lock = threading.RLock()
        self._queue: list[_Pending] = []
        self._current: _Pending | None = None
        self._jobs: dict[str, _Pending] = {}
        self._history: dict[str, JobRecord] = {}
        self._streams: dict[str, Any] = {}
        self._wake = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._stopping = False
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._rejected = 0

    # ================================================== 1) 配置文件接口
    @classmethod
    def from_config_file(
        cls,
        path: str | Path | None = None,
        **kwargs: Any,
    ) -> "TtsPlugin":
        config, base = load_config(path)
        return cls(config, base_dir=base, **kwargs)

    @classmethod
    def from_env(cls, **kwargs: Any) -> "TtsPlugin":
        """不读配置文件，仅用默认值 + `TTS_*` 环境变量。"""
        config, base = load_config(path=None, env=None)
        return cls(config, base_dir=base, **kwargs)

    def describe(self) -> dict[str, Any]:
        """供宿主查询：插件标识、四类接口、当前配置、能力。"""
        caps = self.engine.capabilities
        return {
            "name": self.name,
            "version": self.version,
            "backend": self.engine.backend.name,
            "interfaces": {
                "config": ["describe", "reload_config"],
                "lifecycle": ["start", "stop", "warmup", "is_ready", "status"],
                "io": [
                    "synthesize",
                    "synthesize_bytes",
                    "synthesize_batch",
                    "batch_bytes",
                    "submit",
                    "submit_batch",
                    "wait",
                    "poll",
                    "cancel",
                    "job",
                    "jobs",
                ],
                "streaming": [
                    "open_stream",
                    "feed_text",
                    "feed_sentences",
                    "pop_chunks",
                    "next_chunk",
                    "chunks",
                    "flush_text",
                    "close",
                    "streams",
                ],
                "logging": ["logs", "log_stats", "set_log_sink"],
            },
            "config": self.config.to_dict(),
            "config_sources": list(self.config.source_files),
            "base_dir": str(self.base_dir),
            "capabilities": {
                "speakers": self.engine.speakers,
                "languages": self.engine.languages,
                # 由后端自述（换后端时不再硬编码，宿主可据此做功能开关）
                "supports_instruct": caps.supports_instruct,
                "supports_voice_clone": caps.supports_voice_clone,
                "native_batch": caps.native_batch,
                "max_text_chars": self.config.generation.max_text_chars,
                "notes": caps.notes,
            },
            "concurrency": {
                "model": "single-worker-serial-queue",
                "max_queue_depth": self.config.queue.max_depth,
                "wait_timeout_s": self.config.queue.wait_timeout_s,
            },
            "streaming": {
                "enabled": True,
                "min_batch": self.config.streaming.min_batch,
                "max_batch": self.config.streaming.max_batch,
                "first_batch_delay_s": self.config.streaming.first_batch_delay_s,
                "active_sessions": len(self.streams()),
                "note": "流式与整句模式共用同一 engine 锁，不会并发抢显存",
            },
        }

    def reload_config(self, path: str | Path | None = None) -> dict[str, Any]:
        """重新加载配置。模型相关字段变更需要 stop() 后 start() 才生效。"""
        new_config, base = load_config(path)
        self.config = new_config
        self.base_dir = Path(base).resolve()
        self.engine.config = new_config
        self.engine.base_dir = self.base_dir
        self.logger.info("config.reloaded", "配置已重新加载", extra={"sources": new_config.source_files})
        return self.describe()

    # ================================================== 2) 启动接口
    def start(self, warmup: bool = False) -> dict[str, Any]:
        """加载模型并使服务可接受请求。幂等。"""
        status = self.engine.start(warmup=warmup)
        with self._lock:
            self._stopping = False
            self._ensure_worker_locked()
        self.logger.info("service.started", "服务已启动")
        return status

    def stop(self, *, drain: bool = False, timeout: float = 30.0) -> None:
        """停止服务并释放显存。

        `drain=True` 时先等在队列里的作业跑完（最多等 `timeout` 秒）；
        超时后仍未开始执行的作业会被取消。worker 会自动把已排队的作业做完再退出。
        """
        with self._lock:
            self._stopping = True
            self._wake.notify_all()
            if drain:
                deadline = time.time() + timeout
                while (self._queue or self._current is not None) and time.time() < deadline:
                    self._wake.wait(0.2)
            pending = list(self._queue)
            self._queue.clear()
            for item in pending:
                item.record.state = JobState.CANCELLED
                item.record.error = "服务停止，作业被取消"
                item.record.error_type = JobCancelledError.__name__
                item.record.finished_at = time.time()
                item.event.set()
                self._archive_locked(item.record)
            self._wake.notify_all()
        if pending:
            self.logger.warning(
                "service.drain_cancelled", f"停止时有 {len(pending)} 个排队作业被取消"
            )
        # 先收尾流式会话（它们与整句队列共用同一个 engine 锁）
        self.close_all_streams(timeout=timeout if drain else 5.0)
        self.engine.stop()
        self.logger.info("service.stopped", "服务已停止")

    def warmup(self) -> dict[str, Any]:
        return self.engine.warmup()

    def is_ready(self) -> bool:
        with self._lock:
            return self.engine.is_loaded and not self._stopping

    def start_if_needed(self, warmup: bool = False) -> dict[str, Any]:
        """懒加载：未启动则启动，已启动直接返回状态。"""
        if self.engine.is_loaded:
            return self.status()
        return self.start(warmup=warmup)

    def status(self) -> dict[str, Any]:
        base = self.engine.status()
        with self._lock:
            queued = len(self._queue)
            running = 1 if self._current is not None else 0
            counters = {
                "submitted": self._submitted,
                "completed": self._completed,
                "failed": self._failed,
                "rejected_busy": self._rejected,
            }
        return {
            "name": self.name,
            "version": self.version,
            "ready": self.is_ready(),
            "stopping": self._stopping,
            "queue_depth": queued,
            "in_flight": running,
            "queue_capacity": self.config.queue.max_depth,
            "counters": counters,
            **base,
        }

    # ================================================== 3) 输入输出接口
    def synthesize(
        self,
        text: str,
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
        out_path: str | Path | None = None,
    ) -> str:
        """同步：文本 → wav 文件路径。返回落盘的绝对路径。

        所有请求都经过串行队列，因此本方法既是同步语义、又不会打乱排队顺序。
        """
        handle = self._enqueue(
            text,
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=out_path,
            want_bytes=False,
        )
        record = handle.wait()
        assert record.audio_path is not None
        return record.audio_path

    def synthesize_bytes(
        self,
        text: str,
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
    ) -> bytes:
        """同步：文本 → WAV 字节流（宿主直接拿数据，不落盘）。"""
        handle = self._enqueue(
            text,
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=None,
            want_bytes=True,
        )
        record = handle.wait()
        audio = handle.audio_bytes()
        if audio is None:  # pragma: no cover - 状态机保证不会发生
            raise SynthesisError(f"作业 {record.job_id} 完成但没有音频数据")
        return audio

    def submit(
        self,
        text: str,
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
        out_path: str | Path | None = None,
    ) -> JobHandle:
        """异步：提交作业，立即返回句柄（不阻塞）。"""
        return self._enqueue(
            text,
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=out_path,
            want_bytes=False,
        )

    def synthesize_batch(
        self,
        texts: list[str],
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
        out_path: str | Path | None = None,
    ) -> list[str]:
        """同步批量：多条文本一次模型调用生成，返回落盘路径列表。

        实测吞吐：同一调用内 16 条，RTF 从 5.73 降到 0.69。
        """
        handle = self._enqueue_texts(
            list(texts),
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=out_path,
            want_bytes=False,
        )
        record = handle.wait()
        return list(record.audio_paths or ([record.audio_path] if record.audio_path else []))

    def batch_bytes(
        self,
        texts: list[str],
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
    ) -> list[bytes]:
        """同步批量：多条文本 → WAV 字节列表（不落盘）。"""
        handle = self._enqueue_texts(
            list(texts),
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=None,
            want_bytes=True,
        )
        handle.wait()
        audios = handle.audio_bytes_list()
        if not audios:  # pragma: no cover
            raise SynthesisError(f"作业 {handle.job_id} 完成但没有音频数据")
        return audios

    def submit_batch(
        self,
        texts: list[str],
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
        out_path: str | Path | None = None,
    ) -> JobHandle:
        """异步批量：提交后立即返回句柄。"""
        return self._enqueue_texts(
            list(texts),
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=out_path,
            want_bytes=False,
        )

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        pending = self._lookup(job_id)
        if pending is None:
            rec = self._history.get(job_id)
            if rec is None:
                raise SynthesisError(f"未知作业 id: {job_id}")
            if rec.state is JobState.FAILED:
                raise self.error_for(rec)
            if rec.state is JobState.CANCELLED:
                raise JobCancelledError(f"作业 {job_id} 已取消")
            return rec
        return JobHandle(self, pending).wait(timeout)

    def poll(self, job_id: str) -> JobRecord | None:
        """非阻塞查询：已完成返回记录，否则 None。"""
        pending = self._lookup(job_id)
        if pending is None:
            rec = self._history.get(job_id)
            return rec if rec is not None else None
        return JobHandle(self, pending).poll()

    def job(self, job_id: str) -> JobRecord | None:
        """查询作业记录（含已完成的历史）。"""
        return self.job_record(job_id)

    def jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        """最近的作业列表（新→旧），含已完成的历史记录。"""
        with self._lock:
            merged: dict[str, JobRecord] = {r.job_id: r for r in self._history.values()}
            for pending in self._jobs.values():
                merged[pending.record.job_id] = pending.record
            if self._current is not None:
                merged[self._current.record.job_id] = self._current.record
        ordered = sorted(merged.values(), key=lambda r: r.submitted_at, reverse=True)
        return [r.to_dict() for r in ordered[: max(0, limit)]]

    def cancel(self, job_id: str) -> bool:
        """取消排队中的作业。已在生成的作业无法中断（GPU 生成不可抢占）。"""
        with self._lock:
            for i, item in enumerate(self._queue):
                if item.record.job_id == job_id:
                    self._queue.pop(i)
                    item.record.state = JobState.CANCELLED
                    item.record.error = "作业在排队时被取消"
                    item.record.error_type = JobCancelledError.__name__
                    item.record.finished_at = time.time()
                    item.event.set()
                    self._archive_locked(item.record)
                    self._wake.notify_all()
                    self.logger.info("job.cancelled", f"作业 {job_id} 已取消", job_id=job_id)
                    return True
            if self._current is not None and self._current.record.job_id == job_id:
                self.logger.warning(
                    "job.cancel_rejected", f"作业 {job_id} 正在生成，无法取消", job_id=job_id
                )
                return False
        return False

    # ================================================== 流式模式（新增）
    def open_stream(
        self,
        *,
        speaker: str | None = None,
        language: str | None = None,
        max_new_tokens: int | None = None,
        on_audio: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        config: Any = None,
    ) -> "StreamSession":
        """开一个流式会话（把 TTS 当作 LLM 的流式下游）。

        这是**新增的独立模式**，整句接口 `synthesize()` / `submit()` 等行为不变。

        用法::

            session = plugin.open_stream(on_audio=play)
            for delta in llm_deltas:
                session.feed_text(delta)
            session.close()

        参数 `config` 可传 `StreamConfig` 覆盖配置里的 `streaming` 段。
        """
        from .streaming import StreamConfig, StreamSession

        if not self.is_ready():
            raise NotReadyError("服务未就绪：请先调用 start()")
        sc = self.config.streaming
        stream_config = config or StreamConfig(
            min_batch=sc.min_batch,
            max_batch=sc.max_batch,
            first_batch_delay_s=sc.first_batch_delay_s,
            weak_split_min_chars=sc.weak_split_min_chars,
            merge_below_chars=sc.merge_below_chars,
            hard_max_chars=sc.hard_max_chars,
            chunk_queue_size=sc.chunk_queue_size,
            max_len_ratio=sc.max_len_ratio,
        )
        session = StreamSession(
            self,
            config=stream_config,
            speaker=speaker,
            language=language,
            max_new_tokens=max_new_tokens,
            on_audio=on_audio,
            on_error=on_error,
        )
        with self._lock:
            self._streams[session.session_id] = session
        self.logger.info(
            "stream.opened",
            f"流式会话 {session.session_id} 已开启"
            f"（min_batch={stream_config.min_batch}, max_batch={stream_config.max_batch}）",
            extra={"session_id": session.session_id},
        )
        return session

    def streams(self) -> list[dict[str, Any]]:
        """列出当前活跃的流式会话。"""
        with self._lock:
            sessions = list(self._streams.values())
        out = []
        for s in sessions:
            st = s.status()
            if st["closed"]:
                with self._lock:
                    self._streams.pop(s.session_id, None)
                continue
            out.append(st)
        return out

    def close_all_streams(self, timeout: float | None = 600.0) -> None:
        """关闭全部流式会话（stop() 会调用它）。"""
        with self._lock:
            sessions = list(self._streams.values())
        for s in sessions:
            try:
                s.close(timeout=timeout)
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._streams.clear()

    # ================================================== 4) 日志接口
    def logs(self, limit: int = 50, *, level: str | None = None, event: str | None = None) -> list[dict[str, Any]]:
        return self.logger.recent(limit, level=level, event=event)

    def log_stats(self) -> dict[str, Any]:
        return self.logger.stats()

    def set_log_sink(self, sink: Sink | None) -> None:
        self.logger.set_sink(sink)

    def set_job_sink(self, sink: JobSink | None) -> None:
        """作业完成回调（含成功与失败）。"""
        self._job_sink = sink

    def error_for(self, record: JobRecord) -> TtsError:
        """把失败的作业记录还原成异常对象（供 JobHandle.wait 抛出）。"""
        message = record.error or "未知错误"
        name = record.error_type or ""
        if name == JobTimeoutError.__name__:
            return JobTimeoutError(message)
        if name == JobCancelledError.__name__:
            return JobCancelledError(message)
        if name == BusyError.__name__:
            return BusyError(message)
        if name == NotReadyError.__name__:
            return NotReadyError(message)
        return SynthesisError(message)

    # ================================================== 内部实现
    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_worker, name="tts-worker", daemon=True)
        self._worker.start()

    def _lookup(self, job_id: str) -> _Pending | None:
        """找到仍在队列中或正在运行的作业条目。"""
        with self._lock:
            pending = self._jobs.get(job_id)
            if pending is not None:
                return pending
            if self._current is not None and self._current.record.job_id == job_id:
                return self._current
            return None

    def job_record(self, job_id: str) -> JobRecord | None:
        """查询作业记录：在队列中返回实时记录，已完成返回归档记录。"""
        pending = self._lookup(job_id)
        if pending is not None:
            return pending.record
        return self._history.get(job_id)

    def _enqueue(
        self,
        text: str,
        *,
        speaker: str | None,
        language: str | None,
        instruct: str | None,
        max_new_tokens: int | None,
        out_path: str | Path | None,
        want_bytes: bool,
    ) -> JobHandle:
        return self._enqueue_texts(
            [text],
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=out_path,
            want_bytes=want_bytes,
        )

    def _enqueue_texts(
        self,
        texts: list[str],
        *,
        speaker: str | None,
        language: str | None,
        instruct: str | None,
        max_new_tokens: int | None,
        out_path: str | Path | None,
        want_bytes: bool,
    ) -> JobHandle:
        cleaned = [(t or "").strip() for t in texts]
        if not cleaned:
            raise SynthesisError("文本为空，拒绝生成")
        if any(not t for t in cleaned):
            raise SynthesisError("存在空条目，拒绝生成")
        limit = self.config.generation.max_text_chars
        for t in cleaned:
            if limit and len(t) > limit:
                raise SynthesisError(
                    f"文本过长：{len(t)} 字符 > 上限 {limit}（generation.max_text_chars）"
                )
        if not self.is_ready():
            raise NotReadyError("服务未就绪：请先调用 start()")

        gen = self.config.generation
        spk = (speaker or gen.speaker).lower()
        allowed = [s.lower() for s in gen.allowed_speakers] or self.engine.speakers
        if allowed and spk not in allowed:
            raise SynthesisError(f"未知音色 {spk!r}；可用音色: {', '.join(sorted(allowed))}")
        lang = language or gen.language

        joined = " ".join(cleaned)
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(
            job_id=job_id,
            state=JobState.QUEUED,
            speaker=spk,
            language=str(lang),
            text_length=len(joined),
            text_preview=preview_text(joined),
            submitted_at=time.time(),
        )
        pending = _Pending(
            record=record,
            text=cleaned[0],
            texts=tuple(cleaned),
            speaker=spk,
            language=str(lang),
            instruct=instruct,
            max_new_tokens=max_new_tokens,
            out_path=self._resolve_out_path(out_path, job_id, spk) if not want_bytes else None,
            want_bytes=want_bytes,
        )

        with self._lock:
            if self._stopping:
                raise NotReadyError("服务正在停止，拒绝新请求")
            if len(self._queue) >= self.config.queue.max_depth:
                self._rejected += 1
                depth = len(self._queue)
                self.logger.warning(
                    "queue.full",
                    f"队列已满（{depth}/{self.config.queue.max_depth}），拒绝作业",
                    queue_depth=depth,
                    text_length=len(joined),
                )
                raise BusyError(
                    f"服务繁忙：队列已满（{depth}/{self.config.queue.max_depth}），请稍后重试",
                    queued=depth,
                    max_depth=self.config.queue.max_depth,
                )
            self._queue.append(pending)
            self._jobs[job_id] = pending
            self._submitted += 1
            depth = len(self._queue)
            self._ensure_worker_locked()
            self._wake.notify_all()

        self.logger.info(
            "job.queued",
            f"作业入队 {job_id}（{len(cleaned)} 条，队列深度 {depth}）",
            job_id=job_id,
            speaker=spk,
            language=str(lang),
            text_length=len(joined),
            text_preview=preview_text(joined),
            queue_depth=depth,
            extra={"batch_size": len(cleaned)},
        )
        return JobHandle(self, pending)

    def _resolve_out_path(self, out_path: str | Path | None, job_id: str, speaker: str) -> Path:
        out_dir = self.config.output_dir(self.base_dir)
        if out_path is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            name = self.config.audio.filename_template.format(
                job_id=job_id, speaker=speaker, timestamp=stamp
            )
            name = _UNSAFE_FILENAME.sub("-", name)
            if not name.lower().endswith(".wav"):
                name += ".wav"
            return (out_dir / name).resolve()
        candidate = Path(out_path)
        if not candidate.is_absolute():
            candidate = out_dir / candidate
        return candidate.resolve()

    def _run_worker(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._wake.wait(0.5)
                # 停止时先把已排队的作业做完再退出；队列真的空了才结束
                if self._stopping and not self._queue:
                    return
                pending = self._queue.pop(0)
                pending.record.state = JobState.RUNNING
                pending.record.started_at = time.time()
                pending.record.wait_s = round(
                    pending.record.started_at - pending.record.submitted_at, 3
                )
                self._current = pending
            try:
                self._execute(pending)
            except Exception as exc:  # noqa: BLE001  兜底：worker 绝不能死
                self._fail(pending, exc)
            finally:
                with self._lock:
                    self._current = None
                    self._archive_locked(pending.record)
                    if pending.record.job_id in self._jobs:
                        del self._jobs[pending.record.job_id]
                    self._wake.notify_all()
                if self._job_sink is not None:
                    try:
                        self._job_sink(pending.record)
                    except Exception:  # noqa: BLE001
                        pass

    def _execute(self, pending: _Pending) -> None:
        rec = pending.record
        try:
            results = self.engine.synthesize_batch(
                list(pending.texts),
                speaker=pending.speaker,
                language=pending.language,
                instruct=pending.instruct,
                max_new_tokens=pending.max_new_tokens,
            )
            first_sr = results[0][1] if results else 0
            rec.sample_rate = first_sr
            total_samples = sum(len(w) for w, _ in results)
            rec.audio_seconds = round(total_samples / float(first_sr), 3) if first_sr else None

            if pending.want_bytes:
                pending.audios = [self._to_wav_bytes(w, sr) for w, sr in results]
                pending.audio = pending.audios[0] if pending.audios else None
            else:
                assert pending.out_path is not None
                paths = self._write_batch(pending.out_path, results)
                pending.audios = None
                rec.audio_path = str(paths[0])
                rec.audio_paths = [str(p) for p in paths]

            rec.finished_at = time.time()
            rec.generate_s = round(rec.finished_at - (rec.started_at or rec.finished_at), 3)
            if rec.audio_seconds:
                rec.rtf = round(rec.generate_s / rec.audio_seconds, 2)
            rec.state = JobState.DONE
            with self._lock:
                self._completed += 1
            bs = len(pending.texts)
            self.logger.info(
                "job.done",
                f"作业 {rec.job_id} 完成（{bs} 条 / {rec.audio_seconds}s 音频，"
                f"耗时 {rec.generate_s}s）",
                job_id=rec.job_id,
                speaker=rec.speaker,
                language=rec.language,
                text_length=rec.text_length,
                duration_s=rec.generate_s,
                audio_duration_s=rec.audio_seconds,
                rtf=rec.rtf,
                wait_s=rec.wait_s,
                extra={
                    "audio_path": rec.audio_path,
                    "bytes_only": pending.want_bytes,
                    "batch_size": bs,
                },
            )
        except TtsError as exc:
            self._fail(pending, exc)
        except Exception as exc:  # noqa: BLE001
            self._fail(pending, exc)
        finally:
            pending.event.set()

    def _write_batch(self, first_path: Path, results: list[tuple[Any, int]]) -> list[Path]:
        """批量结果落盘。多条时按 `名字-1.wav`、`名字-2.wav` 编号。"""
        out: list[Path] = []
        if len(results) == 1:
            first_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_wav(first_path, results[0][0], results[0][1])
            return [first_path]
        stem = first_path.stem
        for i, (waveform, sr) in enumerate(results, start=1):
            p = first_path.with_name(f"{stem}-{i}{first_path.suffix or '.wav'}")
            p.parent.mkdir(parents=True, exist_ok=True)
            self._write_wav(p, waveform, sr)
            out.append(p)
        return out

    def _fail(self, pending: _Pending, exc: Exception) -> None:
        rec = pending.record
        rec.state = JobState.FAILED
        rec.error = str(exc)
        rec.error_type = type(exc).__name__
        rec.finished_at = time.time()
        with self._lock:
            self._failed += 1
        self.logger.error(
            "job.failed",
            f"作业 {rec.job_id} 失败: {type(exc).__name__}: {exc}",
            job_id=rec.job_id,
            speaker=rec.speaker,
            text_length=rec.text_length,
            extra={"error_type": rec.error_type},
        )
        pending.event.set()

    def _archive_locked(self, rec: JobRecord) -> None:
        self._history[rec.job_id] = rec
        limit = self.config.queue.history_size
        while len(self._history) > limit:
            oldest = next(iter(self._history))
            if oldest == rec.job_id and len(self._history) > 1:
                oldest = next(k for k in self._history if k != rec.job_id)
            self._history.pop(oldest, None)

    @staticmethod
    def _to_wav_bytes(waveform: Any, sample_rate: int) -> bytes:
        import soundfile as sf

        buffer = io.BytesIO()
        sf.write(buffer, waveform, sample_rate, format="WAV")
        return buffer.getvalue()

    @staticmethod
    def _write_wav(path: Path, waveform: Any, sample_rate: int) -> None:
        import soundfile as sf

        sf.write(str(path), waveform, sample_rate)

    # ================================================== 上下文管理
    def __enter__(self) -> "TtsPlugin":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()
