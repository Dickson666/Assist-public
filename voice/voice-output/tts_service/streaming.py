"""流式模式：把 TTS 当作 LLM 的流式下游。

**与整句模式的关系**：这是**新增的独立模式**，`synthesize()` / `synthesize_bytes()` /
`submit()` 等原有整句接口完全不变。流式模式只是多了一条路径。

**为什么需要它**（实测依据见早期实测记录）：

- 单个 utterance 的 RTF ≈ 5，无法流式追上播放；
- 但**多条文本合批**后 RTF 可降到 0.69（batch=16，混合长度实测）；
- 上游 LLM 本来就是逐句输出的，句子边界天然存在，切分不需要"硬切"。

所以正确形态是：LLM 每吐出一个完整句 → `feed_text()` → 会话按批合成 →
`on_audio` 回调 / `pop_chunks()` 拿到音频块 → 边播边备。

典型用法::

    session = plugin.open_stream(on_audio=play_chunk)
    try:
        for delta in llm_stream:          # 上游流式 token
            session.feed_text(delta)
    finally:
        session.close()                   # 自动 flush 剩余文本并等生成完
"""
from __future__ import annotations

import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .errors import NotReadyError, TtsError
from .logging import preview_text

# 强标点才切句。逗号是句内停顿，在这里切会造成语义断裂（见早期实测记录）
STRONG_PUNCT = "。！？!?；;…\n"

# 附带切分的弱标点：仅在片段已经很长时才用，避免切出太碎的句子
WEAK_PUNCT = "，,、"

_SENT_END = re.compile(f"[{re.escape(STRONG_PUNCT)}]")
_WEAK_END = re.compile(f"[{re.escape(WEAK_PUNCT)}]")


@dataclass
class StreamConfig:
    """流式行为参数。"""

    # 首批句数刻意小 → 压低首音延迟
    min_batch: int = 2
    # 后续批放大 → 提高吞吐，让生成追上播放
    max_batch: int = 8
    # 攒够这么多句就立刻发批（不管 min/max）
    # 首句到达后最多等这么久就发批（秒），避免上游停顿导致迟迟不出声
    first_batch_delay_s: float = 0.0
    # 弱标点（逗号）允许切分的最小片段长度；0 表示不用弱标点
    weak_split_min_chars: int = 40
    # 太短的片段会与后一句合并，避免"好的。"这种碎片
    merge_below_chars: int = 6
    # 单个片段最大长度，超过就强制在弱标点或任意位置切
    hard_max_chars: int = 200
    # 会话音频块回调队列上限
    chunk_queue_size: int = 64
    # 批内长度差异上限：批内最长句 / 最短句 超过这个比值就分开成批。
    # 依据实测（早期实测记录）：一句 31 字陪 7 句 3 字时，
    # 该批 RTF 高达 1.98（而全短/全长批只有 0.74~0.78），短句算力全被 padding 浪费。
    # 0 表示不限制（退回纯按句数攒批）。
    max_len_ratio: float = 2.5


@dataclass
class AudioChunk:
    """一个音频块。宿主按 `index` 顺序播放即可。"""

    index: int
    job_id: str
    texts: list[str]
    waveform: Any
    sample_rate: int
    audio_seconds: float
    generate_s: float
    rtf: float
    batch_size: int
    at: float
    first: bool = False
    last: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "job_id": self.job_id,
            "texts": list(self.texts),
            "sample_rate": self.sample_rate,
            "audio_seconds": round(self.audio_seconds, 3),
            "generate_s": round(self.generate_s, 3),
            "rtf": round(self.rtf, 3),
            "batch_size": self.batch_size,
            "at": round(self.at, 3),
            "first": self.first,
            "last": self.last,
        }


class SentenceSplitter:
    """增量切句：喂进任意长度的文本增量，吐出完整句子。

    跨多次 `feed()` 调用保留不完整尾巴；`flush()` 取出剩余部分。
    """

    def __init__(
        self,
        *,
        weak_split_min_chars: int = 40,
        merge_below_chars: int = 6,
        hard_max_chars: int = 200,
    ) -> None:
        self._buf = ""
        self.weak_split_min_chars = weak_split_min_chars
        self.merge_below_chars = merge_below_chars
        self.hard_max_chars = hard_max_chars
        # 攒起来的短句（尚未与前一句合并），保持"一句一元素"以便正确计数
        self._pending_short: list[str] = []

    @property
    def buffered(self) -> str:
        """还没形成完整句的尾部文本。"""
        return "".join(self._pending_short) + self._buf

    def feed(self, delta: str) -> list[str]:
        """喂入文本增量，返回本次新形成的完整句子列表。"""
        if delta:
            self._buf += delta
        return self._drain()

    def flush(self) -> list[str]:
        """结束输入：把缓冲区剩余内容作为句子吐出。

        暂存的短句会**拆成独立条目**，保证调用方拿到的每个元素就是一句。
        """
        out = self._drain()
        tail = self._buf.strip()
        self._buf = ""
        if tail:
            out.append(tail)
        if self._pending_short:
            out.extend(self._pending_short)
            self._pending_short = []
        return out

    # ------------------------------------------------------------------
    def _drain(self) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece = self._buf[:cut].strip()
            self._buf = self._buf[cut:]
            if not piece:
                continue
            self._pending_short.append(piece)
            if sum(len(p) for p in self._pending_short) < self.merge_below_chars:
                # 总长度还不够，继续攒（但不合并成一条，避免丢句）
                continue
            out.extend(self._pending_short)
            self._pending_short = []
        return out

    def _find_cut(self) -> int | None:
        m = _SENT_END.search(self._buf)
        if m:
            return m.end()
        # 长片段允许在弱标点处切
        if self.weak_split_min_chars and len(self._buf) >= self.weak_split_min_chars:
            w = _WEAK_END.search(self._buf)
            if w:
                return w.end()
        # 超长无标点：硬切，避免单条过大
        if self.hard_max_chars and len(self._buf) >= self.hard_max_chars:
            return self.hard_max_chars
        return None


class StreamSession:
    """一次流式合成会话。

    线程安全：`feed_text()` 可由上游 LLM 线程调用，音频块由内部 worker 产出。
    """

    def __init__(
        self,
        plugin: Any,
        *,
        config: StreamConfig,
        speaker: str | None = None,
        language: str | None = None,
        max_new_tokens: int | None = None,
        on_audio: Callable[[AudioChunk], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        self.plugin = plugin
        self.config = config
        self.session_id = uuid.uuid4().hex[:10]
        self.speaker = speaker
        self.language = language
        self.max_new_tokens = max_new_tokens
        self._on_audio = on_audio
        self._on_error = on_error

        self._splitter = SentenceSplitter(
            weak_split_min_chars=config.weak_split_min_chars,
            merge_below_chars=config.merge_below_chars,
            hard_max_chars=config.hard_max_chars,
        )
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._ready: list[str] = []      # 已切好、待发批的句子
        self._first_at: float | None = None
        self._closed = False
        self._drained = False           # 所有文本已切完
        self._error: BaseException | None = None
        self._chunks: "queue.Queue[AudioChunk | None]" = queue.Queue(
            maxsize=max(1, config.chunk_queue_size)
        )
        self._sent = 0
        self._emitted = 0
        self._index = 0
        self._window_deadline: float | None = None
        self._started_at = time.time()
        self._generated_audio = 0.0
        self._generated_s = 0.0
        self._worker = threading.Thread(
            target=self._run, name=f"tts-stream-{self.session_id}", daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------ 摄入接口
    def feed_text(self, delta: str) -> int:
        """喂入文本增量，返回已切出、待合成的新句子数。"""
        with self._cv:
            if self._closed:
                raise NotReadyError(f"会话 {self.session_id} 已关闭")
            sentences = self._splitter.feed(delta)
            if sentences:
                if not self._ready:
                    self._first_at = time.time()
                self._ready.extend(sentences)
                self.plugin.logger.debug(
                    "stream.feed",
                    f"会话 {self.session_id} 切出 {len(sentences)} 句",
                    extra={"session_id": self.session_id, "queued": len(self._ready)},
                )
            self._cv.notify_all()
            return len(sentences)

    def feed_sentences(self, sentences: list[str]) -> None:
        """直接喂入已经切好的句子（上游自己切句时用）。"""
        with self._cv:
            if self._closed:
                raise NotReadyError(f"会话 {self.session_id} 已关闭")
            cleaned = [s.strip() for s in sentences if s and s.strip()]
            if not cleaned:
                return
            if not self._ready:
                self._first_at = time.time()
            self._ready.extend(cleaned)
            self._cv.notify_all()

    def flush_text(self) -> None:
        """声明上游文本已结束，把缓冲区剩余内容作为最后一句。"""
        with self._cv:
            tail = self._splitter.flush()
            if tail:
                if not self._ready:
                    self._first_at = time.time()
                self._ready.extend(tail)
            self._drained = True
            self._cv.notify_all()

    # ------------------------------------------------------------ 产出接口
    def pop_chunks(self, max_items: int = 1) -> list[AudioChunk]:
        """非阻塞取回已生成的音频块（拉模式）。"""
        out: list[AudioChunk] = []
        for _ in range(max(1, max_items)):
            try:
                item = self._chunks.get_nowait()
            except queue.Empty:
                break
            if item is None:
                break
            out.append(item)
        return out

    def next_chunk(self, timeout: float | None = None) -> AudioChunk | None:
        """阻塞取一个音频块；会话结束时返回 None。"""
        try:
            item = self._chunks.get(timeout=timeout) if timeout else self._chunks.get()
        except queue.Empty:
            return None
        if item is None:
            return None
        return item

    def chunks(self, timeout: float | None = None) -> Iterator[AudioChunk]:
        """迭代器模式：`for chunk in session.chunks(): ...`"""
        while True:
            item = self.next_chunk(timeout)
            if item is None:
                return
            yield item

    def wait_done(self, timeout: float | None = None) -> bool:
        """等待会话全部生成完成。"""
        return self._worker.join(timeout)

    # ------------------------------------------------------------ 状态
    @property
    def error(self) -> BaseException | None:
        return self._error

    def status(self) -> dict[str, Any]:
        with self._lock:
            buffered = self._splitter.buffered
            return {
                "session_id": self.session_id,
                "closed": self._closed,
                "drained": self._drained,
                "queued_sentences": len(self._ready),
                "buffered_text": preview_text(buffered) if buffered else "",
                "sentences_dispatched": self._sent,
                "chunks_emitted": self._emitted,
                "generated_audio_s": round(self._generated_audio, 2),
                "generated_wall_s": round(self._generated_s, 2),
                "overall_rtf": (
                    round(self._generated_s / self._generated_audio, 2)
                    if self._generated_audio
                    else None
                ),
                "elapsed_s": round(time.time() - self._started_at, 1),
                "error": str(self._error) if self._error else None,
            }

    # ------------------------------------------------------------ 关闭
    def close(self, timeout: float | None = 600.0) -> dict[str, Any]:
        """结束会话：flush 剩余文本、等生成完、关闭 chunk 队列。"""
        with self._cv:
            if self._closed:
                return self.status()
            tail = self._splitter.flush()
            if tail:
                if not self._ready:
                    self._first_at = time.time()
                self._ready.extend(tail)
            self._drained = True
            self._cv.notify_all()
        self._worker.join(timeout)
        with self._lock:
            self._closed = True
        final = self.status()   # 必须在 worker 结束后取，否则统计是旧值
        try:
            self._chunks.put_nowait(None)
        except queue.Full:
            pass
        self.plugin.logger.info(
            "stream.closed",
            f"会话 {self.session_id} 结束（{final['chunks_emitted']} 块 / "
            f"{final['generated_audio_s']}s 音频）",
            extra={"session_id": self.session_id, **final},
        )
        return final

    def __enter__(self) -> "StreamSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------ 内部 worker
    def _run(self) -> None:
        try:
            while True:
                batch = self._take_batch()
                if batch is None:
                    return
                self._synthesize(batch)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self.plugin.logger.error(
                "stream.failed",
                f"会话 {self.session_id} 失败: {type(exc).__name__}: {exc}",
                extra={"session_id": self.session_id},
            )
            if self._on_error is not None:
                try:
                    self._on_error(exc)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            try:
                self._chunks.put_nowait(None)
            except queue.Full:
                pass

    def _take_batch(self) -> list[str] | None:
        """攒批策略（长度感知版）。

        三条约束，任一满足即发批：

        1. **批满**：候选批达到 `max_batch`。
        2. **上游结束**：`_drained` 时把剩余一并发掉。
        3. **长度差异**：批内最长句 / 最短句超过 `max_len_ratio` 时，
           把短的先发掉，避免"一句长句陪一堆短句"导致 padding 浪费
           （实测这种批 RTF 1.98，而整齐的批只有 0.74~0.78）。

        `first_batch_delay_s > 0` 时，达到 `min_batch` 后最多再等这个窗口。
        """
        with self._cv:
            while True:
                if self._error is not None:
                    return None
                if self._ready:
                    n = len(self._ready)
                    # 长度差异优先：短句先走，别陪着长句干等 padding
                    take = self._length_capped_count()
                    if take < n:
                        if take > 0:
                            return self._pop_locked(take)
                        # 队首那段就是"尺子"，无法再切；只能等它攒满或上游结束
                    # 批满 或 上游已结束 → 发批
                    if n >= self.config.max_batch or self._drained:
                        break
                    if n >= self.config.min_batch and self.config.first_batch_delay_s > 0:
                        deadline = self._window_deadline
                        if deadline is None:
                            deadline = time.time() + self.config.first_batch_delay_s
                            self._window_deadline = deadline
                        remaining = deadline - time.time()
                        if remaining <= 0:
                            break
                        self._cv.wait(timeout=remaining)
                        continue
                    self._cv.wait(0.05)
                    continue
                if self._drained:
                    return None
                self._cv.wait(0.2)

            self._window_deadline = None
            return self._pop_locked(min(len(self._ready), self.config.max_batch))

    def _length_capped_count(self) -> int:
        """按长度差异约束，最多能取几段。返回 0 表示队首那段就是尺子。"""
        ratio = self.config.max_len_ratio
        if not ratio or ratio <= 0 or not self._ready:
            return len(self._ready)
        head_len = len(self._ready[0])
        if head_len <= 0:
            return len(self._ready)
        count = 1
        for text in self._ready[1:]:
            longest = max(head_len, len(text))
            shortest = min(head_len, len(text))
            if shortest and longest / shortest > ratio:
                break
            count += 1
        return count

    def _pop_locked(self, n: int) -> list[str]:
        """从待发队列取出 n 段（调用方需持有 `_cv`）。"""
        self._window_deadline = None
        n = max(1, min(n, len(self._ready)))
        batch = self._ready[:n]
        del self._ready[:n]
        self._sent += len(batch)
        return batch

    def _synthesize(self, batch: list[str]) -> None:
        t0 = time.time()
        results = self.plugin.engine.synthesize_batch(
            batch,
            speaker=self.speaker,
            language=self.language,
            max_new_tokens=self.max_new_tokens,
        )
        elapsed = time.time() - t0
        audio_total = sum(len(w) for w, _ in results) / float(results[0][1])

        with self._lock:
            self._generated_audio += audio_total
            self._generated_s += elapsed

        for offset, (waveform, sr) in enumerate(results):
            with self._lock:
                index = self._index
                self._index += 1
                first = index == 0
                self._emitted += 1
                is_last = offset == len(results) - 1 and self._is_final_batch(batch)
            chunk = AudioChunk(
                index=index,
                job_id=self.session_id,
                texts=[batch[offset]] if offset < len(batch) else [],
                waveform=waveform,
                sample_rate=int(sr),
                audio_seconds=len(waveform) / float(sr),
                generate_s=elapsed,
                rtf=elapsed / audio_total if audio_total else float("nan"),
                batch_size=len(batch),
                at=time.time(),
                first=first,
                last=is_last,
            )
            self._deliver(chunk)

        self.plugin.logger.debug(
            "stream.batch_done",
            f"会话 {self.session_id} 批 {len(batch)} 句 → {audio_total:.2f}s 音频 "
            f"（{elapsed:.2f}s，RTF {elapsed / audio_total:.2f}）",
            duration_s=elapsed,
            audio_duration_s=audio_total,
            rtf=round(elapsed / audio_total, 2) if audio_total else None,
            extra={"session_id": self.session_id, "batch_size": len(batch)},
        )

    def _is_final_batch(self, batch: list[str]) -> bool:
        """本批是否为最后一批：上游已结束且没有更多待发句子。"""
        return self._drained and not self._ready

    def _deliver(self, chunk: AudioChunk) -> None:
        if self._on_audio is not None:
            try:
                self._on_audio(chunk)
                return
            except Exception as exc:  # noqa: BLE001  宿主回调异常不能拖垮会话
                self.plugin.logger.warning(
                    "stream.callback_failed",
                    f"on_audio 回调异常（音频块仍可 pop_chunks 取回）: "
                    f"{type(exc).__name__}: {exc}",
                    extra={"session_id": self.session_id, "index": chunk.index},
                )
        try:
            self._chunks.put(chunk, timeout=30)
        except queue.Full:
            self.plugin.logger.warning(
                "stream.chunk_queue_full",
                f"音频块队列已满，丢弃块 {chunk.index}（宿主消费太慢）",
                extra={"session_id": self.session_id, "index": chunk.index},
            )
