"""文件播放：给合成结果（wav 文件 / wav 字节）补上「能出声」的最后一环。

**定位**：播放是消费侧能力，与合成链路完全正交——本模块**不 import**
`plugin` / `engine` / `backends`，只吃最通用的形态：wav 文件路径或 wav 字节。
宿主按需组合::

    from tts_service.playback import WavPlayer, play_file

    player = WavPlayer()                     # 常驻播放器（支持 with 语句）
    path = plugin.synthesize("你好，世界")    # 任意来源拿到 wav
    player.play(path, wait=True)             # 阻塞播完；wait=False 立即返回
    player.close()

**第一步为什么是 winsound（零新依赖）**：标准库自带、Windows 上无外部二进制；
代价是没有暂停/音量/设备选择，完成时刻也只能估算——但 TTS 试听场景足够。
后续接 sounddevice 时新增一个 `PlaybackSink` 实现即可，`WavPlayer` 不用动。

**设计决策（为什么长这样）**：

1. **导入期不 import winsound**（与 `backends/` 的规矩同源：不选某能力就不该
   要求装它的依赖）。非 Windows 平台 import 本模块不炸，真正播放时才抛
   `PlaybackError`；宿主也可以注入自己的 sink（见下）。
2. **start 与 stop 必须发生在同一线程**。`SND_PURGE` 只保证停掉「本线程启动」
   的播放，所以 `WavPlayer` 用一个专职 worker 线程：播放、抢占、停止全部由它
   执行，跨线程的 `stop()` / `play()` 只是投递命令。播放中 worker 以 50ms 小步
   轮询命令队列，因此停止/抢占的响应延迟 ≈ 50ms。
3. **winsound 异步播放走临时文件**。CPython 禁止 `SND_MEMORY | SND_ASYNC`
   （`RuntimeError: Cannot play asynchronously from memory`——防止缓冲区在
   播放中被回收），所以 sink 把数据写成临时 wav 再 `SND_FILENAME | SND_ASYNC`。
   临时文件直接写在系统临时目录**根下**（不建子目录——沙箱拒绝往运行时新建的
   `TMP\\tmpXXXX\\` 里写，见 README §9.13），播放结束后回收，启动时顺带清扫
   上次异常退出留下的旧文件。
4. **完成时刻用 wav 头时长 + 余量估算**。winsound 没有「播完了吗」的查询接口，
   `wait=True` 的语义是「等 done 事件」，误差约驱动延迟（~100ms 级）。
   wav 头解析失败时（少见封装格式）时长按 0 处理，done 在余量时间后触发；
   声音本身仍会正常播出（解析交给 Windows）。

**抢占语义**：对正在播放的实例再次 `play()` 会先停掉旧声音再播新的
（Windows PlaySound 的进程级抢占），旧 play 的 done 事件随即触发。
**设备异常**：sink 抛错会被 worker 捕获并转为 `PlaybackError`（`wait=True`
时原地抛出，`wait=False` 时记录在 `player.error` 供检查），worker 线程不会死。

**流式播放**：`StreamPlayer` 承接 `open_stream(on_audio=...)` 的音频块，
边生成边播（PortAudio 回调驱动，见类 docstring）。sounddevice 是**可选依赖**：
导入期不 import（`tts_service` 可在没有它的环境正常 import），首次写入时才
加载，缺失时抛 `PlaybackError`。
"""
from __future__ import annotations

import io
import queue
import tempfile
import threading
import time
import uuid
import wave
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np

from .errors import PlaybackError

__all__ = [
    "PlaybackSink",
    "WinsoundSink",
    "WavPlayer",
    "StreamPlayer",
    "play_file",
    "stop_playback",
    "list_output_devices",
    "read_wav_info",
    "apply_volume",
]

# 音量合法范围（线性增益；1.0 = 原声）。>1 允许轻度放大，上限防削波炸耳
_VOLUME_MIN = 0.0
_VOLUME_MAX = 4.0
# winsound 临时文件名前缀与启动清扫的年龄阈值
_TEMP_PREFIX = "tts_play_"
_TEMP_MAX_AGE_S = 600.0


def _check_volume(volume: float) -> float:
    try:
        v = float(volume)
    except (TypeError, ValueError) as exc:
        raise PlaybackError(f"volume 必须是数字: {volume!r}") from exc
    if not (_VOLUME_MIN <= v <= _VOLUME_MAX):
        raise PlaybackError(f"volume 需在 {_VOLUME_MIN}~{_VOLUME_MAX}: {v}")
    return v


class WavInfo(NamedTuple):
    """wav 头解析结果。`duration_s=0` 表示无法确定时长（声音仍可正常播）。"""

    duration_s: float
    frames: int
    sample_rate: int
    channels: int
    sampwidth: int


def _looks_like_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def read_wav_info(data: bytes) -> WavInfo:
    """解析 wav 头拿时长等信息。

    先用标准库 `wave`；失败（少见封装格式）时惰性 `soundfile` 兜底——
    与 `plugin.py` 的懒加载约定一致；再失败返回全 0（不阻断播放）。
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            return WavInfo(
                duration_s=(frames / rate) if rate > 0 else 0.0,
                frames=frames,
                sample_rate=rate,
                channels=w.getnchannels(),
                sampwidth=w.getsampwidth(),
            )
    except (wave.Error, EOFError):
        pass
    try:
        import soundfile as sf  # 延迟导入：只有 wave 解析失败才需要

        info = sf.info(io.BytesIO(data))
        rate = int(info.samplerate)
        return WavInfo(
            duration_s=(info.frames / rate) if rate > 0 else 0.0,
            frames=int(info.frames),
            sample_rate=rate,
            channels=int(info.channels),
            sampwidth=0,
        )
    except Exception:
        return WavInfo(0.0, 0, 0, 0, 0)


def apply_volume(data: bytes, factor: float) -> bytes:
    """对 16-bit PCM wav 做线性增益并硬限幅；其他格式/1.0 原样返回。

    winsound 没有音量接口，只能在采样点上做。仅处理 sampwidth==2
    （两个后端经 soundfile 落盘的默认格式）；8/24/32-bit 不动。
    """
    if factor == 1.0:
        return data
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2:
                return data
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            rate = w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return data
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) * factor
    samples = np.rint(np.clip(samples, -32768.0, 32767.0)).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return out.getvalue()


class PlaybackSink(ABC):
    """播放后端抽象：测试注入假设备 / 未来接 sounddevice 的替换点。

    契约：`start()` 发起**异步**播放并立即返回时长（秒，未知返回 0）；
    `stop()` 停掉播放并释放本次播放占用的资源（必须幂等、可重复调用）。
    两者都只在 `WavPlayer` 的 worker 线程里被调用（含自然播完后的收尾），
    sink 自身不必考虑线程安全。
    """

    #: 人类可读名（诊断用）
    name: str = ""

    @abstractmethod
    def start(self, data: bytes) -> float: ...

    @abstractmethod
    def stop(self) -> None: ...


class WinsoundSink(PlaybackSink):
    """winsound 后端（Windows 标准库，零新依赖）。

    CPython 不允许 `SND_MEMORY | SND_ASYNC`（缓冲区生命周期不可保证），
    所以每次播放写一个临时 wav 到系统临时目录**根下**（README §9.13：
    沙箱只拦「运行时新建的临时子目录」，不拦临时目录根下的直接写文件），
    播完/停止后回收；回收失败（winmm 短暂占用）留到下次再试。
    """

    name = "winsound"

    def __init__(self, temp_dir: str | Path | None = None) -> None:
        try:
            import winsound  # 延迟导入：非 Windows 到这里才报错
        except ImportError as exc:
            raise PlaybackError(
                "winsound 仅在 Windows 可用；非 Windows 宿主请实现 PlaybackSink 注入"
            ) from exc
        self._w = winsound
        self._dir = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
        self._current: Path | None = None
        self._stale: list[Path] = []
        self._sweep()

    def start(self, data: bytes) -> float:
        self._cleanup()
        path = self._dir / f"{_TEMP_PREFIX}{uuid.uuid4().hex}.wav"
        path.write_bytes(data)
        self._current = path
        self._w.PlaySound(str(path), self._w.SND_FILENAME | self._w.SND_ASYNC)
        return read_wav_info(data).duration_s

    def stop(self) -> None:
        self._w.PlaySound(None, self._w.SND_PURGE)
        if self._current is not None:
            self._stale.append(self._current)
            self._current = None
        self._cleanup()

    # ---------------------------------------------------------------- 内部
    def _cleanup(self) -> None:
        still_locked: list[Path] = []
        for p in self._stale:
            try:
                p.unlink(missing_ok=True)
            except OSError:  # 仍被 winmm 占用：留待下次
                still_locked.append(p)
        self._stale = still_locked

    def _sweep(self, max_age_s: float = _TEMP_MAX_AGE_S) -> None:
        """清扫上次异常退出留下的临时文件（按 mtime，只认自己的前缀）。"""
        now = time.time()
        for p in self._dir.glob(f"{_TEMP_PREFIX}*.wav"):
            try:
                if now - p.stat().st_mtime > max_age_s:
                    p.unlink(missing_ok=True)
            except OSError:
                pass


class WavPlayer:
    """wav 文件/字节播放器：常驻 worker 线程 + 命令队列。

    用法::

        player = WavPlayer()                    # 或 WavPlayer(volume=0.8)
        player.play("out.wav")                  # 异步：立即返回，可被下次 play 抢占
        player.play("out.wav", wait=True)       # 阻塞到播完（时长估算，见模块 docstring）
        player.stop()                           # 停止当前播放
        player.close()                          # 收尾；支持 with 语句

    线程模型：`play()` / `stop()` 任意线程可调（内部只是投递命令），
    实际发声/停止全部在 worker 线程执行（SND_PURGE 的线程归属约束）。
    """

    def __init__(
        self,
        *,
        sink: PlaybackSink | None = None,
        volume: float = 1.0,
        settle_margin_s: float = 0.15,
    ) -> None:
        self._volume = _check_volume(volume)
        self._margin = max(0.0, float(settle_margin_s))
        self._sink = sink if sink is not None else WinsoundSink()
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._last_ev: threading.Event | None = None
        self._playing = False
        self._closed = False
        self._error: PlaybackError | None = None
        self._thread = threading.Thread(target=self._run, name="tts-playback", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- 对外
    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def error(self) -> PlaybackError | None:
        """最近一次播放的设备错误（`wait=False` 时从这里取；成功播放后清空）。"""
        return self._error

    def play(
        self,
        source: str | Path | bytes,
        *,
        wait: bool = False,
        volume: float | None = None,
        timeout: float | None = None,
    ) -> bool:
        """播放一个 wav（路径或字节）。`wait=True` 时阻塞到播完（或 stop/抢占）。

        返回 `wait=False` 时恒为 True（设备错误看 `player.error`）；
        `wait=True` 时设备错误会以 `PlaybackError` 原地抛出，`timeout`
        到期返回 False（播放仍在继续）。
        """
        if self._closed:
            raise PlaybackError("播放器已关闭（close() 之后不能再 play）")
        vol = self._volume if volume is None else _check_volume(volume)
        if isinstance(source, (bytes, bytearray)):
            data = bytes(source)
        else:
            data = Path(source).read_bytes()
        if not _looks_like_wav(data):
            raise PlaybackError(
                "仅支持 WAV(RIFF) 格式；其他格式请先用 soundfile/ffmpeg 转换"
            )
        data = apply_volume(data, vol)
        ev = threading.Event()
        self._last_ev = ev
        self._q.put(("play", data, ev))
        if not wait:
            return True
        finished = ev.wait(timeout)
        if self._error is not None:
            raise self._error
        return finished

    def wait(self, timeout: float | None = None) -> bool:
        """等待最近一次 play 结束（被 stop/抢占也算结束）。没有待等播放时返回 True。"""
        ev = self._last_ev
        return True if ev is None else ev.wait(timeout)

    def stop(self) -> None:
        """停止当前播放（异步；已关闭时静默跳过）。"""
        if self._closed:
            return
        self._q.put(("stop", None, None))

    def close(self, timeout: float = 2.0) -> None:
        """停掉播放并结束 worker 线程。幂等；进程退出不调用也可（daemon 线程）。"""
        if self._closed:
            return
        self._closed = True
        self._q.put(("quit", None, None))
        self._thread.join(timeout)

    def __enter__(self) -> "WavPlayer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        q = self._q
        active: threading.Event | None = None
        deadline = 0.0

        def finish() -> None:
            """收尾当前播放（含自然播完）：停设备、回收资源、触发 done。"""
            nonlocal active
            self._sink.stop()  # 幂等；winsound 借此回收临时文件
            if active is not None:
                active.set()
                active = None
            self._playing = False

        def start_new(data: bytes, ev: threading.Event) -> None:
            nonlocal active, deadline
            if active is not None:  # 抢占当前播放
                self._sink.stop()
                active.set()
            self._error = None
            try:
                duration = self._sink.start(data)
            except Exception as exc:  # 设备故障不能带走 worker 线程
                self._error = PlaybackError(f"播放设备错误: {type(exc).__name__}: {exc}")
                ev.set()
                deadline = time.monotonic()
                return
            active = ev
            self._playing = True
            deadline = time.monotonic() + max(0.0, duration) + self._margin

        while True:
            item = q.get()  # 空闲：阻塞等命令
            kind = item[0]
            if kind == "quit":
                finish()
                return
            if kind == "stop":
                finish()
                continue
            # kind == "play"
            start_new(item[1], item[2])
            while True:  # 播放中：50ms 小步轮询，保证 stop/抢占/退出随时可达
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = q.get(timeout=min(0.05, remaining))
                except queue.Empty:
                    continue
                nkind = nxt[0]
                if nkind == "quit":
                    finish()
                    return
                if nkind == "stop":
                    finish()
                    break
                start_new(nxt[1], nxt[2])  # 新 play 抢占当前
            finish()


# ------------------------------------------------------------------ 模块级便捷接口

_DEFAULT_LOCK = threading.Lock()
_DEFAULT: WavPlayer | None = None


def _default_player(create: bool = True) -> WavPlayer | None:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None and create:
            _DEFAULT = WavPlayer()
        return _DEFAULT


def play_file(
    source: str | Path | bytes,
    *,
    wait: bool = False,
    volume: float | None = None,
    player: WavPlayer | None = None,
    timeout: float | None = None,
) -> bool:
    """用模块级默认播放器播一个 wav（CLI 与一次性脚本的最短路径）。"""
    p = player if player is not None else _default_player()
    assert p is not None  # create=True 时必不为 None
    return p.play(source, wait=wait, volume=volume, timeout=timeout)


def stop_playback() -> None:
    """停掉模块级默认播放器的当前播放（没播就什么也不做）。"""
    p = _default_player(create=False)
    if p is not None:
        p.stop()


# ------------------------------------------------------------------ 流式播放
#
# 契约说明（读代码前先看这三条）：
# 1. **设备策略**：`device=None/""` 用系统默认输出设备（PortAudio 默认语义）；
#    字符串按「精确名 → 子串」解析，整数按序号。实际打开的设备信息记录在
#    `StreamPlayer.device_info`，启动检测用 `default_output_device()`，
#    全量清单用 `list_output_devices()`。
# 2. **懒开流**：构造不碰设备，首次 `write()` 才打开并启动输出流——
#    没有音频块时绝不占用设备。
# 3. **工厂可注入**：`stream_factory` 返回 `(stream, device_info)`，
#    测试用假流即可覆盖全部逻辑，不发声、不需要 sounddevice。


def _sounddevice_stream_factory(
    sample_rate: int,
    channels: int,
    blocksize: int,
    latency: float | str,
    device: int | str | None,
    callback: Callable[..., None],
) -> tuple[object, dict[str, object]]:
    """真实播放流工厂：惰性导入 sounddevice，解析设备并打开输出流。"""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise PlaybackError(
            "sounddevice 不可用（未安装或 PortAudio 初始化失败）；"
            "先 .venv\\Scripts\\python.exe -m pip install sounddevice"
        ) from exc
    index, info = _resolve_output_device(sd, device)
    try:
        stream = sd.OutputStream(
            samplerate=int(sample_rate),
            channels=int(channels),
            dtype="float32",
            blocksize=int(blocksize or 0),
            latency=latency,
            device=index,
            callback=callback,
        )
    except Exception as exc:
        raise PlaybackError(
            f"打开输出设备失败（{info.get('name')}）: {type(exc).__name__}: {exc}"
        ) from exc
    return stream, info


def _resolve_output_device(sd: object, device: int | str | None) -> tuple[int, dict[str, object]]:
    """把 device 参数解析成 (索引, 设备信息)；None/空 = 系统默认输出。"""
    outputs = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]
    if not outputs:
        raise PlaybackError("检测不到任何音频输出设备")

    def info_of(idx: int) -> dict[str, object]:
        d = sd.query_devices(idx)
        return {
            "index": idx,
            "name": d["name"],
            "hostapi": sd.query_hostapis(d["hostapi"])["name"],
            "max_out_channels": d["max_output_channels"],
            "default_samplerate": d["default_samplerate"],
        }

    if device is None or (isinstance(device, str) and not device.strip()):
        idx = sd.default.device[1]
        if not isinstance(idx, int) or idx < 0:  # 无默认设备时退回第一个输出
            idx = outputs[0][0]
        return idx, info_of(idx)
    if isinstance(device, int):
        for i, _ in outputs:
            if i == device:
                return i, info_of(i)
        raise PlaybackError(f"输出设备序号 {device} 不是有效的输出设备")
    name = str(device).strip().lower()
    exact = [i for i, d in outputs if d["name"].lower() == name]
    if exact:
        return exact[0], info_of(exact[0])
    partial = [i for i, d in outputs if name in d["name"].lower()]
    if partial:
        return partial[0], info_of(partial[0])
    raise PlaybackError(
        f"找不到输出设备 {device!r}；用 list_output_devices() 查看可用设备（或直接写序号）"
    )


def default_output_device() -> dict[str, object] | None:
    """系统默认输出设备（启动检测/诊断用）。

    返回 `{"index", "name", "hostapi", ...}`；检测不到输出设备返回 None；
    sounddevice 不可用抛 `PlaybackError`。
    """
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise PlaybackError("sounddevice 不可用，无法检测播放设备") from exc
    try:
        _, info = _resolve_output_device(sd, None)
    except PlaybackError:
        return None
    return info


def list_output_devices() -> list[dict[str, object]]:
    """列出全部输出设备（用户自行选择时的清单；sounddevice 不可用抛 `PlaybackError`）。"""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise PlaybackError("sounddevice 不可用") from exc
    return [
        {
            "index": i,
            "name": d["name"],
            "hostapi": sd.query_hostapis(d["hostapi"])["name"],
            "max_out_channels": d["max_output_channels"],
            "default_samplerate": d["default_samplerate"],
        }
        for i, d in enumerate(sd.query_devices())
        if d["max_output_channels"] > 0
    ]


class StreamPlayer:
    """流式播放器：边生成边播，承接 `open_stream(on_audio=...)` 的音频块。

    用法::

        player = StreamPlayer(volume=1.0)                    # 默认系统输出设备
        session = plugin.open_stream(on_audio=player.write_chunk)
        try:
            for delta in llm_stream:
                session.feed_text(delta)
        finally:
            session.close()                                   # 等生成完
            player.close()                                    # 默认 drain：播完缓冲再关

    设备与延迟::

        StreamPlayer(device="Speakers")   # 按名选择（精确 → 子串）
        StreamPlayer(device=5)            # 按序号选择（list_output_devices() 查）
        StreamPlayer()                    # 系统默认输出设备；实际设备见 device_info

    线程模型：

    - **写入侧**（`on_audio` 回调线程 / 任意线程）：`write()` 只做格式归一 +
      入队，永不阻塞等待设备；
    - **回调侧**（PortAudio 实时线程）：只做「从缓冲取数 → 填 outdata」，
      缓冲不足补静音并计欠载。两侧仅通过 `deque` / 整数通信（GIL 原子），
      回调线程无锁、无阻塞调用。
    """

    def __init__(
        self,
        *,
        sample_rate: int | None = None,
        volume: float = 1.0,
        device: int | str | None = None,
        latency: float | str = "high",
        blocksize: int = 0,
        stream_factory: Callable[..., tuple[object, dict[str, object]]] | None = None,
    ) -> None:
        self._volume = _check_volume(volume)
        self._sr_cfg = sample_rate
        self._device = device
        self._latency = latency
        self._blocksize = blocksize
        self._factory = stream_factory or _sounddevice_stream_factory
        self._buf: deque[np.ndarray] = deque()
        self._buffered = 0  # 已写入未播放的帧数
        self._played = 0  # 已交给设备的帧数
        self._underruns = 0
        self._sr = 0
        self._stream: object | None = None
        self._device_info: dict[str, object] | None = None
        self._paused = False
        self._closed = False

    # ---------------------------------------------------------------- 对外
    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def device_info(self) -> dict[str, object] | None:
        """实际打开的输出设备（懒开流之前是 None）。"""
        return self._device_info

    @property
    def buffered_seconds(self) -> float:
        """缓冲余量（SERVICE.md 口径）：≥0 且不频繁归零即连续播放。"""
        return self._buffered / self._sr if self._sr else 0.0

    @property
    def played_seconds(self) -> float:
        return self._played / self._sr if self._sr else 0.0

    @property
    def underruns(self) -> int:
        """缓冲已空但回调要数据的次数（含句间正常间隙；配合 buffered_seconds 解读）。"""
        return self._underruns

    @property
    def paused(self) -> bool:
        return self._paused

    def write(
        self,
        waveform: Any,
        sample_rate: int | None = None,
        *,
        volume: float | None = None,
    ) -> None:
        """入队一段音频（numpy 数组 / list，单声道或 (n,1)），首次调用打开设备流。"""
        if self._closed:
            raise PlaybackError("播放器已关闭（close() 之后不能再 write）")
        vol = self._volume if volume is None else _check_volume(volume)
        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        if vol != 1.0:
            arr = np.clip(arr * vol, -1.0, 1.0).astype(np.float32)
        sr = int(sample_rate) if sample_rate is not None else self._sr_cfg
        if not sr:
            raise PlaybackError(
                "sample_rate 未指定：StreamPlayer(sample_rate=...) 或 write(..., sample_rate=...)"
            )
        if self._stream is None:
            self._open(sr)
        elif sr != self._sr:
            raise PlaybackError(f"采样率中途变化 {self._sr} → {sr}；请关闭后新建 StreamPlayer")
        self._buf.append(arr)
        self._buffered += arr.size

    def write_chunk(self, chunk: Any) -> None:
        """接受 `StreamSession` 的 `AudioChunk`（鸭子类型：只读 waveform / sample_rate）。"""
        self.write(chunk.waveform, chunk.sample_rate)

    def pause(self) -> None:
        """暂停：回调改发静音，缓冲保留，`resume()` 继续。"""
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        """清空缓冲立即静音；流保持打开，后续 `write()` 继续用。"""
        self._buf.clear()
        self._buffered = 0

    def drain(self, timeout: float | None = None) -> bool:
        """等缓冲播完（`buffered_seconds` 归零）。超时返回 False（播放继续）。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._buffered > 0:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self, *, drain: bool = True, timeout: float | None = None) -> None:
        """收尾：默认先播完缓冲再关流。幂等。"""
        if self._closed:
            return
        self._closed = True
        if drain:
            self.drain(timeout)
        if self._stream is not None:
            for method in ("stop", "close"):
                try:
                    getattr(self._stream, method)()
                except Exception:  # 设备收尾失败不掩盖正常结果
                    pass
            self._stream = None

    def __enter__(self) -> "StreamPlayer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---------------------------------------------------------------- 内部
    def _open(self, sr: int) -> None:
        self._sr = sr
        self._stream, self._device_info = self._factory(
            sr, 1, self._blocksize, self._latency, self._device, self._callback
        )
        self._stream.start()

    def _callback(self, outdata: Any, frames: int, _t: Any, _status: Any) -> None:
        filled = 0
        if not self._paused:
            while filled < frames and self._buf:
                chunk = self._buf[0]
                take = min(frames - filled, chunk.size)
                outdata[filled : filled + take, 0] = chunk[:take]
                if take == chunk.size:
                    self._buf.popleft()
                else:
                    self._buf[0] = chunk[take:]
                filled += take
                self._buffered -= take
        self._played += filled
        if filled < frames:
            outdata[filled:, 0] = 0.0  # 欠载/暂停：补静音
            if not self._paused:
                self._underruns += 1
