# -*- coding: utf-8 -*-
"""
asr_service.recorders —— 麦克风交互会话（即插即用的"耳朵"）。

两个开箱即用的会话类，内部封装"麦克风采集 -> 状态机 -> 落盘 -> 识别"全链路，
上层只需提供回调：

    PushToTalkSession(engine, ptt_key="f9", on_result=...)   # 按键说话
    WakeWordSession(engine, keyword="小云小云", on_result=...)  # 关键词唤醒

事件回调一览：
    on_status(str)                      过程提示（录音中/已提交/忽略等）
    on_wake(keyword, score)             仅 WakeWordSession：唤醒命中
    on_result(TranscriptionResult, wav_path)   识别完成（含分段 WAV 留档信息）

线程模型（三线程，与初验实现一致）：
    PortAudio 音频回调线程（只入队） / 主线程（状态机 + KWS 检测） /
    ASR 工作线程（落盘 + 识别 + 回调）。
"""

import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

import voice_config as _vc
from .engine import ASREngine, TARGET_SR   # TARGET_SR 源自 config.toml [engine].target_sr

# ---------------------------------------------------------------------------
# 可调参数统一来自 config.toml（voice_config 加载；下方模块常量只是快捷引用）
# 调参说明见 PTT.md / KWS.md / INTEGRATION.md；修改配置后重启生效
# ---------------------------------------------------------------------------
CFG = _vc.CFG
BLOCK_MS = CFG.mic.block_ms                # 麦克风回调块长（[mic].block_ms）
RECORDINGS_DIR = _vc.RECORDINGS_DIR        # 录音存档目录（[paths].recordings_dir）

# ---- PTT ----
KEY_ALIASES = {                   # --key 别名 -> pynput 键对象（pynput 惰性导入）
    "f9": "f9", "f2": "f2", "f4": "f4", "space": "space",
    "caps_lock": "caps_lock", "scroll_lock": "scroll_lock",
    "right_ctrl": "ctrl_r", "left_ctrl": "ctrl_l", "right_alt": "alt_r",
}

# ---- KWS（charctc 关键词模型；官方 fsmn_kws 系列已 404，见 KWS.md）----
KWS_MODEL_ID = CFG.kws.model_id           # [kws].model_id
DEFAULT_KEYWORD = CFG.kws.keyword         # [kws].keyword（模型训练的主唤醒词）
KWS_WINDOW_S = CFG.kws.window_s           # [kws].window_s 滑动窗口长度
KWS_HOP_S = CFG.kws.hop_s                 # [kws].hop_s 检测间隔
PRE_WAKE_S = CFG.kws.pre_wake_s           # [kws].pre_wake_s 唤醒前回看缓冲
END_SILENCE_MS = CFG.kws.end_silence_ms   # [kws].end_silence_ms 指令结束静音阈值
MAX_CMD_S = CFG.kws.max_cmd_s             # [kws].max_cmd_s 单条指令上限
MIN_SPEECH_S = CFG.kws.min_speech_s       # [kws].min_speech_s 有效指令最短说话
NOISE_EMA = CFG.mic.noise_ema             # [mic].noise_ema 噪声底 EMA 系数
NOISE_FACTOR = CFG.mic.noise_factor       # [mic].noise_factor 语音门限倍数
NOISE_MIN_RMS = CFG.mic.noise_min_rms     # [mic].noise_min_rms 门限下限


# ---------------------------------------------------------------------------
# KWS 关键词检测
# ---------------------------------------------------------------------------
def load_kws_model():
    """加载 charctc-kws 关键词模型（小模型，秒级；懒加载避免拖慢 import）。"""
    from funasr import AutoModel

    return AutoModel(model=KWS_MODEL_ID, disable_update=True)


class KwsWatcher:
    """滑动窗口 KWS 检测器：feed 麦克风块，命中唤醒词时返回 (词, 分数)。

    为什么是滑窗而不是流式分块：已装 funasr 1.4.16 的 FsmnKWS.inference
    不消费流式 cache；滑窗（3s 窗 >> 唤醒词长）无跨块截断问题，推理开销可忽略。
    """

    def __init__(self, model, keyword: str) -> None:
        self.model = model
        self.keyword = keyword
        self._buf: deque[np.ndarray] = deque()
        self._samples = 0
        self._since_check_s = 0.0

    def feed(self, block_i16: np.ndarray) -> tuple[str, float] | None:
        """喂入一个 int16 单声道块；到检测点时跑一次 KWS，命中返回 (词, 分数)。"""
        self._buf.append(block_i16.astype(np.float32) / 32768.0)
        self._samples += len(block_i16)

        max_samples = int(KWS_WINDOW_S * TARGET_SR)
        while self._buf and self._samples - len(self._buf[0]) > max_samples:
            self._samples -= len(self._buf.popleft())

        if self._samples < int(1.2 * TARGET_SR):     # 窗口太短（唤醒词约 1~1.5s）不查
            return None
        self._since_check_s += len(block_i16) / TARGET_SR
        if self._since_check_s < KWS_HOP_S:          # 每 HOP_S 检测一次
            return None
        self._since_check_s = 0.0

        speech = np.concatenate(self._buf)
        res = self.model.generate(input=speech, cache={}, keywords=self.keyword, fs=TARGET_SR)
        text = str(res[0].get("text", ""))
        if text.startswith("detected"):
            rest = text[len("detected"):].strip()    # "detected 小云小云 0.99..."
            try:
                keyword, score_str = rest.rsplit(" ", 1)
                return keyword, float(score_str)
            except (ValueError, TypeError):
                return self.keyword, 0.0
        return None

    def reset(self) -> None:
        """清空窗口（唤醒处理完毕后调用，防止指令里的词再次触发）。"""
        self._buf.clear()
        self._samples = 0
        self._since_check_s = 0.0


def kws_selftest(watcher: KwsWatcher, wav_path: str | Path) -> list[tuple[float, str, float]]:
    """离线通路测试：不打开麦克风，把 WAV 按块喂给检测器，返回命中列表。"""
    audio, sr = sf.read(wav_path, dtype="int16")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.int16)
    if sr != TARGET_SR:
        import librosa
        audio = (librosa.resample(audio.astype(np.float32) / 32768.0, orig_sr=sr,
                                  target_sr=TARGET_SR) * 32767.0).clip(-32768, 32767).astype(np.int16)
    block = int(TARGET_SR * BLOCK_MS / 1000)
    hits: list[tuple[float, str, float]] = []
    for i in range(0, len(audio) - block, block):
        det = watcher.feed(audio[i:i + block])
        if det:
            hits.append((i / TARGET_SR, det[0], det[1]))
    return hits


# ---------------------------------------------------------------------------
# 会话基类：麦克风队列 + ASR 工作线程 + 落盘
# ---------------------------------------------------------------------------
def _default_status(msg: str) -> None:
    print(msg, flush=True)


def print_transcription(result, wav_path: Path) -> None:
    """默认结果打印（与 CLI 历史输出格式一致，方便文档对照）。"""
    print("-" * 60, flush=True)
    print(f"[识别结果] {result.text}", flush=True)
    if result.n_segments > 1:
        for i, seg in enumerate(result.segments):
            print(f"  seg{i:02d} [{seg.start_ms}-{seg.end_ms} ms] {seg.text}", flush=True)
    if result.n_segments == 0:
        print("  （VAD 未检测到语音）", flush=True)
    print(f"[录音文件] {wav_path}  ({result.audio_duration_s:.1f} s, {result.sample_rate} Hz, "
          f"{result.n_segments} 段, VAD+识别 {result.proc_s:.2f} s)", flush=True)


class _BaseSession:
    """麦克风采集 + ASR 工作线程 + 结果回调的公共骨架。

    子类只需实现 _handle_block(block)（主线程逐块调用）与启动期的钩子；
    落盘、转写、回调统一在这里完成。
    """

    def __init__(self, engine: ASREngine, *, device: int | None = None,
                 recordings_dir: str | Path | None = None,
                 on_result=None, on_status=None) -> None:
        self.engine = engine
        self.device = device
        self.recordings_dir = Path(recordings_dir) if recordings_dir else RECORDINGS_DIR
        self.on_result = on_result or print_transcription
        self.on_status = on_status or _default_status
        self.samplerate = TARGET_SR       # 设备不支持 16k 时回退为设备默认采样率
        self._mic = None
        self._mic_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self._audio_q: "queue.Queue[tuple[np.ndarray, int] | None]" = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._asr_worker, daemon=True, name="asr-worker")

    # ---------------------------------------------------------- 生命周期
    def start(self) -> None:
        """打开麦克风并启动 ASR 工作线程。"""
        if self.device is not None:
            sd.default.device = self.device
        blocksize = int(TARGET_SR * BLOCK_MS / 1000)
        try:
            self._mic = sd.InputStream(samplerate=TARGET_SR, channels=1, dtype="int16",
                                       blocksize=blocksize, callback=self._mic_callback)
            self.samplerate = TARGET_SR
        except sd.PortAudioError:
            # 个别麦克风不支持 16 kHz 共享模式：退回设备默认采样率，提交前重采样
            try:
                self._mic = sd.InputStream(samplerate=None, channels=1, dtype="int16",
                                           blocksize=None, callback=self._mic_callback)
                self.samplerate = int(self._mic.samplerate)
            except sd.PortAudioError as exc:
                raise RuntimeError(
                    f"麦克风打开失败：{exc}\n"
                    "常见原因：① 无可用输入设备或被其它程序独占（用 --list-devices 查看，"
                    "再用 --device 换设备）；② Windows 麦克风隐私权限未放行桌面应用；"
                    "③ device 编号配置有误。排查详见 PTT.md §5 / KWS.md §5。"
                ) from exc
            self.on_status(f"[提示] 设备不支持 16 kHz，使用默认采样率 {self.samplerate} Hz，提交前会重采样")
        self._mic.start()
        self._worker.start()

    def stop(self) -> None:
        """停止采集并结束 ASR 工作线程（幂等）。"""
        if self._stop.is_set():
            return
        self._stop.set()
        if self._mic is not None:
            self._mic.stop()
            self._mic.close()
            self._mic = None
        self._audio_q.put(None)

    def run(self) -> None:
        """阻塞运行：start -> 逐块分发 -> Ctrl+C 退出。"""
        self.start()
        try:
            while not self._stop.is_set():
                try:
                    block = self._mic_q.get(timeout=1.0)
                except queue.Empty:
                    continue
                self._handle_block(block)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    # ---------------------------------------------------------- 内部
    def _mic_callback(self, indata, frames, time_info, status) -> None:
        """PortAudio 音频线程：只把块丢进队列（模型推理绝不在音频线程跑）。"""
        try:
            self._mic_q.put_nowait(indata.copy()[:, 0])   # 满则丢最旧，保实时
        except queue.Full:
            try:
                self._mic_q.get_nowait()
                self._mic_q.put_nowait(indata.copy()[:, 0])
            except queue.Full:
                pass

    def _handle_block(self, block: np.ndarray) -> None:
        raise NotImplementedError

    def _resample_if_needed(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        """非 16 kHz 采集时用 librosa 重采样（落盘与识别共用同一份）。"""
        if self.samplerate == TARGET_SR:
            return audio, TARGET_SR
        import librosa
        out = librosa.resample(audio.astype(np.float32) / 32768.0,
                               orig_sr=self.samplerate, target_sr=TARGET_SR)
        return (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16), TARGET_SR

    def _submit(self, audio: np.ndarray) -> None:
        """把一段完整录音交给 ASR 工作线程（落盘 -> 识别 -> 回调）。"""
        audio, sr = self._resample_if_needed(audio)
        self._audio_q.put((audio, sr))

    def _asr_worker(self) -> None:
        """ASR 工作线程：存 WAV -> 引擎转写 -> on_result 回调。"""
        while True:
            item = self._audio_q.get()
            if item is None:
                break
            audio, sr = item
            try:
                t0 = time.time()
                self.recordings_dir.mkdir(parents=True, exist_ok=True)
                wav_path = self.recordings_dir / f"rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
                sf.write(wav_path, audio, sr, subtype="PCM_16")
                result = self.engine.transcribe_file(wav_path, segment_dir=self.recordings_dir)
                result.proc_s = time.time() - t0
                result.sample_rate = sr
                try:
                    self.on_result(result, wav_path)
                except Exception as exc:   # 回调异常不影响下一次服务
                    print(f"[错误] on_result 回调失败：{exc}", flush=True)
            except Exception as exc:
                print(f"[错误] 本段处理失败：{exc}", flush=True)


# ---------------------------------------------------------------------------
# PTT 按键说话会话
# ---------------------------------------------------------------------------
def _resolve_key(ptt_key):
    """把别名/单字符解析成 pynput 键对象（pynput 惰性导入）。"""
    from pynput import keyboard

    if isinstance(ptt_key, keyboard.Key) or isinstance(ptt_key, keyboard.KeyCode):
        return ptt_key
    alias = KEY_ALIASES.get(str(ptt_key).lower())
    if alias is not None:
        return getattr(keyboard.Key, alias)
    if len(str(ptt_key)) == 1:
        return keyboard.KeyCode.from_char(str(ptt_key))
    raise ValueError(f"未知按键: {ptt_key}（可选: {', '.join(KEY_ALIASES)} 或单个字符）")


def _key_matches(key, ptt_key) -> bool:
    """按键相等判断（字符键大小写不敏感）。"""
    if key == ptt_key:
        return True
    c1, c0 = getattr(key, "char", None), getattr(ptt_key, "char", None)
    return c1 is not None and c0 is not None and c1.lower() == c0.lower()


class PushToTalkSession(_BaseSession):
    """按住 PTT 键录音、松手自动转文字。"""

    def __init__(self, engine: ASREngine, *, ptt_key: str | None = None,
                 min_duration_s: float | None = None, **kwargs) -> None:
        super().__init__(engine, **kwargs)
        self.ptt_key = _resolve_key(ptt_key or CFG.ptt.default_key)
        self.min_duration_s = CFG.ptt.min_duration_s if min_duration_s is None else min_duration_s
        self._recording = False
        self._blocks: list[np.ndarray] = []
        self._listener = None

    def start(self) -> None:
        super().start()
        from pynput import keyboard

        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        super().stop()

    def _on_press(self, key) -> None:
        """按下 PTT 键：开始录音（按住时的系统自动重复触发会被忽略）。"""
        try:
            if not _key_matches(key, self.ptt_key) or self._recording:
                return
            self._recording = True
            self._blocks = []
            self.on_status("[录音中...] （松开按键结束）")
        except Exception as exc:
            print(f"[错误] 按下事件处理失败：{exc}", flush=True)

    def _on_release(self, key) -> None:
        """松开 PTT 键：结束录音并提交识别。"""
        try:
            if not _key_matches(key, self.ptt_key) or not self._recording:
                return
            self._recording = False
            if not self._blocks or len(self._blocks) * BLOCK_MS < self.min_duration_s * 1000:
                self.on_status("[忽略] 录音太短（疑似误触）")
                return
            self._submit(np.concatenate(self._blocks))
            self.on_status("[已提交] 正在保存并识别...")
        except Exception as exc:
            print(f"[错误] 松开事件处理失败：{exc}", flush=True)

    def _handle_block(self, block: np.ndarray) -> None:
        # 按下/松开事件由 pynput 线程设置 _recording；主线程录音态才攒块
        if self._recording:
            self._blocks.append(block)


# ---------------------------------------------------------------------------
# KWS 关键词唤醒会话
# ---------------------------------------------------------------------------
class WakeWordSession(_BaseSession):
    """常驻监听唤醒词（fsmn-kws/charctc），命中后采集指令并转文字。"""

    def __init__(self, engine: ASREngine, *, keyword: str | None = None,
                 score: float | None = None, kws_model=None,
                 on_wake=None, **kwargs) -> None:
        super().__init__(engine, **kwargs)
        self.keyword = keyword or CFG.kws.keyword
        self.score = CFG.kws.score if score is None else score
        self.on_wake = on_wake
        self.kws_model = kws_model
        self.watcher: KwsWatcher | None = None
        # 状态机
        self._state = "listening"
        self._prebuf: deque[np.ndarray] = deque(maxlen=int(PRE_WAKE_S * TARGET_SR / (TARGET_SR * BLOCK_MS / 1000)))
        self._cmd_blocks: list[np.ndarray] = []
        self._noise_floor = 300.0
        self._speech_ms = self._silence_ms = self._rec_ms = 0

    def start(self) -> None:
        if self.kws_model is None:
            self.kws_model = load_kws_model()
        self.watcher = KwsWatcher(self.kws_model, self.keyword)
        super().start()

    def _handle_block(self, block: np.ndarray) -> None:
        threshold = max(self._noise_floor * NOISE_FACTOR, NOISE_MIN_RMS)

        if self._state == "listening":
            # 监听态：慢速跟踪噪声底 + 喂 KWS 滑窗
            self._noise_floor = NOISE_EMA * self._noise_floor + (1 - NOISE_EMA) * self._rms(block)
            self._prebuf.append(block)
            det = self.watcher.feed(block)
            if det and det[1] >= self.score:
                keyword, score = det
                self.on_status(f"[唤醒] 检测到『{keyword}』(score {score:.2f})，请说指令..."
                               f"（说完停顿 {END_SILENCE_MS / 1000:.1f} 秒自动提交）")
                if self.on_wake is not None:
                    try:
                        self.on_wake(keyword, score)
                    except Exception as exc:
                        print(f"[错误] on_wake 回调失败：{exc}", flush=True)
                self._state = "recording"
                self._cmd_blocks = list(self._prebuf)   # 带上唤醒前回看，避免掐头
                self._prebuf.clear()
                self._speech_ms = self._silence_ms = self._rec_ms = 0
        else:
            # 录音态：攒指令音频 + 能量端点检测
            self._cmd_blocks.append(block)
            self._rec_ms += BLOCK_MS
            if self._rms(block) > threshold:
                self._speech_ms += BLOCK_MS
                self._silence_ms = 0
            else:
                self._silence_ms += BLOCK_MS

            said_enough = self._speech_ms >= MIN_SPEECH_S * 1000
            timed_out = self._rec_ms >= MAX_CMD_S * 1000
            if (said_enough and self._silence_ms >= END_SILENCE_MS) or timed_out:
                if said_enough:
                    self._submit(np.concatenate(self._cmd_blocks))
                    self.on_status("[已提交] 正在保存并识别...")
                else:
                    self.on_status("[忽略] 唤醒后未检测到说话内容")
                self.watcher.reset()     # 指令音频不再参与唤醒检测，防重复触发
                self._state = "listening"
                self._prebuf.clear()
                self._cmd_blocks = []
                self._speech_ms = self._silence_ms = self._rec_ms = 0

    @staticmethod
    def _rms(block: np.ndarray) -> float:
        return float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
