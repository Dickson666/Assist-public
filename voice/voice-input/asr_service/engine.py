# -*- coding: utf-8 -*-
"""
asr_service.engine —— 即插即用的识别引擎。

ASREngine 包装 sensevoice_pipeline.SenseVoicePipeline（fsmn-vad 离线分割 ->
切片 -> 逐段 SenseVoice 识别），对插件使用者只暴露两个入口：

    engine.transcribe_file(path)            # 文件（wav/flac 等，任意采样率）
    engine.transcribe_array(audio_i16, sr)  # 内存 int16 单声道数组

两者都返回 TranscriptionResult（含拼接文本、分段明细、耗时指标），
供上层服务直接取用，无需关心模型加载与后处理细节。
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

import voice_config as _vc

# 统一配置（config.toml）；采样率也来自配置
CFG = _vc.CFG
TARGET_SR = CFG.engine.target_sr


@dataclass
class Segment:
    """单个 VAD 分段的识别明细。"""
    start_ms: int
    end_ms: int
    text: str


@dataclass
class TranscriptionResult:
    """一次转写的完整结果（引擎对外的唯一返回类型）。"""
    text: str                       # 全部分段拼接后的最终文本
    segments: list                  # list[Segment]，分段明细
    n_segments: int                 # 分段数
    vad_ms: float                   # VAD 阶段耗时（毫秒）
    asr_ms: float                   # ASR 阶段耗时（毫秒）
    audio_duration_s: float         # 音频时长（秒）
    segment_dir: str                # 分段 WAV 所在目录（临时目录或调用方指定）
    source: str = ""                # 输入来源（文件路径 / "array"）
    sample_rate: int = TARGET_SR    # 送入模型/落盘的采样率
    proc_s: float = field(default=0.0)  # 会话层记录的端到端处理耗时（秒，可选）


class ASREngine:
    """识别引擎：懒加载 VAD + ASR 模型，可被多个会话/调用方共享。

    参数：
        device: "cpu" / "cuda:0" 等；None 时自动检测（有 NVIDIA GPU 用 cuda）。
        lazy:   True（默认）时构造不加载模型，首次转写才加载；
                False 则立即加载（适合服务启动阶段预热）。
    """

    def __init__(self, device: str | None = None, lazy: bool | None = None) -> None:
        # device / lazy 未显式指定时取 config.toml [engine]
        if device is None and CFG.engine.device != "auto":
            device = CFG.engine.device
        self.device = device
        self._pipeline = None
        if not (CFG.engine.lazy if lazy is None else lazy):
            self._ensure_pipeline()

    # ------------------------------------------------------------ 内部
    def _ensure_pipeline(self):
        """按需加载管线（funasr 导入较重，懒加载让 import asr_service 保持轻快）。"""
        if self._pipeline is None:
            from sensevoice_pipeline import SenseVoicePipeline

            try:
                self._pipeline = SenseVoicePipeline(device=self.device)
            except MemoryError as exc:
                raise MemoryError(
                    "加载 ASR 模型时内存不足（模型常驻约 2~3 GB）。"
                    "请关闭其它程序释放内存后重试；资源要求见 INTEGRATION.md §4。"
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    f"ASR/VAD 模型加载失败：{exc}\n"
                    "常见原因：① 首次运行联网下载模型失败（检查网络；缓存目录见 "
                    "config.toml [paths].models_dir）；② 模型 ID 配置有误（config.toml "
                    "[pipeline]）；③ device 配置为 cuda 但本机无 GPU（改回 auto/cpu）。"
                ) from exc
        return self._pipeline

    @staticmethod
    def _to_result(raw: dict, source: str) -> TranscriptionResult:
        """把管线的 dict 结果整理为 TranscriptionResult。"""
        segments = [Segment(**seg) for seg in raw.get("segments", [])]
        return TranscriptionResult(
            text=raw.get("text", ""),
            segments=segments,
            n_segments=raw.get("n_segments", len(segments)),
            vad_ms=raw.get("vad_ms", 0.0),
            asr_ms=raw.get("asr_ms", 0.0),
            audio_duration_s=raw.get("audio_duration_s", 0.0),
            segment_dir=raw.get("segment_dir", ""),
            source=source,
        )

    # ------------------------------------------------------------ 对外
    @property
    def loaded(self) -> bool:
        """模型是否已加载。"""
        return self._pipeline is not None

    def warmup(self) -> None:
        """立即加载模型（服务启动预热用；懒加载模式下可跳过）。"""
        self._ensure_pipeline()

    def transcribe_file(self, path: str | Path, segment_dir: str | Path | None = None) -> TranscriptionResult:
        """转写音频文件（wav/flac 等 soundfile 可读格式，任意采样率）。

        segment_dir: 分段 WAV 保存目录；None 时用系统临时目录。
        """
        path = Path(path)
        if not path.is_file():
            # 先查文件再加载模型：错误快速、清晰，也避免无谓的内存开销
            raise FileNotFoundError(
                f"音频文件不存在: {path}\n"
                "请确认路径；测试样例可运行 voice/voice-input/download_audio.py "
                "取回 data/jfk.flac（样例音频不随公开仓库分发）。"
            )
        raw = self._ensure_pipeline().transcribe_file(path, segment_dir=segment_dir)
        return self._to_result(raw, source=str(path))

    def transcribe_array(self, audio_i16: np.ndarray, sr: int,
                         segment_dir: str | Path | None = None) -> TranscriptionResult:
        """转写内存音频（int16 单声道，任意采样率）。

        实现为先落盘临时 WAV 再走 transcribe_file：保证"送入模型的数据"
        与"可回放的落盘数据"同源，便于测试比对。
        """
        audio = np.asarray(audio_i16, dtype=np.int16)
        if audio.ndim > 1:  # (N, ch) -> 单声道均值
            audio = audio.mean(axis=1).astype(np.int16)
        if sr != TARGET_SR:
            import librosa
            audio = (librosa.resample(audio.astype(np.float32) / 32768.0,
                                      orig_sr=sr, target_sr=TARGET_SR)
                     * 32767.0).clip(-32768, 32767).astype(np.int16)
        tmpdir = Path(tempfile.mkdtemp(prefix="asrservice-"))
        wav_path = tmpdir / "input_16k.wav"
        sf.write(wav_path, audio, TARGET_SR, subtype="PCM_16")
        return self.transcribe_file(wav_path, segment_dir=segment_dir)


def create_engine(device: str | None = None, lazy: bool | None = None,
                  backend: str | None = None) -> ASREngine:
    """工厂函数：backend / lazy / device 未指定时取 config.toml [engine]。"""
    backend = (backend or CFG.engine.backend or "torch").lower()
    if backend != "torch":
        raise NotImplementedError(f"后端 {backend!r} 尚未实现（规划记录不随公开仓库发布）")
    return ASREngine(device=device, lazy=lazy)
