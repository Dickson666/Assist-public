# -*- coding: utf-8 -*-
"""
sensevoice_pipeline.py —— SenseVoice 识别管线（离线 VAD 分割 + 分段识别）

与"AutoModel(vad_model=...) 一把梭"的区别：
    funasr 的 AutoModel 允许把 vad_model 挂在 ASR 模型里，generate() 内部会先跑
    VAD 再识别。本模块把这一步**显式拆开**：

        音频 ──> fsmn-vad（离线，整段全局上下文）──> [start_ms, end_ms] 边界
             ──> 按 16 kHz 切片（±100ms 保护垫）──> 逐段送 ASR ──> 拼接文本

    这样做的好处：
      1. VAD 独立调参可观测：max_single_segment_time 等不再藏在 ASR 内部，
         分段边界可以打印、保存、复盘（对 PTT 语音里带停顿的输入尤其有用）；
      2. ASR 模型不再隐式依赖内部 VAD，收到的是干净的"每段一句话"；
      3. 每个分段可单独落盘，方便测试比对。

    说明：本机 funasr 1.4.16 的 generate() 不支持 speech_segment 参数
    （旧版文档用法），因此采用手动切片 + 逐段识别的实现。

对外接口：
    pipeline = SenseVoicePipeline()
    result = pipeline.transcribe_file("xxx.wav", segment_dir=None)
    result["text"]        # 全部分段拼接后的最终文本
    result["segments"]    # [{"start_ms","end_ms","text"}, ...]
    result["n_segments"]  # 分段数
    result["vad_ms"]/["asr_ms"]  # 两阶段耗时（毫秒）
"""

import os
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 环境变量与统一配置必须写在 import funasr 之前（config.toml 是唯一配置来源）。
# ---------------------------------------------------------------------------
import voice_config as _vc  # noqa: E402  （加载 config.toml；路径相对 voice/ 根）
os.environ.setdefault("MODELSCOPE_CACHE", str(_vc.MODELS_DIR))
os.environ.setdefault("MODELSCOPE_HOME", str(_vc.MODELSCOPE_HOME))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from voice_config import CFG  # noqa: E402

from funasr import AutoModel  # noqa: E402
from funasr.utils.postprocess_utils import (  # noqa: E402
    rich_transcription_postprocess,
)


class SenseVoicePipeline:
    """加载一次 VAD + ASR 两个模型，反复对音频做"分割 -> 识别"。"""

    def __init__(self, device: str | None = None) -> None:
        # 可调参数统一来自 config.toml（[pipeline] / [engine] 段）
        self.asr_model_id = CFG.pipeline.asr_model_id
        self.vad_model_id = CFG.pipeline.vad_model_id
        self.target_sr = CFG.engine.target_sr
        self.max_single_segment_ms = CFG.pipeline.max_single_segment_ms
        self.pad_ms = CFG.pipeline.pad_ms
        self.min_segment_ms = CFG.pipeline.min_segment_ms
        self.language = CFG.pipeline.language
        self.use_itn = CFG.pipeline.use_itn
        # 自动选设备：有 NVIDIA GPU 用 cuda，否则 cpu（同 hello_sensevoice.py）
        if device is None:
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device

        # 注意：ASR 模型**不带** vad_model —— 分割已由下面的 VAD 模型前置完成
        self.asr_model = AutoModel(
            model=self.asr_model_id,
            trust_remote_code=True,
            device=device,
            disable_update=True,
        )
        # VAD 模型单独加载（约 3.8 MB，秒级）
        self.vad_model = AutoModel(
            model=self.vad_model_id,
            device=device,
            disable_update=True,
        )

    # ------------------------------------------------------------------ VAD
    def vad_segments(self, wav_path: str | Path) -> list[list[int]]:
        """对音频文件跑离线 fsmn-vad，返回毫秒边界 [[start, end], ...]。"""
        res = self.vad_model.generate(
            input=str(wav_path),
            cache={},
            max_single_segment_time=self.max_single_segment_ms,
        )
        raw = res[0].get("value") or []
        # 过滤过短的疑似噪声段
        return [[int(s), int(e)] for s, e in raw if int(e) - int(s) >= self.min_segment_ms]

    # -------------------------------------------------------------- 主入口
    def transcribe_file(
        self,
        wav_path: str | Path,
        segment_dir: str | Path | None = None,
    ) -> dict:
        """完整通路：读音频 -> VAD 分割 -> 切片 -> 逐段 ASR -> 拼接。

        参数：
            wav_path    输入音频（flac/wav 等soundfile 可读格式，任意采样率，
                        内部统一重采样到 16 kHz）
            segment_dir 分段 WAV 的保存目录；None 时写入系统临时目录
                        （PTT 场景传录音目录，分段可与整段录音一起留档比对）

        返回 dict（结构见模块 docstring）。
        """
        wav_path = Path(wav_path)
        t0 = time.perf_counter()

        # 1) 读成 16 kHz 单声道 int16（时间轴与 VAD 输出的毫秒边界一一对应）
        audio, sr = sf.read(wav_path, dtype="int16")
        if audio.ndim > 1:  # 多声道 -> 取均值混成单声道
            audio = audio.mean(axis=1).astype(np.int16)
        if sr != self.target_sr:
            import librosa
            audio = (librosa.resample(audio.astype(np.float32) / 32768.0,
                                      orig_sr=sr, target_sr=self.target_sr)
                     * 32767.0).clip(-32768, 32767).astype(np.int16)
        duration_s = len(audio) / self.target_sr

        # 2) 离线 VAD 分割
        segments_ms = self.vad_segments(wav_path)
        vad_ms = (time.perf_counter() - t0) * 1000

        # 3) 切片 -> 逐段 ASR
        t1 = time.perf_counter()
        workdir = Path(segment_dir) if segment_dir else Path(tempfile.mkdtemp(prefix="svseg-"))
        workdir.mkdir(parents=True, exist_ok=True)
        stem = wav_path.stem
        pad = int(self.pad_ms * self.target_sr / 1000)

        per_segment: list[dict] = []
        for i, (s_ms, e_ms) in enumerate(segments_ms):
            s = max(0, int(s_ms * self.target_sr / 1000) - pad)   # 前置保护垫（不越界）
            e = min(len(audio), int(e_ms * self.target_sr / 1000) + pad)
            seg = audio[s:e]

            seg_path = workdir / f"{stem}_seg{i:02d}.wav"
            sf.write(seg_path, seg, self.target_sr, subtype="PCM_16")

            res = self.asr_model.generate(
                input=str(seg_path), cache={},
                language=self.language, use_itn=self.use_itn,
            )
            text = rich_transcription_postprocess(res[0]["text"])
            per_segment.append({"start_ms": int(s_ms), "end_ms": int(e_ms), "text": text})
        asr_ms = (time.perf_counter() - t1) * 1000

        # 4) 拼接（段间以空格相连；中文多句场景可读性可接受）
        joined = " ".join(seg["text"] for seg in per_segment if seg["text"]).strip()
        return {
            "text": joined,
            "segments": per_segment,
            "n_segments": len(per_segment),
            "vad_ms": round(vad_ms, 1),
            "asr_ms": round(asr_ms, 1),
            "audio_duration_s": round(duration_s, 2),
            "segment_dir": str(workdir),
        }
