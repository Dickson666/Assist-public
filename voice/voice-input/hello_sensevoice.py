# -*- coding: utf-8 -*-
"""
hello_sensevoice.py —— FunASR + SenseVoice-Small 语音识别测试程序（文件 -> 文本）

管线（v2，见 sensevoice_pipeline.py）：
    输入音频 ──> fsmn-vad 离线分割（整段全局上下文，独立调参可观测）
            ──> 按 16 kHz 切片（±100ms 保护垫）
            ──> 逐段 SenseVoice 识别 ──> 拼接文本

    相比早期"AutoModel(vad_model=...) 内部分割"的写法，分割步骤显式前置，
    VAD 参数独立可控、分段边界可打印可复盘。

用法：
    python hello_sensevoice.py [音频文件路径]
    不带参数时，默认使用 data/jfk.flac —— 该样例**不随公开仓库分发**，
    先在 `voice/voice-input/` 下跑一次 `python download_audio.py` 取回。

说明：
    - SenseVoice-Small（ModelScope ID: iic/SenseVoiceSmall）支持中/英/日/韩/粤
      5 种语言 + 情感 + 事件检测；fsmn-vad 负责把音频切成"每段一句话"。
    - 模型首次运行自动从 ModelScope 下载（约 900 MB），位置由
      MODELSCOPE_CACHE / MODELSCOPE_HOME 控制，统一收在 voice/ 目录下。
"""

import sys
import time
from pathlib import Path

from sensevoice_pipeline import SenseVoicePipeline  # 管线：VAD 分割 + 逐段 ASR

# 默认测试音频：Whisper 项目的经典英文样例 jfk.flac（约 11 秒，见 download_audio.py）
DEFAULT_AUDIO = Path(__file__).resolve().parent / "data" / "jfk.flac"


def main() -> None:
    # 允许用命令行参数指定音频文件，缺省用自带的英文样例
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_AUDIO
    if not audio_path.exists():
        print(f"[错误] 找不到音频文件：{audio_path}")
        print("请先运行 download_audio.py 下载样例，或用第一个参数指定音频路径。")
        sys.exit(1)

    print(f"音频文件: {audio_path}  ({audio_path.stat().st_size / 1024:.0f} KB)")

    # -----------------------------------------------------------------------
    # 第 1 步：加载管线（ASR + 离线 VAD 两个模型；首次运行会自动下载）
    # -----------------------------------------------------------------------
    print("正在加载模型（SenseVoice-Small + fsmn-vad；首次运行需下载约 900 MB）...")
    t0 = time.time()
    pipeline = SenseVoicePipeline()
    load_sec = time.time() - t0
    print(f"模型加载完成，耗时 {load_sec:.1f} 秒")

    # -----------------------------------------------------------------------
    # 第 2 步：VAD 离线分割 + 逐段识别
    # -----------------------------------------------------------------------
    print("开始识别（fsmn-vad 离线分割 -> 逐段识别）...")
    result = pipeline.transcribe_file(audio_path)

    # -----------------------------------------------------------------------
    # 第 3 步：输出结果
    # -----------------------------------------------------------------------
    print("=" * 60)
    print(f"识别结果: {result['text']}")
    print(f"VAD 分段: {result['n_segments']} 段 "
          + " ".join(f"[{s['start_ms']}-{s['end_ms']}ms]" for s in result["segments"]))
    print("-" * 60)
    print(f"模型加载 {load_sec:.1f} s | VAD {result['vad_ms'] / 1000:.2f} s | "
          f"ASR {result['asr_ms'] / 1000:.2f} s（音频 {result['audio_duration_s']} s）")
    print("=" * 60)


if __name__ == "__main__":
    main()
