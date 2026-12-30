# -*- coding: utf-8 -*-
"""
test_pipeline.py —— 识别管线通路测试（也是"文件转文字"的命令行小工具）

对给定音频走完整管线（fsmn-vad 离线分割 -> 逐段 SenseVoice 识别），打印：
  - VAD 分段边界与数量
  - 每段的识别文本
  - 拼接后的最终文本与两阶段耗时

用法：
    python test_pipeline.py                      # 默认测 jfk.flac + 合成的拼接夹具
    python test_pipeline.py path/to/x.wav ...    # 测指定文件

测试音频需要先取回（见 README「测试音频」）：`data/jfk.flac` 由
`python download_audio.py` 联网取回；`data/test_concat_jfk.wav` 是运行时由它合成的
"jfk.flac + 1.2 秒静音 + jfk.flac"双语句夹具，用于验证 VAD 是否真的把两句话切开
（通路测试的核心用例，见 download_audio.ensure_concat_fixture）。
语音源缺失时本脚本跳过并提示，不会当成通过。
"""

import sys
from pathlib import Path

from download_audio import ensure_concat_fixture, ensure_jfk
from sensevoice_pipeline import SenseVoicePipeline


def default_inputs() -> list:
    """默认用例：真实语音样例 + 由它合成的双语句拼接夹具（都按需即时生成）。"""
    jfk = ensure_jfk()
    concat = ensure_concat_fixture()
    return [path for path in (jfk, concat) if path is not None]


def main() -> None:
    inputs = [Path(p) for p in sys.argv[1:]] or default_inputs()
    if not inputs:
        print("[跳过] 语音夹具不随公开仓库分发：先运行 python download_audio.py 取回样例音频，"
              "或用第一个参数指定本地音频路径。")
        return
    print("加载 VAD + ASR 模型...", flush=True)
    pipeline = SenseVoicePipeline()

    for path in inputs:
        if not path.exists():
            print(f"[跳过] 文件不存在: {path}")
            continue
        print("=" * 64, flush=True)
        print(f"输入: {path.name}", flush=True)
        result = pipeline.transcribe_file(path)

        print(f"VAD 分段: {result['n_segments']} 段，耗时 {result['vad_ms']:.0f} ms", flush=True)
        for i, seg in enumerate(result["segments"]):
            print(f"  seg{i:02d} [{seg['start_ms']:>6}-{seg['end_ms']:>6} ms] {seg['text']}", flush=True)
        if result["n_segments"] == 0:
            print("  （未检测到语音）", flush=True)
        print(f"最终文本: {result['text']}", flush=True)
        print(f"ASR 耗时: {result['asr_ms']:.0f} ms | 音频时长: {result['audio_duration_s']} s", flush=True)


if __name__ == "__main__":
    main()
