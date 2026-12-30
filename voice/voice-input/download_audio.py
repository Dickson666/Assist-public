# -*- coding: utf-8 -*-
"""download_audio.py —— 取一份短小的公开语音样例，用作 FunASR + SenseVoice 的测试音频。

来源：OpenAI Whisper 项目自带的经典 ASR 测试音频（GitHub raw 直链）
    jfk.flac —— 1961 年肯尼迪就职演说片段，约 11 秒、1.1 MB，内容为
    "And so my fellow Americans: ask not what your country can do for you ..."
    是语音识别领域最常用的"短小精悍"测试样例之一（FLAC 格式，soundfile 可直接解码）。
    OpenAI Whisper 采用 MIT License（Copyright (c) 2022 OpenAI）；该录音本身是
    1961 年肯尼迪就职演说片段（美国政府作品/公有领域）。仓库**不再分发**这个文件，
    只在本地运行时下载，因此本目录不带第三方音频与许可副本。

备选（历史上曾用，现阿里云 OSS 直链返回 403，保留以防其恢复）：
    https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/sample/asr_example_zh.wav

用法：
    python download_audio.py
    from download_audio import ensure_jfk, ensure_concat_fixture   # 供通路测试复用

输出（都在 `data/`，该目录不入库）：
    data/jfk.flac               —— 真实语音样例，需联网下载一次
    data/test_concat_jfk.wav    —— 运行时由 jfk.flac 合成：`jfk + 1.2s 静音 + jfk`，
                                   用于验证 VAD 是否真的把两句话切开（派生夹具不下载）
"""

import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

JFK_PATH = DATA_DIR / "jfk.flac"
CONCAT_PATH = DATA_DIR / "test_concat_jfk.wav"
# 拼接夹具的静音间隔（秒）：1.2 秒足够让 fsmn-vad 稳定切成两段
CONCAT_GAP_SECONDS = 1.2

# 依次尝试的下载地址：首个成功即停
CANDIDATES = [
    ("jfk.flac",
     "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"),
    ("asr_example_zh.wav",
     "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/sample/asr_example_zh.wav"),
]


def download(name: str, url: str) -> Path:
    """下载 url 保存为 data/<name>，返回文件路径。失败时不留半个文件。"""
    dest = DATA_DIR / name
    print(f"下载 {url}")
    print(f"  -> {dest}")
    # 使用系统默认 SSL 校验；如遇证书问题可改用 ssl._create_unverified_context()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f:
            f.write(resp.read())
    except BaseException:
        dest.unlink(missing_ok=True)  # 断在写文件中途时不留 0 字节残留
        raise
    size_kb = dest.stat().st_size / 1024
    print(f"  完成：{size_kb:.0f} KB")
    return dest


def ensure_jfk() -> Path | None:
    """返回本地 `data/jfk.flac`（已存在就不重新下载）；拿不到时返回 None。

    不抛异常：调用方自己决定是跳过还是提示。
    """
    if JFK_PATH.is_file():
        return JFK_PATH
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in CANDIDATES:
        try:
            return download(name, url)
        except Exception as exc:  # 网络抖动/证书问题等，继续尝试下一个地址
            print(f"  失败：{exc}")
    return None


def ensure_concat_fixture() -> Path | None:
    """返回拼接夹具 `data/test_concat_jfk.wav`，缺失时**在运行时合成**。

    合成方式：读 `jfk.flac`（int16），中间插入 `CONCAT_GAP_SECONDS` 秒静音后再拼一遍，
    保持与源音频相同的采样率与位深。语音源缺失（或没装 soundfile/numpy）时返回 None，
    派生音频不随仓库分发（约 2 MB，能合成就不入库）。
    """
    if CONCAT_PATH.is_file():
        return CONCAT_PATH
    source = ensure_jfk()
    if source is None:
        return None
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        print(f"[跳过] 合成拼接夹具需要 soundfile + numpy：{exc}")
        return None
    audio, sr = sf.read(str(source), dtype="int16")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype("int16")
    gap = np.zeros(int(sr * CONCAT_GAP_SECONDS), dtype="int16")
    concat = np.concatenate([audio, gap, audio])
    DATA_DIR.mkdir(exist_ok=True)
    sf.write(str(CONCAT_PATH), concat, sr, subtype="PCM_16")
    print(f"已由 {source.name} 合成拼接夹具：{CONCAT_PATH}（{len(concat) / sr:.1f} s）")
    return CONCAT_PATH


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    path = ensure_jfk()
    if path is None:
        print("\n所有下载地址均失败，请检查网络后重试。")
        sys.exit(1)
    print(f"\n样例音频就绪：{path}")


if __name__ == "__main__":
    main()
