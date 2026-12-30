"""拆分生成耗时：talker 生成 codec token vs 分词器解码波形。

只加载一次模型、只生成一次，用计时器分别量两段。
回答：RTF≈4 的时间到底花在哪一步。

    .venv\\Scripts\\python.exe tools\\probe_split.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import torch  # noqa: E402

from tts_service import load_config  # noqa: E402

TEXT = "大家好，这里是本地部署的语音合成服务，今天我们来聊一聊延迟问题。"


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    model_dir = config.model.resolved_path(base)

    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(
        str(model_dir),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print(f"加载 {time.time() - t0:.1f}s")

    inner = tts.model
    # 包装 talker.generate 与分词器 decode 计时
    timing: dict[str, float] = {}

    orig_talker_generate = inner.generate

    def timed_generate(*a, **kw):
        torch.cuda.synchronize()
        t = time.time()
        out = orig_talker_generate(*a, **kw)
        torch.cuda.synchronize()
        timing["talker"] = time.time() - t
        return out

    orig_decode = inner.speech_tokenizer.decode

    def timed_decode(*a, **kw):
        torch.cuda.synchronize()
        t = time.time()
        out = orig_decode(*a, **kw)
        torch.cuda.synchronize()
        timing["decode"] = time.time() - t
        return out

    inner.generate = timed_generate
    inner.speech_tokenizer.decode = timed_decode

    print("生成中 ...")
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=TEXT, language="Chinese", speaker="vivian", max_new_tokens=1024
    )
    torch.cuda.synchronize()
    total = time.time() - t0
    audio_s = len(wavs[0]) / sr

    talker = timing.get("talker", float("nan"))
    decode = timing.get("decode", float("nan"))
    other = total - talker - decode

    print("=" * 68)
    print(f"文本 {len(TEXT)} 字   音频 {audio_s:.2f}s   总耗时 {total:.2f}s   RTF {total / audio_s:.2f}")
    print("=" * 68)
    print(f"  talker 生成 token : {talker:7.2f}s  ({100 * talker / total:.0f}%)")
    print(f"  分词器解码波形    : {decode:7.2f}s  ({100 * decode / total:.0f}%)")
    print(f"  其他(编码/开销)   : {other:7.2f}s  ({100 * other / total:.0f}%)")
    print("=" * 68)
    print(f"  每秒音频需要 {total / audio_s:.2f}s 生成 → 生成速度是播放速度的 {1 / (total / audio_s):.2f} 倍")
    return 0


if __name__ == "__main__":
    sys.exit(main())
