"""短测量：首音频延迟（TTFA）—— 用户真正感知的那个数。

只做一件事：加载模型一次，生成一句中等长度的话，测：
  - 从调用到第一个语音码（首音频延迟）
  - 总生成时间
  - 解码耗时占比

用 talker 的 forward hook 捕捉首个 codec token 的产生时刻，
无需依赖上游是否提供流式 API。

    .venv\\Scripts\\python.exe tools\\probe_ttfa.py
"""
from __future__ import annotations

import os
import sys
import threading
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
    print("=" * 70)
    print("TTFA 短测量")
    print("=" * 70)
    print(f"文本 {len(TEXT)} 字：{TEXT}")

    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(
        str(model_dir),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print(f"加载 {time.time() - t0:.1f}s")

    # 在 talker 的 forward 上挂钩子，记录第一次被调用的时刻
    marks: dict[str, float] = {}
    talker = tts.model.talker

    def hook(_module, _args, _kwargs):
        marks.setdefault("first_talker_forward", time.time())

    handle = talker.register_forward_hook(hook)
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        marks["call_start"] = t0
        wavs, sr = tts.generate_custom_voice(
            text=TEXT, language="Chinese", speaker="vivian", max_new_tokens=1024
        )
        torch.cuda.synchronize()
        total = time.time() - t0
    finally:
        handle.remove()

    audio_s = len(wavs[0]) / sr
    print(f"\n总耗时        {total:.2f}s")
    print(f"音频时长      {audio_s:.2f}s")
    print(f"RTF           {total / audio_s:.2f}")

    if "first_talker_forward" in marks:
        prefill = marks["first_talker_forward"] - t0
        print(f"\n首 token 产生 {prefill:.2f}s   ← 首音频延迟的量级")
        print(f"解码(codec→波形) 与尾部 {total - prefill:.2f}s")
    else:
        print("\n未捕捉到 talker forward（钩子未触发）")

    print("\n结论：用户要等到整段生成完才有声音，等待 = 总耗时。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
