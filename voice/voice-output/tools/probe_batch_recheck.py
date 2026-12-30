"""关键复核：混合长度文本下，batch=8 与 batch=16 的纯生成 RTF。

之前测到的数字口径混乱：
  - 同长度 batch=8 → 0.66（但那是 15 句完全相同的句子）
  - 混合长度 batch=8 → 1.07，batch=16 → 0.69
这个脚本用同一批混合长度文本重测 8 与 16，确认哪个能 < 1。

    .venv\\Scripts\\python.exe tools\\probe_batch_recheck.py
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

MIXED = [
    "好的。",
    "我先说一下结论。",
    "流式解决的是首音延迟，批处理解决的是吞吐。",
    "两者必须一起用才有效果。",
    "如果只做其中一个，体验都不会好。",
    "另外还有一点容易被忽略。",
    "如果上游大模型本身就是流式输出，那切句几乎是零成本的。",
    "因为句子边界本来就已经存在了。",
    "我们只要在标点处断开，就能立刻开始合成。",
    "这样一来，用户等待的时间就只剩下第一句。",
    "而不需要等整段文本写完。",
    "这是最关键的一步。",
    "所以架构上应该把 TTS 当成流式下游。",
    "当然前提是我能追得上播放速度。",
    "否则就会出现反复卡顿。",
    "最后总结一下。",
]


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        str(config.model.resolved_path(base)),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print("=" * 78)
    print("混合长度文本：batch=8 vs batch=16 纯生成 RTF 复核")
    print("=" * 78)
    print(f"16 句，长度 {min(len(s) for s in MIXED)}~{max(len(s) for s in MIXED)} 字")
    print(f"\n  {'batch':>6} {'纯生成s':>9} {'音频s':>8} {'RTF':>7} {'每条s':>7} {'峰值显存':>10}")
    print("-" * 78)

    results = {}
    for n in (8, 16):
        texts = MIXED[:n]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        wavs, sr = tts.generate_custom_voice(
            text=texts,
            language=["Chinese"] * n,
            speaker=["vivian"] * n,
            max_new_tokens=512,
        )
        torch.cuda.synchronize()
        gen = time.time() - t0
        audio = sum(len(w) for w in wavs) / sr
        peak = torch.cuda.max_memory_allocated() / 2**20
        rtf = gen / audio
        results[n] = (gen, audio, rtf)
        print(f"  {n:>6} {gen:>9.2f} {audio:>8.2f} {rtf:>7.2f} {gen / n:>7.2f} {peak:>10.0f}")

    print("-" * 78)
    for n, (gen, audio, rtf) in results.items():
        verdict = "低于实时 ✓ 可连续播放" if rtf < 1 else f"仍慢于播放，需再快 {rtf:.2f} 倍"
        print(f"  batch={n}: RTF {rtf:.2f}  → {verdict}")

    print("\n口径说明：这里只算【纯生成时间】(generate 调用耗时)，")
    print("         不含等待上游 LLM 吐句子的空闲时间。")
    print("         用户实际等待 = 首音延迟 + 缓冲耗尽带来的卡顿，两者要分开看。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
