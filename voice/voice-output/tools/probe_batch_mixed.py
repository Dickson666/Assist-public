"""关键测量：混合长度文本下，加大 batch 能否把 RTF 压到 1 以下。

之前测到：同长度 batch=8 → RTF 0.66；但混合长度(3~28字) batch=6 → RTF 1.42。
本脚本回答：混合长度下 batch 加到 8/12/16 能不能 < 1。

    .venv\\Scripts\\python.exe tools\\probe_batch_mixed.py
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

# 真实回答风格：长短不一（3~28 字）
MIXED = [
    "好的。",
    "这个问题问得很关键，我需要先确认一件事。",
    "简单说，流式和批处理解决的不是同一个问题。",
    "流式降低的是首音延迟。",
    "而批处理提升的是吞吐，也就是生成速度能不能追上播放速度。",
    "两者必须一起用才有效果。",
    "另外还有一点容易被忽略。",
    "如果上游大模型本身就是流式输出，那切句几乎是零成本的。",
    "因为句子边界本来就已经存在了。",
    "我们只要在标点处断开，就能立刻开始合成。",
    "这样一来，用户等待的时间就只剩下第一句。",
    "而不需要等整段文本写完。",
    "这是最关键的一步。",
    "所以架构上应该把 TTS 当成流式下游，而不是批处理下游。",
    "当然前提是我能追得上播放速度。",
    "否则就会出现反复卡顿。",
]


def run(tts, texts: list[str], label: str) -> tuple[float, float, float, float]:
    n = len(texts)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=texts, language=["Chinese"] * n, speaker=["vivian"] * n, max_new_tokens=512
    )
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    audio = sum(len(w) for w in wavs) / sr
    peak = torch.cuda.max_memory_allocated() / 2**20
    rtf = elapsed / audio
    print(f"  {label:<16} {elapsed:6.2f}s   音频 {audio:6.2f}s   "
          f"RTF {rtf:5.2f}   每条 {elapsed / n:5.2f}s   显存 {peak:.0f} MiB")
    return elapsed, audio, rtf, peak


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        str(config.model.resolved_path(base)),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print("=" * 84)
    print("混合长度文本的批规模扫描（关键：RTF 能否 < 1）")
    print("=" * 84)
    print(f"共 {len(MIXED)} 句，长度 {min(len(s) for s in MIXED)}~{max(len(s) for s in MIXED)} 字，"
          f"平均 {sum(len(s) for s in MIXED) / len(MIXED):.1f} 字\n")
    print(f"  {'配置':<16} {'耗时s':>7} {'音频s':>8} {'RTF':>6} {'每条s':>7} {'峰值显存':>10}")
    print("-" * 84)

    results = {}
    for n in (1, 4, 8, 16):
        take = MIXED[:n] if n > len(MIXED) else MIXED[:n]
        if n > len(MIXED):
            take = (MIXED * ((n // len(MIXED)) + 1))[:n]
        try:
            elapsed, audio, rtf, peak = run(tts, take, f"batch={n}")
            results[n] = rtf
        except RuntimeError as exc:
            print(f"  batch={n:<10} 失败: {str(exc)[:70]}")
            break

    print("-" * 84)
    base_rtf = results.get(1)
    for n, rtf in results.items():
        if n == 1:
            continue
        print(f"  batch={n}: RTF {rtf:.2f}（相对单条提速 {base_rtf / rtf:.2f}×）"
              f"{'  ← 低于实时 ✓' if rtf < 1 else ''}")
    under = [n for n, r in results.items() if r < 1]
    if under:
        print(f"\n→ batch ≥ {min(under)} 时 RTF < 1，可以做到连续播放")
    else:
        best = min(results, key=lambda k: results[k])
        need = results[best]
        print(f"\n→ 混合长度下最低 RTF {need:.2f}（batch={best}），"
              f"仍需 {need:.2f} 倍加速才能连续播放")
    return 0


if __name__ == "__main__":
    sys.exit(main())
